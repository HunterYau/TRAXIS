"""Frozen, nonadaptive measurement and training-size evaluation artifacts."""
import json
from functools import wraps
import os
from pathlib import Path
import time

import numpy as np
import psutil
import torch

from .audit import sha
from .data import Dataset, get_scale
from .metrics import evaluate
from .train import ai_output, load_checkpoint, save_json
from .uncertainty import conformal_from_scores, intervals, predict
from .physics import attach_physics,attach_cached_physics
from .storage import BoundedCache
from .grids import project_prediction
from .accuracy_context import validate_accuracy_samples,attach_accuracy_context,compatibility_signature
from .pipeline import tree_map
from .defect_summary import summarize,write_table,plot_summary


def arrays(prediction):
    # All outputs are maps on one grid. One D2H copy/synchronization instead
    # of one per prediction head; NumPy views keep the backing array alive.
    keys=list(prediction)
    maps=torch.cat([prediction[k].detach() for k in keys],1).cpu().numpy()[0]
    return {key:maps[i] for i,key in enumerate(keys)}


def separation_status(meta):
    """Does this checkpoint's touching-defect seam map mean anything?

    Older checkpoints keep their original processing. Newer ones use the map
    only if the seam head was enabled AND actually received instance labels.
    """
    config=meta["train_config"]
    if "separation_training" not in config:return True,"legacy checkpoint: original processing"
    if not config["separation_training"]:return False,"seam head was not trained; connected components only"
    if any("instance_separation" in row.get("terms",{}) for row in meta["history"]):return True,"seam head trained with instance labels"
    return False,"seam head enabled but never received instance labels"


def preserve_failure(function):
    @wraps(function)
    def wrapped(*args,**kwargs):
        destination=ai_output(args[2] if len(args)>2 else kwargs["output"])
        existed=destination.exists()
        try:return function(*args,**kwargs)
        except Exception as error:
            if not existed and destination.exists():
                save_json(destination/"failure.json",{"completed":False,"error_type":type(error).__name__,"error":str(error),
                                                       "partial_metrics_preserved":True})
            raise
    return wrapped


@preserve_failure
def evaluate_run(manifest, checkpoints, output, *, split="test", budgets=(5, 10, 25, 50, 100, "full"),
                 seeds=(11, 23, 47), calibration_path=None, alpha=.1, threshold=.5, min_iou=.1, mc_passes=1,
                 instance_mode="components",center_threshold=.5,min_separation_mm=2.,domains=None,
                 fit_probability=False,probability_calibrations=None,center_tolerance_mm=10.,device="cpu",precision="float32",cache_mib=0.,write_plots=True,physics_cache_mib=0.):
    torch.set_num_threads(1)
    if device not in ("cpu","cuda") or precision not in ("float32","bfloat16","float16"):raise ValueError("explicit supported evaluation device/precision required")
    if device=="cpu" and precision!="float32":raise ValueError("CPU evaluation artifacts use FP32")
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA evaluation requested but unavailable")
    if device=="cuda" and precision=="bfloat16" and not torch.cuda.is_bf16_supported():raise RuntimeError("evaluation GPU lacks BF16 support")
    settings={"device":device,"precision":precision}
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats();torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    dataset = Dataset(manifest,cache_mib=cache_mib)
    physics_cache=BoundedCache(physics_cache_mib)
    if split not in ("validation", "uncertainty_calibration", "test", "physical_holdout"):
        raise ValueError("evaluate only declared holdout/development splits")
    loaded = [load_checkpoint(p,device) for p in checkpoints]
    models, metas = [x[0] for x in loaded], [x[1] for x in loaded]
    if any(m["model_config"] != metas[0]["model_config"] or m["scales"] != metas[0]["scales"] for m in metas):
        raise ValueError("ensemble members need the same architecture and frozen normalization")
    used = set().union(*(set(m["provenance"]["training_groups"]) | set(m["provenance"].get("pretraining_groups",[])) for m in metas))
    tuned = set().union(*(set(m["provenance"]["validation_groups"]) for m in metas))
    requested = dataset.select(split)
    excluded=[{"sample_id":s["id"],"damage_kind":s["damage_kind"],"reason":"not genuine material-loss quantitative supervision"}
              for s in requested if s["damage_kind"]!="material_loss"]
    samples=[s for s in requested if s["damage_kind"]=="material_loss"]
    if domains is not None:
        excluded += [{"sample_id":s["id"],"domain":s["domain"],"reason":"outside explicitly requested evaluation domains"} for s in samples if s["domain"] not in domains]
        samples=[s for s in samples if s["domain"] in domains]
    if not samples:
        raise ValueError("no requested evaluation specimens")
    if models[0].config.architecture=="accuracy":
        validate_accuracy_samples(samples,"target")
        if models[0].config.accuracy_version>=2:
            for meta in metas:
                dt=meta["provenance"].get("spectral_dt_s")
                if dt is None or any(not np.isclose(s["dt_s"],dt,rtol=1e-9,atol=0.) for s in samples):raise ValueError("evaluation physical sampling interval differs from trained STFT bins")
        if any(m["provenance"].get("physical_compatibility")!=compatibility_signature(samples) for m in metas):
            raise ValueError("evaluation data do not match trained physical compatibility/observable/component")
    if any(s["group_id"] in used or (split != "validation" and s["group_id"] in tuned) for s in samples):
        raise ValueError("evaluation specimen was used for training or model selection")
    used_geometry = set().union(*(set(m["provenance"]["training_geometry_ids"]) | set(m["provenance"].get("pretraining_geometry_ids",[])) for m in metas))
    tuned_geometry = set().union(*(set(m["provenance"]["validation_geometry_ids"]) for m in metas))
    if any(s["geometry_id"] in used_geometry or (split != "validation" and s["geometry_id"] in tuned_geometry) for s in samples):
        raise ValueError("evaluation geometry was used for training or selection")
    if any(s["damage_kind"] != "material_loss" for s in samples):
        raise ValueError("quantitative evaluation requires genuine material-loss labels")
    out = ai_output(output)
    if out.exists():
        raise FileExistsError("use a fresh evaluation directory")
    calibration = json.loads(Path(calibration_path).read_text()) if calibration_path else None
    checkpoint_hashes = [sha(p) for p in checkpoints]
    temperatures=[1.]*len(models);temperature_groups=set();temperature_hashes=[];temperature_budgets=None
    if fit_probability and (split!="uncertainty_calibration" or len(models)!=1 or mc_passes!=1 or probability_calibrations or calibration_path):
        raise ValueError("fit temperature on a separate calibration pool for one deterministic model at a time")
    if probability_calibrations:
        if len(probability_calibrations)!=len(models):raise ValueError("supply one probability artifact per checkpoint")
        for i,path in enumerate(probability_calibrations):
            artifact=json.loads(Path(path).read_text())
            if artifact.get("inference_settings",{"device":"cpu","precision":"float32"})!=settings:raise ValueError("probability artifact uses different evaluation precision/device")
            if set(artifact["groups"]) & (used|tuned):raise ValueError("probability calibration includes training/selection groups")
            if set(artifact.get("geometry_ids",[])) & (used_geometry|tuned_geometry):raise ValueError("probability calibration includes training/selection geometry")
            if artifact["checkpoint_sha256"]!=checkpoint_hashes[i] or mc_passes!=1:raise ValueError("probability calibration belongs to a different checkpoint/inference mode")
            if set(artifact["groups"]) & {s["group_id"] for s in samples}:raise ValueError("probability fitting and subsequent depth calibration/evaluation groups must be independent")
            if set(artifact.get("geometry_ids",[])) & {s["geometry_id"] for s in samples}:raise ValueError("probability calibration reused evaluation geometry")
            temperatures[i]=artifact["temperature"];temperature_groups.update(artifact["groups"]);temperature_hashes.append(sha(path))
            available=set(artifact["budgets"])
            temperature_budgets=available if temperature_budgets is None else temperature_budgets&available
    if calibration is not None:
        if calibration.get("inference_settings",{"device":"cpu","precision":"float32"})!=settings:raise ValueError("depth artifact uses different evaluation precision/device")
        if set(calibration["groups"]) & (used|tuned|temperature_groups):raise ValueError("depth calibration reused training/selection/probability groups")
        if set(calibration.get("geometry_ids",[])) & (used_geometry|tuned_geometry):raise ValueError("depth calibration includes training/selection geometry")
        if calibration["checkpoint_sha256"] != checkpoint_hashes or calibration["mc_passes"] != mc_passes:
            raise ValueError("calibration belongs to different model/pass settings")
        if calibration.get("probability_sha256",[])!=temperature_hashes:raise ValueError("depth intervals belong to different probability calibration")
        if set(calibration["groups"]) & {s["group_id"] for s in samples}:
            raise ValueError("calibration and evaluation groups must be independent")
        if set(calibration.get("geometry_ids",[])) & {s["geometry_id"] for s in samples}:raise ValueError("depth calibration reused evaluation geometry")
    seams=[separation_status(m) for m in metas];use_seam=all(used for used,_ in seams)
    out.mkdir(parents=True)
    save_json(out / "provenance.json", {"manifest_sha256": sha(manifest), "checkpoint_sha256": checkpoint_hashes,
              "split": split, "budgets": list(budgets), "seeds": list(seeds), "mc_passes": mc_passes,
              "footprint_threshold": threshold, "matching_min_iou": min_iou,
              "calibration_sha256": sha(calibration_path) if calibration_path else None,
              "training_group_count": len(metas[0]["provenance"]["training_groups"]),
              "training_seeds": [m["train_config"]["seed"] for m in metas],
              "aggregation": metas[0]["model_config"]["aggregation"],
              "model_config":metas[0]["model_config"],"training_methods":metas[0]["provenance"].get("methods",{}),
              "instance_extraction":{"mode":instance_mode,"center_threshold":center_threshold,"min_separation_mm":min_separation_mm,"seam_map_used":use_seam,"seam_map_reason":[reason for _,reason in seams]},
              "center_metric":{"threshold":center_threshold,"matching_tolerance_mm":center_tolerance_mm},
              "excluded_non_target_samples":excluded,"requested_domains":domains,
              "probability_sha256":temperature_hashes,"temperatures":temperatures,"fit_probability":fit_probability,
              "inference_settings":settings,"write_plots":write_plots,"cache_mib":cache_mib,"physics_cache_mib":physics_cache_mib,
              "fixture_only": any(m["provenance"]["fixture_only"] for m in metas)})
    rows, skipped, scores = [], [], {}
    conditional_scores={}
    probability_cases=[]
    metrics_path=out/"metrics.jsonl"
    metrics_path.touch(exist_ok=False)
    shape = (models[0].config.output_size,)*2
    for si, s in enumerate(samples):
        labels_t = dataset.labels(s)
        labels = {k: (v[0].numpy()[0,0], v[1].numpy()[0,0]) for k,v in labels_t.items()}
        reference=next(iter(labels.values()))[0].shape if labels else shape
        for budget in budgets:
            if temperature_budgets is not None and str(budget) not in temperature_budgets:raise ValueError("probability artifact did not cover this measurement budget")
            available = sum(r["valid"] for r in s["records"])
            if budget != "full" and int(budget) > available:
                skipped.append({"sample_id": s["id"], "budget": budget, "reason": "insufficient available measurements"})
                continue
            for seed in seeds[:1] if budget == "full" else seeds:
                indices = dataset.indices(s, budget, seed)
                obs = dataset.observe(s, indices, get_scale(metas[0]["scales"], s))
                if physics_cache_mib:obs,physics_status=attach_cached_physics(obs,s,[s["records"][i] for i in indices],models[0].config,physics_cache)
                else:obs,physics_status=attach_physics(obs,s,models[0].config)
                obs=attach_accuracy_context(obs,s,models[0].config)
                obs["valid_record_indices"]=obs["observed"].flatten().nonzero().flatten()
                obs["record_counts_cpu"]=obs["observed"].sum(1)
                obs["plate_xy_cpu"]=torch.tensor([s["plate_m"][:2]],dtype=torch.float64)
                torch.manual_seed(seed)
                if device=="cuda":torch.cuda.synchronize()
                begin = time.perf_counter()
                obs=tree_map(obs,lambda t:t.to(device))
                dtype=torch.bfloat16 if precision=="bfloat16" else torch.float16
                with torch.autocast(device_type=device,dtype=dtype,enabled=precision!="float32"):
                    native_prediction=predict(models, obs, mc_passes,temperatures=temperatures) if probability_calibrations else predict(models,obs,mc_passes)
                prediction = arrays(project_prediction(native_prediction,reference))
                if not use_seam:prediction.pop("separation",None)
                if device=="cuda":torch.cuda.synchronize()
                elapsed = time.perf_counter()-begin
                if calibration is not None:
                    if str(budget) not in calibration["budgets"]:
                        raise ValueError("this measurement budget was not covered by calibration")
                    prediction["lower_mm"], prediction["upper_mm"] = intervals(prediction, calibration, s["plate_m"][2]*1000)
                    if "conditional" in calibration:
                        conditional={"depth_mm":prediction["conditional_depth_mm"],"total_variance_mm2":prediction["conditional_variance_mm2"]}
                        prediction["conditional_lower_mm"],prediction["conditional_upper_mm"]=intervals(conditional,calibration["conditional"],s["plate_m"][2]*1000)
                row = {"sample_id": s["id"], "group_id": s["group_id"], "budget": str(budget), "count": len(indices),
                       "seed": seed, "indices": indices.tolist(), "inference_s": elapsed,
                       "rss_mib": psutil.Process().memory_info().rss/1024**2,
                       "inference_settings":settings,
                       "cuda_peak_allocated_mib":torch.cuda.max_memory_allocated()/1024**2 if device=="cuda" else None,
                       "cuda_peak_reserved_mib":torch.cuda.max_memory_reserved()/1024**2 if device=="cuda" else None,
                       "inference_timing_scope":"H2D + model + D2H; explicit CUDA synchronization when applicable",
                       "cuda_peak_scope":"process evaluation since reset, cumulative across cases",
                       "physics":physics_status,
                       "native_grid":list(shape),"reference_grid":list(reference),
                       "metrics": evaluate(prediction, labels, s["plate_m"], threshold, min_iou,
                                           instance_mode=instance_mode,center_threshold=center_threshold,min_separation_mm=min_separation_mm,center_tolerance_mm=center_tolerance_mm)}
                rows.append(row)
                if fit_probability and "footprint" in labels:
                    probability_cases.append(({**s,"calibration_budget":str(budget)},prediction["footprint"],*labels["footprint"]))
                with metrics_path.open("a",encoding="utf-8") as stream:
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
                    stream.flush()
                stem = f"case-{si:04d}-budget-{budget}-seed-{seed}"
                np.savez_compressed(out / (stem+".npz"), **prediction,
                                    **{f"truth_{k}": v[0] for k,v in labels.items()},
                                    **{f"valid_{k}": v[1] for k,v in labels.items()})
                fixture_only=any(m["provenance"]["fixture_only"] for m in metas)
                if write_plots:plot_maps(out / (stem+".png"), prediction, labels, s["plate_m"],fixture_only=fixture_only)
                if split == "uncertainty_calibration" and not fit_probability and "depth_mm" in labels:
                    truth, valid = labels["depth_mm"]
                    if not np.all(valid):
                        raise ValueError("simultaneous calibration requires complete depth labels")
                    std = np.maximum(np.sqrt(prediction["total_variance_mm2"].clip(0)), .01)
                    score = float((np.abs(prediction["depth_mm"]-truth)/std).max())
                    scores[s["group_id"]] = max(score, scores.get(s["group_id"], 0.))
                    positive=valid&(truth>0)
                    if positive.any():
                        std=np.maximum(np.sqrt(prediction["conditional_variance_mm2"].clip(0)),.01)
                        score=float((np.abs(prediction["conditional_depth_mm"]-truth)/std)[positive].max())
                        conditional_scores[s["group_id"]]=max(score,conditional_scores.get(s["group_id"],0.))
    save_json(out / "skipped.json", skipped)
    save_json(out/"input-cache.json",{"arrays":dataset.arrays.cache.stats(),"array_hash_checks":dataset.arrays.hash_checks,"physics":physics_cache.stats()})
    if fit_probability:
        from .probability_calibration import fit_temperature
        artifact=fit_temperature(probability_cases,device=device)
        artifact["inference_settings"]=settings
        artifact.update(checkpoint_sha256=checkpoint_hashes[0],budgets=sorted({r["budget"] for r in rows}),manifest_sha256=sha(manifest),geometry_ids=sorted({s["geometry_id"] for s in samples}))
        save_json(out/"probability-calibration.json",artifact)
    if split == "uncertainty_calibration" and not fit_probability:
        calibration = conformal_from_scores(scores, alpha=alpha)
        calibration.update({"checkpoint_sha256": checkpoint_hashes, "mc_passes": mc_passes,
                            "budgets": sorted({r["budget"] for r in rows}),
                            "subset_seeds": list(seeds), "manifest_sha256": sha(manifest)})
        calibration["probability_sha256"]=temperature_hashes
        calibration["inference_settings"]=settings
        calibration["geometry_ids"]=sorted({s["geometry_id"] for s in samples})
        if conditional_scores:
            calibration["conditional"]=conformal_from_scores(conditional_scores,alpha=alpha)
            calibration["conditional"]["scope"]="simultaneous_known_defect_region; healthy groups do not supply conditional depth labels"
        save_json(out / "calibration.json", calibration)
    table=summarize(rows)
    save_json(out/"defect-summary.json",table);write_table(out/"defect-summary.csv",table)
    if write_plots and table:plot_summary(out/"defect-summary.png",{"model":table},"Random fixture; no physical accuracy claim" if any(m["provenance"]["fixture_only"] for m in metas) else None)
    if write_plots:plot_budget_curve(out / "measurement-curve.png", rows,fixture_only=any(m["provenance"]["fixture_only"] for m in metas))
    return rows


def plot_maps(path, pred, labels, plate,fixture_only=False,note=None):
    os.environ["MPLCONFIGDIR"] = str(Path(__file__).parent / "runs/matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(12,3), constrained_layout=True)
    if fixture_only: fig.suptitle("Random plumbing fixture; no reconstruction-accuracy claim",fontsize=11)
    if note: fig.suptitle(note,fontsize=11)
    truth = labels.get("depth_mm")
    maps = [truth[0] if truth else np.full_like(pred["depth_mm"], np.nan), pred["depth_mm"],
            np.abs(pred["depth_mm"]-truth[0]) if truth else np.full_like(pred["depth_mm"], np.nan),
            np.sqrt(pred["total_variance_mm2"])]
    if truth:
        maps[0] = np.where(truth[1], maps[0], np.nan)
        maps[2] = np.where(truth[1], maps[2], np.nan)
    for ax, values, title in zip(axes, maps, ("True loss (mm)", "Predicted loss (mm)", "Absolute error (mm)", "Predictive std (mm)")):
        image = ax.imshow(values, origin="lower", extent=[0,plate[0]*1000,0,plate[1]*1000], vmin=0,
                          vmax=plate[2]*1000 if "loss" in title else None)
        ax.set_title(title); ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
        fig.colorbar(image, ax=ax, shrink=.7)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_budget_curve(path, rows,fixture_only=False):
    os.environ["MPLCONFIGDIR"] = str(Path(__file__).parent / "runs/matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grouped = {}
    for r in rows:
        value = r["metrics"].get("material_loss_whole_known", {}).get("mae_mm")
        if value is not None:
            grouped.setdefault(r["count"], {}).setdefault(r["group_id"], []).append(value)
    fig, ax = plt.subplots(figsize=(5,3), constrained_layout=True)
    if fixture_only: fig.suptitle("Random fixture; no physical accuracy claim",fontsize=10)
    for n, groups in sorted(grouped.items()):
        vals = np.array([np.mean(v) for v in groups.values()])
        ax.errorbar(n, vals.mean(), yerr=vals.std(), marker="o", color="tab:blue")
    ax.set(xlabel="Acquired measurements", ylabel="Loss-map MAE (mm)", title="Group means; bars show group standard deviation")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_learning(run):
    os.environ["MPLCONFIGDIR"] = str(Path(__file__).parent / "runs/matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = Path(run)
    rows = [json.loads(x) for x in (run / "history.jsonl").read_text().splitlines()]
    fig, ax = plt.subplots(figsize=(5,3), constrained_layout=True)
    provenance=json.loads((run/"config.json").read_text())["provenance"]
    memorizing=provenance.get("diagnostic")=="memorization"
    if memorizing:fig.suptitle("Memorization diagnostic; no held-out plates"+(" (random fixture)" if provenance["fixture_only"] else ""),fontsize=9)
    elif provenance["fixture_only"]:
        fig.suptitle("Random fixture; software debugging only",fontsize=10)
    ax.plot([r["step"] for r in rows], [r["training_loss"] for r in rows], label="Training")
    val = [r for r in rows if "validation_loss" in r]
    ax.plot([r["step"] for r in val], [r["validation_loss"] for r in val], label="Same plates, dropout off" if memorizing else "Validation")
    ax.set(xlabel="Optimizer step", ylabel="Loss"); ax.legend()
    fig.savefig(run / "learning-curve.png", dpi=120)
    plt.close(fig)
