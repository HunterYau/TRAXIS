"""Memorization diagnostic: can the model learn two plates it is shown?

Training and checking use the SAME two plates on purpose. Success means the
code can learn; it says nothing about any new plate. Results use their own file
names so normal evaluation and comparison tools cannot pick them up.
"""
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from .accuracy_context import attach_accuracy_context
from .audit import sha
from .data import Dataset,get_scale
from .evaluate import arrays,plot_maps,separation_status
from .grids import project_prediction
from .metrics import evaluate
from .model import ModelConfig
from .physics import attach_physics
from .train import TrainConfig,ai_output,load_checkpoint,save_json
from .uncertainty import predict

LABEL="MEMORIZATION DIAGNOSTIC: same two plates for training and checking"


def center_scores(prediction,labels,plate_m,away_mm=10.):
    """Cutoff-free center evidence. It never decides which defects were found."""
    if "center" not in prediction or "footprint" not in labels:return None
    from scipy.ndimage import label
    truth,valid=labels["footprint"];mask=valid&(truth>=.5);ids,n=label(mask);score=prediction["center"]
    spacing=(plate_m[1]*1000/mask.shape[0],plate_m[0]*1000/mask.shape[1])
    away=valid&(distance_transform_edt(~mask,sampling=spacing)>away_mm) if n else valid
    return {"highest_inside_each_true_defect":[float(score[ids==i].max()) for i in range(1,n+1)],
            "highest_elsewhere":float(score[away].max()) if away.any() else None,"elsewhere_means_farther_than_mm":away_mm}


def evaluate_memorized(manifest,checkpoint,output,*,threshold=.5,min_iou=.1,center_threshold=.5,center_tolerance_mm=10.,write_plots=True):
    """Score the memorized plates with every valid record; refuses any other model."""
    torch.set_num_threads(1)
    model,meta=load_checkpoint(checkpoint,allow_diagnostic=True);provenance=meta["provenance"]
    if provenance.get("diagnostic")!="memorization":raise ValueError("this check accepts only checkpoints from memorization mode; use normal held-out evaluation")
    if provenance["manifest_sha256"]!=sha(manifest):raise ValueError("memorization check needs the exact manifest used for training")
    dataset=Dataset(manifest);training={s["id"]:s for s in dataset.select("train")}
    ids=provenance["memorized_sample_ids"]
    if not set(ids)<=set(training):raise ValueError("memorized plates are not in the training split")
    use_seam,reason=separation_status(meta);fixture=provenance["fixture_only"]
    out=ai_output(output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for identity in ids:
        s=training[identity];indices=[i for i,r in enumerate(s["records"]) if r["valid"]]
        labels={k:(v.numpy()[0,0],ok.numpy()[0,0]) for k,(v,ok) in dataset.labels(s).items()}
        obs=dataset.observe(s,indices,get_scale(meta["scales"],s));obs,status=attach_physics(obs,s,model.config)
        obs=attach_accuracy_context(obs,s,model.config);begin=time.perf_counter()
        prediction=arrays(project_prediction(predict([model],obs),next(iter(labels.values()))[0].shape))
        if not use_seam:prediction.pop("separation",None)
        rows.append({"diagnostic":"memorization","sample_id":identity,"group_id":s["group_id"],"records_used":len(indices),"valid_records_available":len(indices),
                     "inference_s":time.perf_counter()-begin,"physics":status,
                     "center_scores":center_scores(prediction,labels,s["plate_m"]),
                     "metrics":evaluate(prediction,labels,s["plate_m"],threshold,min_iou,center_threshold=center_threshold,center_tolerance_mm=center_tolerance_mm)})
        stem=f"memorized-{len(rows)}"
        np.savez_compressed(out/(stem+".npz"),**prediction,**{f"truth_{k}":v for k,(v,_) in labels.items()},**{f"valid_{k}":ok for k,(_,ok) in labels.items()})
        if write_plots:plot_maps(out/(stem+".png"),prediction,labels,s["plate_m"],note=LABEL+(" (random fixture)" if fixture else ""))
    result={"label":LABEL,"accuracy_claim":"none for new plates","fixture_only":fixture,"checkpoint_sha256":sha(checkpoint),"updates":meta["step"],"manifest_sha256":provenance["manifest_sha256"],
            "model_config":meta["model_config"],"train_config":meta["train_config"],
            "footprint_threshold":threshold,"matching_min_iou":min_iou,"instance_extraction":"connected components of the predicted footprint; no center cutoff","seam_map_reason":reason,"plates":rows}
    save_json(out/"memorization-results.json",result)
    return result


def outline_pair(config,sample_ids,updates,output):
    """Write two memorization configs that differ ONLY in the outline option.

    Physics maps and region zoom-in are off in both. Trains nothing.
    """
    model={**config["model"],"physics_mode":"none","roi_count":0}
    training={**config["training"],"mode":"memorization","memorize_samples":list(sample_ids),"max_steps":updates,"accumulation_steps":1,"specimen_batch_size":1,
              "symmetry":[],"domains":[],"balance_domains":False,"target_groups":None,"validation_budgets":[],"patience":updates}  # both runs must reach the same update count
    out=ai_output(output);pair={}
    for name,loss in (("outline-off","balanced"),("outline-on","unbalanced")):
        pair[name]={"model":asdict(ModelConfig(**model)),"training":asdict(TrainConfig(**{**training,"footprint_loss":loss}))}
    out.mkdir(parents=True,exist_ok=False)
    for name,spec in pair.items():save_json(out/(name+".json"),spec)
    return [out/(name+".json") for name in pair]


def compare_outline(off,on,output):
    """Side-by-side table for the same plates, model, seed and number of updates."""
    runs=[json.loads(Path(p).read_text()) for p in (off,on)]
    for run,loss in zip(runs,("balanced","unbalanced")):
        if run["train_config"]["footprint_loss"]!=loss:raise ValueError("pass the run with the outline option off first, then the run with it on")
    # Budgets for time and memory do not change what is learned.
    operational=("footprint_loss","max_seconds","max_rss_mib","min_free_ram_mib","max_cuda_allocated_mib","min_free_cuda_mib","max_cuda_reserved_mib","prefetch_mib")
    basis=[({k:v for k,v in r["train_config"].items() if k not in operational},r["model_config"],r["manifest_sha256"],r["updates"],r["footprint_threshold"],
            r["matching_min_iou"],[p["sample_id"] for p in r["plates"]]) for r in runs]
    if basis[0]!=basis[1]:raise ValueError("a fair comparison needs identical plates, data, model, seed, settings and completed updates")
    table=[]
    for run,name in zip(runs,("off","on")):
        for plate in run["plates"]:
            m=plate["metrics"];d=m["defects"];center=plate["center_scores"] or {}
            table.append({"outline_option":name,"plate":plate["sample_id"],"updates":run["updates"],"true_defects":d["true_defects"],"misses":d["misses"],"false_alarms":d["false_alarms"],
                          "merged_predictions":len(d["merged_predictions"]),"dice":m["overlap_known"]["dice"],"diameter_abs_error_mm":d["diameter_abs_error_mm"],"diameter_bias_mm":d["diameter_bias_mm"],
                          "location_error_mm":d["location_error_mm"],"depth_abs_error_mm":d["depth_abs_error_mm"],"depth_bias_mm":d["depth_bias_mm"],"too_shallow_defects":d["underestimated_defects"],
                          "worst_too_shallow_defect_mean_mm":d["worst_underestimate_defect_mean_mm"],"worst_too_shallow_pixel_mm":d["worst_underestimate_pixel_mm"],
                          "lowest_center_score_at_a_true_defect":min(center.get("highest_inside_each_true_defect",[]),default=None),"highest_center_score_elsewhere":center.get("highest_elsewhere")})
    out=ai_output(output);out.mkdir(parents=True,exist_ok=False)
    save_json(out/"outline-comparison.json",{"label":LABEL,"note":"depth, diameter and location errors cover found defects only; read them beside misses. Empty means not measurable.","rows":table})
    with (out/"outline-comparison.csv").open("x",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    return table
