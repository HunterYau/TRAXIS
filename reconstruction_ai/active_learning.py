"""Offline configuration recommendations. Never launches compute or ranks PZT actions."""
import argparse
import json
from pathlib import Path

import numpy as np


def uncertainty_from_pool(checkpoints,manifest,sample_ids,count=5,seed=11):
    """Score existing unlabeled pilot scans only; no prediction of unmeasured waves."""
    import hashlib
    import torch
    from .audit import sha
    from .data import Dataset,get_scale
    from .physics import attach_physics
    from .accuracy_context import attach_accuracy_context,validate_accuracy_samples,compatibility_signature
    from .train import load_checkpoint
    from .uncertainty import predict
    data=Dataset(manifest);loaded=[load_checkpoint(p) for p in checkpoints]
    if not loaded: raise ValueError("need an identified reconstruction model")
    models=[p[0] for p in loaded];meta=[p[1] for p in loaded]
    if any(m["model_config"]!=meta[0]["model_config"] or m["scales"]!=meta[0]["scales"] for m in meta):
        raise ValueError("pool ensemble needs matching architecture and normalization")
    samples={s["id"]:s for s in data.select("pool")}
    used=set().union(*(set(m["provenance"]["training_groups"]+m["provenance"]["validation_groups"]+m["provenance"].get("pretraining_groups",[])) for m in meta))
    geometries=set().union(*(set(m["provenance"]["training_geometry_ids"]+m["provenance"]["validation_geometry_ids"]+m["provenance"].get("pretraining_geometry_ids",[])) for m in meta))
    fingerprint=hashlib.sha256(json.dumps([sha(p) for p in checkpoints]).encode()).hexdigest()
    result={};torch.set_num_threads(1)
    for identity in sample_ids:
        if identity not in samples:raise ValueError("uncertainty ranking may read only explicitly unlabeled pool specimens")
        s=samples[identity]
        if models[0].config.architecture=="accuracy":
            validate_accuracy_samples([s],"target")
            if models[0].config.accuracy_version>=2 and any(not np.isclose(m["provenance"].get("spectral_dt_s",0.),s["dt_s"],rtol=1e-9,atol=0.) for m in meta):raise ValueError("pilot pool has incompatible physical STFT sampling")
            if any(m["provenance"].get("physical_compatibility")!=compatibility_signature([s]) for m in meta):raise ValueError("pilot pool has incompatible physical semantics")
        if s.get("labels") or s["group_id"] in used or s["geometry_id"] in geometries:raise ValueError("pilot pool must be unlabeled and independent of model training/selection groups")
        indices=data.indices(s,count,seed)
        obs=data.observe(s,indices,get_scale(meta[0]["scales"],s));obs,status=attach_physics(obs,s,models[0].config)
        obs=attach_accuracy_context(obs,s,models[0].config)
        maps=predict(models,obs)
        result[identity]={"mean_std_mm":float(maps["total_variance_mm2"].sqrt().mean()),"evidence_split":"pool",
                          "checkpoint_sha256":fingerprint,"sample_id":identity,"indices":indices.tolist(),"physics":status,
                          "warning":"model predictive spread on an existing pilot, not uncertainty for an unmeasured future configuration"}
    return result


def validation_deficiencies(evaluation_directory,designs):
    """Derive dimensionless deficiencies from existing validation metrics only.

    designs maps sample IDs to explicitly documented geometric descriptors;
    missing geometry is not inferred from predicted maps or test labels.
    """
    directory=Path(evaluation_directory)
    provenance=json.loads((directory/"provenance.json").read_text())
    if provenance["split"]!="validation":raise ValueError("deficiency collection refuses test/calibration metrics")
    grouped={}
    for line in (directory/"metrics.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row["sample_id"] not in designs:continue
        metrics=row["metrics"];design=designs[row["sample_id"]]
        mae=metrics.get("material_loss_defect_known",{}).get("mae_mm")
        missed=metrics.get("instances",{}).get("missed_defects")
        dice=metrics.get("overlap_known",{}).get("dice")
        terms=[]
        if mae is not None:terms.append(mae/design["plate_thickness_mm"])
        if missed is not None:terms.append(float(missed))
        if dice is not None:terms.append(1-dice)
        if terms:grouped.setdefault(row["sample_id"],[]).append(sum(terms))
    return [{**designs[k],"split":"validation","deficiency_score":float(np.mean(v)),
             "diagnostics_source":str(directory)} for k,v in grouped.items()]


def descriptor(case,spatial=False):
    defects=case["defects"]
    thickness=case["plate_thickness_mm"]
    depth=np.array([d["depth_mm"] for d in defects],float)
    diameter=np.array([d["diameter_mm"] for d in defects],float)
    if not np.isfinite(thickness) or thickness<=0 or (depth<=0).any() or (depth>thickness).any() or (diameter<=0).any():
        raise ValueError("invalid proposed material-loss geometry")
    gap=float(case["minimum_edge_gap_mm"]) if len(defects)>1 else float(case["plate_width_mm"])
    values=np.array([depth.min() if len(depth) else 0,depth.max() if len(depth) else 0,
                     diameter.min() if len(diameter) else 0,diameter.max() if len(diameter) else 0,len(defects),gap])
    if not np.isfinite(values).all() or gap<0: raise ValueError("invalid configuration descriptor")
    if spatial:
        width,height=case["plate_width_mm"],case.get("plate_height_mm",case["plate_width_mm"])
        xy=np.array([[d["x_mm"]/width,d["y_mm"]/height] for d in defects],float).reshape(-1,2)
        if not np.isfinite(xy).all() or (xy<0).any() or (xy>1).any():raise ValueError("candidate positions outside plate")
        # Zero position features for a healthy specimen encode absence, not an
        # invented damage location or training label.
        positions=np.r_[xy.mean(0),xy.std(0)] if len(xy) else np.zeros(4)
        values=np.r_[values,positions]
    return values


def recommend(training,candidates,development=(),count=10,weights=None):
    weights=weights or {"coverage":1.,"joint_size_depth":1.,"complexity":.5,"deficiency":1.,"uncertainty":1.}
    if not training or not candidates or count<1: raise ValueError("nonempty training/pool and positive recommendation count required")
    if any(c["split"]!="train" for c in training) or any(c["split"]!="candidate" for c in candidates):
        raise ValueError("active learning uses training cases and a separate design pool, never held-out tests")
    if any(c.get("damage_kind")!="material_loss" for c in training+candidates+list(development)):
        raise ValueError("material-loss design ranking cannot use surrogate/crack depth labels")
    if any(c["split"]!="validation" for c in development):
        raise ValueError("reconstruction deficiencies may come only from validation")
    known={c["group_id"] for c in training+list(development)}
    if len({c["id"] for c in candidates})!=len(candidates) or any(c["group_id"] in known for c in candidates):
        raise ValueError("duplicate candidate or training/development specimen reused as proposed independent case")
    cohorts={c["compatibility_group"] for c in training+candidates+list(development)}
    if len(cohorts)!=1: raise ValueError("rank compatible pools separately")
    spatial=all(all("x_mm" in d and "y_mm" in d for d in c["defects"]) for c in training+candidates+list(development))
    describe=lambda c:descriptor(c,spatial)
    x=np.stack([describe(c) for c in training])
    scale=np.maximum(x.std(0),[.1,.1,1.,1.,1.,1.]+([.05]*4 if spatial else []))
    development_features=[describe(c) for c in development]
    rows=[]
    for c in candidates:
        v=describe(c)
        coverage=float(np.linalg.norm((x-v)/scale,axis=1).min())
        # Joint novelty distinguishes equal-volume holes of different depths/sizes.
        joint=float(np.linalg.norm((x[:,[1,3]]-v[[1,3]])/scale[[1,3]],axis=1).min())
        complexity=float(v[4]+(1/(1+v[5]) if v[4]>1 else 0))
        deficiency=0.
        if development:
            j=int(np.argmin([np.linalg.norm((d-v)/scale) for d in development_features]))
            diagnostics=development[j]
            severity=float(diagnostics["deficiency_score"])
            if not np.isfinite(severity) or severity<0: raise ValueError("invalid validation deficiency")
            deficiency=severity/(1+np.linalg.norm((development_features[j]-v)/scale))
        uq=c.get("uncertainty")
        if uq is not None:
            if uq.get("evidence_split") not in ("train","validation","pool") or len(uq.get("checkpoint_sha256",""))!=64:
                raise ValueError("uncertainty requires an identified checkpoint and permitted observed evidence")
            uncertainty=float(uq["mean_std_mm"])
            if not np.isfinite(uncertainty) or uncertainty<0: raise ValueError("invalid candidate uncertainty")
        else: uncertainty=0.
        terms={"coverage":coverage,"joint_size_depth":joint,"complexity":complexity,"deficiency":float(deficiency),"uncertainty":uncertainty}
        rows.append({"candidate":c,"terms":terms,"uncertainty_available":uq is not None,
                     "score":sum(weights.get(k,0)*value for k,value in terms.items())})
    # Greedy geometric diversity avoids spending a proposed batch on duplicates.
    remaining=list(range(len(rows))); chosen=[]
    while remaining and len(chosen)<count:
        def score(i):
            penalty=max((np.exp(-np.linalg.norm((describe(candidates[i])-describe(candidates[j]))/scale)) for j in chosen),default=0.)
            return rows[i]["score"]-penalty
        selected=max(remaining,key=lambda i:(score(i),candidates[i]["id"]))
        rows[selected]["diversity_adjusted_score"]=float(score(selected))
        chosen.append(selected); remaining.remove(selected)
    return {"recommendations":[rows[i] for i in chosen],"all_scores":rows,"weights":weights,
            "spatial_coverage_enabled":spatial,"coverage_features":"depth/diameter extrema, count, gap; position mean/spread only when supplied",
            "launched_simulations":False,"scope":"future independent training configurations; no measurement-selection policy",
            "uncertainty_limitation":"unmeasured proposed geometries have no model uncertainty unless supplied from a legitimate existing pilot; unavailable UQ is flagged, not invented"}


if __name__=="__main__":
    from .train import save_json
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--count",type=int,default=10)
    p.add_argument("--manifest",type=Path);p.add_argument("--checkpoint",type=Path,action="append")
    p.add_argument("--measurements",type=int,default=5);a=p.parse_args()
    obj=json.loads(a.pool.read_text())
    if a.manifest is not None:
        ids=sorted({c["pilot_sample_id"] for c in obj["candidates"] if "pilot_sample_id" in c})
        scores=uncertainty_from_pool(a.checkpoint or [],a.manifest,ids,a.measurements)
        for candidate in obj["candidates"]:
            if "pilot_sample_id" in candidate:candidate["uncertainty"]=scores[candidate["pilot_sample_id"]]
    save_json(a.output,recommend(obj["training"],obj["candidates"],obj.get("development",[]),a.count,obj.get("weights")))
