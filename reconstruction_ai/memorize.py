"""Memorization diagnostic: can the model learn two plates it is shown?

Training and checking use the SAME two plates on purpose. Success means the
code can learn; it says nothing about any new plate. Results use their own file
names so normal evaluation and comparison tools cannot pick them up.
"""
import json
from pathlib import Path
import time

import numpy as np
import torch

from .accuracy_context import attach_accuracy_context
from .audit import sha
from .data import Dataset,get_scale
from .evaluate import arrays,plot_maps,separation_status
from .grids import project_prediction
from .metrics import evaluate
from .physics import attach_physics
from .train import ai_output,load_checkpoint,save_json
from .uncertainty import predict

LABEL="MEMORIZATION DIAGNOSTIC: same two plates for training and checking"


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
                     "metrics":evaluate(prediction,labels,s["plate_m"],threshold,min_iou,center_threshold=center_threshold,center_tolerance_mm=center_tolerance_mm)})
        stem=f"memorized-{len(rows)}"
        np.savez_compressed(out/(stem+".npz"),**prediction,**{f"truth_{k}":v for k,(v,_) in labels.items()},**{f"valid_{k}":ok for k,(_,ok) in labels.items()})
        if write_plots:plot_maps(out/(stem+".png"),prediction,labels,s["plate_m"],note=LABEL+(" (random fixture)" if fixture else ""))
    result={"label":LABEL,"accuracy_claim":"none for new plates","fixture_only":fixture,"checkpoint_sha256":sha(checkpoint),"updates":meta["step"],
            "footprint_threshold":threshold,"matching_min_iou":min_iou,"instance_extraction":"connected components","seam_map_reason":reason,"plates":rows}
    save_json(out/"memorization-results.json",result)
    return result
