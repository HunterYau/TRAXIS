"""Independent-group occupancy temperature fitting; no held-out test tuning."""
import math

import numpy as np
import torch
from torch.nn import functional as F


def fit_temperature(cases,device="cpu"):
    """Each case is (sample, probability map, footprint target, validity).

    All cases must be a dedicated probability-calibration pool. If a later
    conformal depth calibration is used, its groups must be disjoint from this
    fitting pool. This routine does not claim calibration under distribution shift.
    """
    grouped={};pixels=0
    for sample,p,y,valid in cases:
        if sample["split"]!="uncertainty_calibration":raise ValueError("temperature fitting refuses non-calibration data")
        valid=np.asarray(valid,bool);p=np.asarray(p)[valid];y=np.asarray(y)[valid]
        if not len(p):continue
        pixels+=len(p)
        if pixels>8_000_000:raise MemoryError("probability calibration exceeds the explicit 8-million-known-pixel bound; use a deliberately budgeted independent calibration set")
        if not np.isfinite(p).all() or not np.isfinite(y).all() or (p<0).any() or (p>1).any() or (y<0).any() or (y>1).any():
            raise ValueError("invalid known probability-calibration values")
        # Use every known pixel; specimens/repeats are averaged hierarchically.
        logits=torch.logit(torch.tensor(p,dtype=torch.float64).clamp(1e-6,1-1e-6))
        grouped.setdefault(sample["group_id"],{}).setdefault(str(sample.get("calibration_budget","unspecified")),[]).append((logits,torch.tensor(y,dtype=torch.float64)))
    if not grouped:raise ValueError("no calibration groups")
    if device not in ("cpu","cuda") or (device=="cuda" and not torch.cuda.is_available()):raise ValueError("available calibration device required")
    xs=[];ys=[];ws=[]
    for budgets in grouped.values():
        for records in budgets.values():
            for x,y in records:
                xs.append(x);ys.append(y)
                ws.append(torch.full_like(x,1/(len(grouped)*len(budgets)*len(records)*x.numel())))
    logits=torch.cat(xs).to(device);targets=torch.cat(ys).to(device);weights=torch.cat(ws).to(device)
    log_temperature=torch.zeros((),dtype=torch.float64,device=device,requires_grad=True)
    optimizer=torch.optim.LBFGS([log_temperature],max_iter=30,line_search_fn="strong_wolfe")
    def objective():
        temperature=log_temperature.clamp(-3,3).exp()
        return (F.binary_cross_entropy_with_logits(logits/temperature,targets,reduction="none")*weights).sum()
    before=float(objective().detach())
    def closure():
        optimizer.zero_grad();loss=objective();loss.backward();return loss
    optimizer.step(closure)
    temperature=float(log_temperature.detach().clamp(-3,3).exp())
    after=float(objective().detach())
    if not math.isfinite(temperature) or not math.isfinite(after):raise ValueError("nonfinite temperature fitting")
    return {"temperature":temperature,"groups":sorted(grouped),"group_nll_before":before,"group_nll_after":after,
            "weighting":"equal group, then budget, then recording/subset, then known pixel","known_pixels":pixels,"fit_device":device,
            "scope":"occupancy only; validate independently and fit conformal depth on separate groups"}
