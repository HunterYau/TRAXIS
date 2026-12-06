"""Ensemble moments and specimen-group split-conformal depth intervals."""
import math

import numpy as np
import torch


@torch.no_grad()
def predict(models, observation, mc_passes=1,temperatures=None):
    if not models or mc_passes < 1:
        raise ValueError("nonempty ensemble and positive pass count required")
    temperatures=temperatures or [1.]*len(models)
    if len(temperatures)!=len(models) or any(not math.isfinite(t) or t<=0 for t in temperatures):raise ValueError("one positive temperature per model required")
    if mc_passes!=1 and any(t!=1. for t in temperatures):raise ValueError("temperature artifacts are calibrated for deterministic inference, not MC dropout")
    h=observation["thickness_mm"].reshape(-1,1,1,1)
    predictions = []
    for model,temperature in zip(models,temperatures):
        previous = model.training
        try:
            model.eval()
            # GroupNorm stays deterministic. Enable only dropout for MC sampling.
            if mc_passes > 1:
                for layer in model.modules():
                    if isinstance(layer, (torch.nn.Dropout, torch.nn.Dropout2d)):
                        layer.train()
            for _ in range(mc_passes):
                p=model(observation)
                if temperature!=1.:
                    if "conditional_depth_mm" not in p:raise ValueError("temperature moment update requires conditional physical depth")
                    q=(torch.logit(p["footprint"].clamp(1e-6,1-1e-6))/temperature).sigmoid()
                    d=p["conditional_depth_mm"];a,b=p["alpha"],p["beta"]
                    cv=h.square()*a*b/((a+b).square()*(a+b+1))
                    mean=q*d
                    p={**p,"footprint":q,"depth_mm":mean,"material_loss_mm":mean,"remaining_thickness_mm":h-mean,
                       "aleatoric_variance_mm2":(q*(cv+d.square())-mean.square()).clamp_min(0)}
                    if "global_footprint" in p:
                        qg=(torch.logit(p["global_footprint"].clamp(1e-6,1-1e-6))/temperature).sigmoid()
                        dg=p["global_conditional_depth_mm"]
                        p={**p,"global_footprint":qg,"global_depth_mm":qg*dg}
                        if "global_aleatoric_variance_mm2" in p:
                            p["global_aleatoric_variance_mm2"]=(qg*(p["global_conditional_variance_mm2"]+dg.square())-(qg*dg).square()).clamp_min(0)
                predictions.append(p)
        finally:
            model.train(previous)
    depths = torch.stack([p["depth_mm"] for p in predictions])
    mean = depths.mean(0)
    epistemic = depths.var(0, unbiased=False)
    aleatoric = torch.stack([p["aleatoric_variance_mm2"] for p in predictions]).mean(0)
    conditional=torch.stack([p.get("conditional_depth_mm",p["depth_mm"]) for p in predictions])
    occupancy=torch.stack([p["footprint"] for p in predictions])
    mass=occupancy.sum(0,keepdim=True)
    # Condition the ensemble mixture on a defect. This normalizes component
    # weights, rather than shrinking physical depth by occupancy probability.
    weights=torch.where(mass>0,occupancy/mass.clamp_min(torch.finfo(occupancy.dtype).tiny),torch.full_like(occupancy,1/len(predictions)))
    conditional_mean=(weights*conditional).sum(0)
    h=observation["thickness_mm"].reshape(-1,1,1,1)
    def conditional_variance(p):
        if "conditional_variance_mm2" in p:return p["conditional_variance_mm2"]
        if "alpha" in p:
            a,b=p["alpha"],p["beta"]
            return h.square()*a*b/((a+b).square()*(a+b+1))
        return p["aleatoric_variance_mm2"]
    result={"depth_mm": mean,"material_loss_mm":mean, "remaining_thickness_mm": h-mean,
            "conditional_depth_mm":conditional_mean,"conditional_remaining_thickness_mm":h-conditional_mean,
            "conditional_variance_mm2":(weights*(torch.stack([conditional_variance(p) for p in predictions])+(conditional-conditional_mean).square())).sum(0),
            "footprint": occupancy.mean(0),
            "center": torch.stack([p["center"] for p in predictions]).mean(0),
            "epistemic_variance_mm2": epistemic, "aleatoric_variance_mm2": aleatoric,
            "total_variance_mm2": epistemic+aleatoric}
    for key in ("boundary","separation","remaining_head_mm","roi_coverage","global_depth_mm","global_footprint","global_center"):
        if all(key in p for p in predictions):result[key]=torch.stack([p[key] for p in predictions]).mean(0)
    if all("global_conditional_depth_mm" in p for p in predictions):
        gp=torch.stack([p["global_footprint"] for p in predictions]);gm=gp.sum(0,keepdim=True)
        gw=torch.where(gm>0,gp/gm.clamp_min(torch.finfo(gp.dtype).tiny),torch.full_like(gp,1/len(predictions)))
        gd=torch.stack([p["global_conditional_depth_mm"] for p in predictions])
        result["global_conditional_depth_mm"]=(gw*gd).sum(0)
        result["global_remaining_thickness_mm"]=h-result["global_depth_mm"]
        if all("global_conditional_variance_mm2" in p for p in predictions):
            result["global_conditional_variance_mm2"]=(gw*(torch.stack([p["global_conditional_variance_mm2"] for p in predictions])+(gd-result["global_conditional_depth_mm"]).square())).sum(0)
    return result


def fit_conformal(cases, *, alpha=.1, floor_mm=.01):
    """One maximum standardized residual per independent calibration group.

    With exchangeable groups, intervals target simultaneous plate coverage.
    All pixels must be labeled; repeated recordings are grouped, not counted
    as independent calibration plates. Small n can correctly give [0,h].
    """
    if not 0 < alpha < 1 or not math.isfinite(floor_mm) or floor_mm <= 0:
        raise ValueError("invalid conformal alpha or uncertainty floor")
    scores = {}
    for sample, prediction, truth, valid in cases:
        if sample["split"] != "uncertainty_calibration" or not np.all(valid):
            raise ValueError("fit intervals only on fully labeled independent calibration data")
        std = np.sqrt(np.asarray(prediction["total_variance_mm2"]).clip(0))
        residual = np.abs(np.asarray(prediction["depth_mm"])-truth) / np.maximum(std, floor_mm)
        if not np.isfinite(residual).all():
            raise ValueError("invalid calibration residual")
        score = float(residual.max())
        scores[sample["group_id"]] = max(score, scores.get(sample["group_id"], 0))
    return conformal_from_scores(scores, alpha=alpha, floor_mm=floor_mm)


def conformal_from_scores(scores, *, alpha=.1, floor_mm=.01):
    """Streaming equivalent of fit_conformal; maps need not stay in RAM."""
    if not 0 < alpha < 1 or not math.isfinite(floor_mm) or floor_mm <= 0:
        raise ValueError("invalid conformal alpha or uncertainty floor")
    if not scores or not all(math.isfinite(v) and v >= 0 for v in scores.values()):
        raise ValueError("no calibration groups")
    n = len(scores)
    rank = math.ceil((n+1)*(1-alpha))
    q = sorted(scores.values())[rank-1] if rank <= n else None
    return {"alpha": alpha, "floor_mm": floor_mm, "q": q, "groups": sorted(scores),
            "independent_groups": n, "scope": "simultaneous_plate", "vacuous": q is None}


def intervals(prediction, calibration, thickness_mm):
    mean = np.asarray(prediction["depth_mm"])
    if calibration["q"] is None:
        return np.zeros_like(mean), np.full_like(mean, thickness_mm)
    spread = np.maximum(np.sqrt(np.asarray(prediction["total_variance_mm2"]).clip(0)), calibration["floor_mm"])
    radius = calibration["q"]*spread
    return (mean-radius).clip(0, thickness_mm), (mean+radius).clip(0, thickness_mm)
