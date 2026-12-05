"""Ensemble moments and specimen-group split-conformal depth intervals."""
import math

import numpy as np
import torch


@torch.no_grad()
def predict(models, observation, mc_passes=1):
    if not models or mc_passes < 1:
        raise ValueError("nonempty ensemble and positive pass count required")
    predictions = []
    for model in models:
        previous = model.training
        try:
            model.eval()
            # GroupNorm stays deterministic. Enable only dropout for MC sampling.
            if mc_passes > 1:
                for layer in model.modules():
                    if isinstance(layer, (torch.nn.Dropout, torch.nn.Dropout2d)):
                        layer.train()
            for _ in range(mc_passes):
                predictions.append(model(observation))
        finally:
            model.train(previous)
    depths = torch.stack([p["depth_mm"] for p in predictions])
    mean = depths.mean(0)
    epistemic = depths.var(0, unbiased=False)
    aleatoric = torch.stack([p["aleatoric_variance_mm2"] for p in predictions]).mean(0)
    return {"depth_mm": mean, "remaining_thickness_mm": observation["thickness_mm"].reshape(-1,1,1,1)-mean,
            "footprint": torch.stack([p["footprint"] for p in predictions]).mean(0),
            "center": torch.stack([p["center"] for p in predictions]).mean(0),
            "epistemic_variance_mm2": epistemic, "aleatoric_variance_mm2": aleatoric,
            "total_variance_mm2": epistemic+aleatoric}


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
