"""Opt-in training objectives. Defaults reproduce every earlier run exactly."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class LossOptions:
    """center: "balanced" (original one-pixel target) or "gaussian_focal".
    footprint: "balanced" (original) or "unbalanced" (no forced 50/50
    defect/background weight in any loss that can widen the outline).
    separation: False stops training the touching-defect seam head.
    """
    center: str = "balanced"
    center_sigma_mm: float = 4.
    footprint: str = "balanced"
    separation: bool = True

    def __post_init__(self):
        if self.center not in ("balanced","gaussian_focal") or self.footprint not in ("balanced","unbalanced") or type(self.separation) is not bool:
            raise ValueError("unknown center, footprint or separation objective")
        if not math.isfinite(self.center_sigma_mm) or self.center_sigma_mm<=0:raise ValueError("positive finite center width in millimetres required")


def center_focal(logits,heatmap,valid):
    """Penalty-reduced focal loss (CenterNet form, alpha=2, beta=4).

    Only the exact center pixel is a positive. Pixels near it are penalized
    less, by (1-target)^4; easy background contributes almost nothing. The sum
    is divided by the number of known centers, or by one on a healthy plate.
    Unknown pixels contribute neither loss nor gradient.
    """
    logits=torch.where(valid,logits,0.)
    p=logits.sigmoid();positive=valid&(heatmap==1);negative=valid&~positive
    hit=-(1-p).square()*F.logsigmoid(logits)
    miss=-(1-heatmap).clamp_min(0).pow(4)*p.square()*F.logsigmoid(-logits)
    return (hit*positive+miss*negative).sum()/positive.sum().clamp_min(1)


def initialize_center_bias(model,prior=.01):
    """Start a FRESH center head near "no center here" instead of 0.5 everywhere."""
    value=math.log(prior/(1-prior))
    with torch.no_grad():
        if model.config.architecture=="accuracy":model.head.tasks[2][-1].bias.fill_(value)
        elif model.config.task_blocks:model.task_adapters[2][-1].bias.fill_(value)
        else:model.head.bias[3]=value
