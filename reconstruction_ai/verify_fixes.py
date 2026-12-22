"""Before/after numbers for the opt-in center and outline objectives.

No waveform, network or plate is involved: this asks which map minimizes each
loss when the true location or size is uncertain. That map is what a perfectly
trained network would output, so it isolates the loss from everything else.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .accuracy import AccuracyReconstructor
from .accuracy_loss import accuracy_loss
from .model import masked_loss
from .objectives import LossOptions
from .targets import prepare_targets


def center_optimum(uncertainty_mm,pixel_mm=500/256,sigma_mm=4.,size=65,total_pixels=65536):
    """Best center score at each pixel for a Gaussian location uncertainty."""
    axis=(np.arange(size)-size//2)*pixel_mm
    r2=axis[:,None]**2+axis[None]**2
    here=np.exp(-r2/(2*uncertainty_mm**2));here/=here.sum()
    old=here/(here+(1-here)/(total_pixels-1))
    # Expected easy-background weight (1-target)^4 over all other true centers.
    from scipy.signal import fftconvolve
    offsets=(np.arange(2*size-1)-(size-1))*pixel_mm
    kernel=(1-np.exp(-(offsets[:,None]**2+offsets[None]**2)/(2*max(sigma_mm,pixel_mm)**2)))**4
    away=fftconvolve(here,kernel,mode="valid").clip(1e-12)
    p=np.linspace(.001,.999,999)
    hit=(1-p)**2*-np.log(p);miss=p**2*-np.log(1-p)
    new=p[(here[...,None]*hit+away[...,None]*miss).argmin(-1)]
    diameter=lambda mask:float(2*np.sqrt(mask.sum()*pixel_mm**2/np.pi))
    return {"location_uncertainty_mm":uncertainty_mm,
            **{f"{name}_{key}":value for name,score in (("before",old),("after",new))
               for key,value in (("peak_score",float(score.max())),("region_above_0.5_mm",diameter(score>.5)),("region_above_0.3_mm",diameter(score>.3)))}}


def outline_optimum(kind,radii_mm=(12.,13.5,15.,16.5,18.),plate_mm=500.,grid=64,window_mm=125.,steps=400):
    """Outline diameter that minimizes the loss when radius is uncertain.

    The map is a window at the 256-grid pixel size, scored by the real loss
    code. A full 500 mm / 256-grid map gave the same diameters.
    """
    pixel=window_mm/grid;h=torch.tensor([3.175]);axis=(np.arange(grid)+.5)*pixel-window_mm/2
    r=np.hypot(axis[:,None],axis[None]);ok=torch.ones(1,1,grid,grid,dtype=torch.bool);cases=[]
    for radius in radii_mm:
        mask=torch.tensor((r<=radius).astype(np.float32))[None,None]
        labels={"footprint":(mask,ok),"depth_mm":(mask*1.5,ok)}
        cases.append((labels,prepare_targets(labels,[window_mm/1000,window_mm/1000,.003175])))
    logits=torch.zeros(1,1,grid,grid,requires_grad=True);optimizer=torch.optim.Adam([logits],lr=.1)
    inverse=lambda v:float(np.log(np.expm1(v-.05)));fraction=1.5/3.175
    fixed=torch.zeros(1,7,grid,grid);fixed[:,0]=inverse(60*fraction);fixed[:,1]=inverse(60*(1-fraction));fixed[:,4]=float(np.log((1-fraction)/fraction))
    for _ in range(steps):
        out=AccuracyReconstructor.outputs(torch.cat([logits,fixed],1),h.reshape(1,1,1,1));loss=0.
        for labels,aux in cases:
            if kind.startswith("accuracy"):
                option=LossOptions(footprint="unbalanced" if kind=="accuracy-unbalanced" else "balanced")
                loss=loss+accuracy_loss({**out,**{"global_"+k:v for k,v in out.items()}},labels,h,aux,option)[0]
            else:loss=loss+masked_loss(out,labels,h,support=aux["support"],options=LossOptions(footprint=kind),prepared=aux)[0]
        optimizer.zero_grad();loss.backward();optimizer.step()
    area=float((logits>0).sum())*pixel**2
    return {"loss":kind,"median_true_diameter_mm":2*float(np.median(radii_mm)),"outline_diameter_mm":float(2*np.sqrt(area/np.pi))}


def evidence():
    return {"scope":"minimizers of the losses under stated uncertainty; not network accuracy",
            "center":[center_optimum(u) for u in (2.,4.,8.)],
            "outline":[outline_optimum(kind) for kind in ("balanced","unbalanced","accuracy","accuracy-unbalanced")]}


if __name__=="__main__":
    from .train import save_json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);result=evidence();a.output.parent.mkdir(parents=True,exist_ok=True);save_json(a.output,result);print(json.dumps(result,indent=1))
