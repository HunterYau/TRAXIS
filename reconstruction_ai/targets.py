"""CPU-only reusable target geometry; unknown labels never become distances."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import distance_transform_edt

from .center_metrics import peaks


def center_heatmap(value,valid,plate_m,sigma_mm):
    """Gaussian around each KNOWN center; exactly 1 at the labeled pixel.

    Width is physical (mm) on each axis, but never less than one pixel, so the
    target means the same thing at every map resolution.
    """
    rows,cols=value.shape
    dy,dx=plate_m[1]*1000/rows,plate_m[0]*1000/cols
    sy,sx=max(sigma_mm,dy),max(sigma_mm,dx)
    y,x=np.arange(rows)[:,None]*dy,np.arange(cols)[None]*dx
    result=np.zeros((rows,cols),np.float32)
    for row,col in peaks(np.where(valid,value,0.),.5):
        result=np.maximum(result,np.exp(-.5*(((y-row*dy)/sy)**2+((x-col*dx)/sx)**2)))
    return result.astype(np.float32)


def prepare_targets(labels,plate_m,center_sigma_mm=None):
    support={};out={"support":support}
    for name,(value,valid) in labels.items():
        known=torch.where(valid,value,0.)
        support[name]=bool(valid.any())
        support[name+"_positive"]=bool((valid&(known>0)).any())
        support[name+"_zero"]=bool((valid&(known==0)).any())
        if name in ("footprint","instance_id"):
            neighborhood=F.avg_pool2d(F.pad(valid.float(),(1,1,1,1)),3,1)==1
            support[name+"_neighborhood"]=bool(neighborhood.any());out[name+"_neighborhood"]=neighborhood
        if name in ("footprint","depth_mm"):
            for factor in (2,4):
                if min(valid.shape[-2:])<factor:continue
                coarse=F.avg_pool2d(valid.float(),factor,factor)==1
                support[f"{name}_scale_{factor}"]=bool(coarse.any());out[f"{name}_scale_{factor}"]=coarse
        if name=="center" and center_sigma_mm is not None:
            out["center_heatmap"]=torch.tensor(center_heatmap(value[0,0].numpy(),valid[0,0].numpy(),plate_m,center_sigma_mm))[None,None]
        if name=="footprint":
            out["boundary"]=F.max_pool2d(known,3,1,1)-(-F.max_pool2d(-known,3,1,1))
            mask=known[0,0].numpy()
            eligible=bool(valid.all()) and np.isin(mask,[0.,1.]).all() and mask.any() and not mask.all()
            support["signed_distance"]=bool(eligible)
            if eligible:
                spacing=(plate_m[1]/mask.shape[0],plate_m[0]/mask.shape[1])
                sdf=distance_transform_edt(~(mask>0),sampling=spacing)-distance_transform_edt(mask>0,sampling=spacing)
                out["signed_distance"]=torch.tensor(sdf/np.hypot(*plate_m[:2]),dtype=torch.float32)[None,None]
    return out
