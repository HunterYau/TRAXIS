"""CPU-only reusable target geometry; unknown labels never become distances."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import distance_transform_edt


def prepare_targets(labels,plate_m):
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
