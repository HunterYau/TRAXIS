"""Known-region quantitative, boundary, instance and multi-resolution objectives."""
import torch
import numpy as np
from scipy.ndimage import distance_transform_edt
from torch.nn import functional as F

from .model import masked_loss
from .objectives import LossOptions


def known_neighborhood(valid):
    # Only derive boundaries where the complete local label neighborhood is
    # known. Padding is unknown, so plate-edge masks are not invented defects.
    return F.avg_pool2d(F.pad(valid.float(),(1,1,1,1)),3,1)==1


def label_boundary(value):
    return F.max_pool2d(value,3,1,1)-(-F.max_pool2d(-value,3,1,1))


def signed_distance_term(probability,truth,valid):
    """Normalized signed pixel-distance regional boundary term.

    Only complete footprints supply global distances. Unknown holes must not
    become background sources. Empty/full plates use regional losses instead.
    The exact physical aspect ratio is unavailable here: use dimensionless
    grid distances, not fabricated millimetres.
    """
    losses=[]
    for p,y,v in zip(probability,truth,valid):
        if not v.all():continue
        if not ((y==0)|(y==1)).all():continue
        mask=y[0].detach().cpu().numpy()>=.5
        if not mask.any() or mask.all():continue
        sdf=distance_transform_edt(~mask)-distance_transform_edt(mask)
        sdf=torch.tensor(sdf/np.hypot(*mask.shape),device=p.device,dtype=torch.float32)[None]
        # Subtract the true-mask constant: same gradient, nonnegative optimum.
        losses.append(((p-y)*sdf).mean())
    return torch.stack(losses).mean() if losses else None


def accuracy_loss(pred,labels,thickness,prepared=None,options=LossOptions()):
    """options.footprint="unbalanced" changes one term here, in its main and global
    copies: expected material loss becomes a plain mean over known pixels. The
    outline BCE, Dice and defect-only depth terms were never class balanced.
    """
    support=prepared["support"] if prepared is not None else None
    active=lambda key,value:support[key] if support is not None else bool(value.any())
    total,terms=masked_loss(pred,labels,thickness,weights={"footprint":0.,"center":.25,"surrogate_center":.25,"depth_mm":1.,"beta_nll":.05},support=support,options=options,prepared=prepared)
    h=thickness.reshape(-1,1,1,1)
    if "footprint" in labels:
        truth,valid=labels["footprint"]
        if active("footprint",valid):
            p=torch.where(valid,pred["footprint"],0.)
            target=torch.where(valid,truth,0.)
            proper=F.binary_cross_entropy_with_logits(pred["footprint_logits"],target,reduction="none")[valid].mean()
            terms["footprint"]=proper;total=total+proper
            # Soft Dice is auxiliary to BCE, not a probability calibration loss.
            dice=1-(2*(p*target).sum()+1)/(p.sum()+target.sum()+1)
            terms["dice"]=dice;total=total+.5*dice
            neighborhood=prepared["footprint_neighborhood"] if prepared is not None else known_neighborhood(valid)
            if active("footprint_neighborhood",neighborhood):
                edge=prepared["boundary"] if prepared is not None else label_boundary(target)
                boundary=F.binary_cross_entropy_with_logits(pred["boundary_logits"],edge,reduction="none")[neighborhood].mean()
                terms["boundary"]=boundary;total=total+.25*boundary
                if "global_center_logits" in pred:
                    direct=F.smooth_l1_loss(label_boundary(pred["footprint"]),edge,reduction="none",beta=.1)[neighborhood].mean()
                    terms["footprint_boundary"]=direct;total=total+.25*direct
            if "global_center_logits" in pred:
                if prepared is not None:
                    distance=((pred["footprint"]-target)*prepared["signed_distance"]).mean() if support.get("signed_distance") else None
                else:distance=signed_distance_term(pred["footprint"],target,valid)
                if distance is not None:
                    terms["footprint_signed_distance"]=distance;total=total+.1*distance
            # Every coarse target cell must be fully known; values are exact
            # area averages, never missing-label zeros.
            for factor in (2,4):
                if min(target.shape[-2:])<factor:continue
                known=prepared[f"footprint_scale_{factor}"] if prepared is not None else F.avg_pool2d(valid.float(),factor,factor)==1
                if active(f"footprint_scale_{factor}",known):
                    loss=(F.avg_pool2d(p,factor,factor)-F.avg_pool2d(target,factor,factor)).square()[known].mean()
                    terms[f"footprint_scale_{factor}"]=loss;total=total+.1*loss
    if "depth_mm" in labels:
        truth,valid=labels["depth_mm"]
        positive=valid&(truth>0)
        if active("depth_mm_positive",positive):
            # Physical depth is supervised independently of occupancy, avoiding
            # the old probability-weighted detected-defect depth report.
            loss=F.smooth_l1_loss(pred["conditional_depth_mm"]/h,torch.where(valid,truth,0.)/h,reduction="none",beta=.05)[positive].mean()
            remaining=F.smooth_l1_loss(pred["remaining_head_mm"]/h,1-torch.where(valid,truth,0.)/h,reduction="none",beta=.05)[positive].mean()
            consistency=((pred["remaining_head_mm"]+pred["conditional_depth_mm"]-h)/h).square()[positive].mean()
            terms.update(physical_depth=loss,remaining_head=remaining,head_consistency=consistency)
            total=total+loss+.5*remaining+.1*consistency
        for factor in (2,4):
            if min(truth.shape[-2:])<factor:continue
            known=prepared[f"depth_mm_scale_{factor}"] if prepared is not None else F.avg_pool2d(valid.float(),factor,factor)==1
            if active(f"depth_mm_scale_{factor}",known):
                a=F.avg_pool2d(pred["depth_mm"]/h,factor,factor)
                b=F.avg_pool2d(torch.where(valid,truth,0.)/h,factor,factor)
                loss=(a-b).abs()[known].mean()
                terms[f"loss_scale_{factor}"]=loss;total=total+.1*loss
    if "instance_id" in labels and options.separation:
        ids,valid=labels["instance_id"]
        ids=torch.where(valid,ids,0.)
        neighborhood=prepared["instance_id_neighborhood"] if prepared is not None else known_neighborhood(valid)
        foreground=ids>0
        # Distinct foreground IDs touching each other define separation seams;
        # exterior/background boundaries are handled by the footprint task.
        maximum=F.max_pool2d(ids,3,1,1)
        minimum=-F.max_pool2d(torch.where(foreground,-ids,torch.full_like(ids,-1e6)),3,1,1)
        seam=(foreground&(maximum!=minimum)).float()
        if active("instance_id_neighborhood",neighborhood):
            loss=F.binary_cross_entropy_with_logits(pred["separation_logits"],seam,reduction="none")[neighborhood].mean()
            terms["instance_separation"]=loss;total=total+.25*loss
    # Global reconstruction remains directly trained even when ROI proposals
    # miss a defect; local selection never uses true defect labels.
    if "footprint" in labels and active("footprint",labels["footprint"][1]):
        truth,valid=labels["footprint"]
        logits=pred.get("global_footprint_logits",torch.logit(pred["global_footprint"].clamp(1e-6,1-1e-6)))
        loss=F.binary_cross_entropy_with_logits(logits,torch.where(valid,truth,0.),reduction="none")[valid].mean()
        terms["global_footprint"]=loss;total=total+.2*loss
    if "global_center_logits" in pred:
        global_pred={k.removeprefix("global_"):v for k,v in pred.items() if k.startswith("global_")}
        auxiliary,details=masked_loss(global_pred,labels,thickness,weights={"footprint":0.,"center":.25,"surrogate_center":.25,"depth_mm":1.,"beta_nll":.05},support=support,options=options,prepared=prepared)
        total=total+.2*auxiliary
        for key,value in details.items():
            if key!="footprint":terms["global_"+key]=value
        if "depth_mm" in labels:
            truth,valid=labels["depth_mm"];positive=valid&(truth>0)
            if active("depth_mm_positive",positive):
                loss=F.smooth_l1_loss(pred["global_conditional_depth_mm"]/h,torch.where(valid,truth,0.)/h,reduction="none",beta=.05)[positive].mean()
                terms["global_physical_depth"]=loss;total=total+.2*loss
    return total,terms
