"""Metrics on the common physical cell grid, independently tested by hand cases."""
import math

import numpy as np
from scipy.ndimage import label
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.optimize import linear_sum_assignment
from .center_metrics import center_metrics

UNDERESTIMATE_MM = .1   # "too shallow" means more than this
MERGE_FRACTION = .1     # share of a true defect a prediction must cover to count as joining it


def errors(prediction, truth, valid):
    valid = np.asarray(valid, bool)
    if not valid.any():
        return {"mae_mm": None, "rmse_mm": None, "pixels": 0}
    e = np.asarray(prediction)[valid] - np.asarray(truth)[valid]
    if not np.isfinite(e).all():
        raise ValueError("nonfinite supervised metric")
    return {"mae_mm": float(np.abs(e).mean()), "rmse_mm": float(np.sqrt((e*e).mean())), "pixels": int(valid.sum())}


def overlap(pred, truth):
    p, g = np.asarray(pred, bool), np.asarray(truth, bool)
    inter, union, total = (p & g).sum(), (p | g).sum(), p.sum() + g.sum()
    return {"dice": float(2*inter/total) if total else 1., "iou": float(inter/union) if union else 1.}


def boundary_metrics(pred,truth,valid,plate_m,tolerance_mm=2.):
    known=binary_erosion(np.asarray(valid,bool),structure=np.ones((3,3)),border_value=0)
    a=np.asarray(pred,bool);b=np.asarray(truth,bool)
    a=(a^binary_erosion(a))&known;b=(b^binary_erosion(b))&known
    na,nb=int(a.sum()),int(b.sum())
    if not na or not nb:
        return {"mean_surface_distance_mm":0. if na==nb==0 and known.any() else None,
                "hausdorff95_mm":0. if na==nb==0 and known.any() else None,
                "boundary_f1":1. if na==nb==0 and known.any() else 0. if known.any() else None,
                "predicted_boundary_pixels":na,"true_boundary_pixels":nb,"tolerance_mm":tolerance_mm}
    spacing=(plate_m[1]*1000/a.shape[0],plate_m[0]*1000/a.shape[1])
    pa=distance_transform_edt(~b,sampling=spacing)[a]
    pb=distance_transform_edt(~a,sampling=spacing)[b]
    precision=float((pa<=tolerance_mm).mean());recall=float((pb<=tolerance_mm).mean())
    return {"mean_surface_distance_mm":float((pa.mean()+pb.mean())/2),"hausdorff95_mm":float(np.percentile(np.r_[pa,pb],95)),
            "boundary_f1":2*precision*recall/(precision+recall) if precision+recall else 0.,
            "predicted_boundary_pixels":na,"true_boundary_pixels":nb,"tolerance_mm":tolerance_mm}


def probability_metrics(probability,target,valid,bins=10):
    p=np.asarray(probability)[valid];y=np.asarray(target)[valid]
    if not len(p):return {"brier":None,"ece":None,"pixels":0}
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError("invalid predicted probability")
    ece=0.
    bucket=np.minimum((p*bins).astype(int),bins-1)
    for i in range(bins):
        selected=bucket==i
        if selected.any():ece+=selected.mean()*abs(p[selected].mean()-y[selected].mean())
    return {"brier":float(np.mean((p-y)**2)),"ece":float(ece),"pixels":len(p),"bins":bins}


def instances(mask, plate_m, depth=None, *, center=None, center_threshold=.5, min_separation_mm=2., instance_ids=None,barrier=None):
    """4-connectivity; adjacent/overlapping true holes require instance labels.

    Components carry their own spatial depth. Never zip independent depth lists.
    No minimum-area filter is applied to quietly discard false detections.
    """
    mask = np.asarray(mask, bool)
    if instance_ids is not None:
        ids=np.asarray(instance_ids)
        if ids.shape!=mask.shape or (ids<0).any() or not np.equal(ids,np.floor(ids)).all() or not np.array_equal(ids>0,mask):
            raise ValueError("instance IDs must exactly partition the supplied footprint")
    elif center is not None:
        from .instances import separate
        ids=separate(mask,center,plate_m,center_threshold,min_separation_mm,barrier=barrier)
    else:
        ids,_=label(mask)
    height, width = mask.shape
    dx, dy = plate_m[0]*1000/width, plate_m[1]*1000/height
    result = []
    for i in np.unique(ids[ids>0]):
        selected = ids == i
        yy, xx = np.nonzero(selected)
        area = float(len(xx)*dx*dy)
        result.append({"id": int(i), "mask": selected,
                       "centroid_mm": [float((xx.mean()+.5)*dx), float((yy.mean()+.5)*dy)],
                       "area_mm2": area, "equivalent_diameter_mm": float(2*math.sqrt(area/math.pi)),
                       "mean_depth_mm": float(np.asarray(depth)[selected].mean()) if depth is not None else None,
                       "max_depth_mm": float(np.asarray(depth)[selected].max()) if depth is not None else None})
    return result


def match_instances(predicted, truth, min_iou=.1):
    if not 0 < min_iou <= 1:
        raise ValueError("matching IoU threshold must be in (0,1]")
    n, m = len(predicted), len(truth)
    ious = np.zeros((n, m))
    for i, p in enumerate(predicted):
        for j, g in enumerate(truth):
            ious[i, j] = overlap(p["mask"], g["mask"])["iou"]
    matched = []
    if n and m:
        # Cardinality dominates IoU; invalid pairs cannot steal a valid match.
        cost = -(ious >= min_iou).astype(float)*(max(n, m)+1.) - ious
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if ious[i, j] < min_iou:
                continue
            p, g = predicted[i], truth[j]
            depth_error = None
            if p["mean_depth_mm"] is not None and g["mean_depth_mm"] is not None:
                depth_error = abs(p["mean_depth_mm"] - g["mean_depth_mm"])
            matched.append({"predicted_id": p["id"], "true_id": g["id"], "iou": float(ious[i, j]),
                            "localization_error_mm": float(np.linalg.norm(np.subtract(p["centroid_mm"], g["centroid_mm"]))),
                            "diameter_error_mm": abs(p["equivalent_diameter_mm"] - g["equivalent_diameter_mm"]),
                            "area_error_mm2": abs(p["area_mm2"] - g["area_mm2"]),
                            "mean_depth_error_mm": depth_error})
    return {"matched": matched, "true_defects": m, "predicted_defects": n,
            "false_positives": n-len(matched), "missed_defects": m-len(matched),
            "precision": len(matched)/n if n else None, "recall": len(matched)/m if m else None}


def defect_report(predicted, truth, matching, physical_depth, true_depth):
    """Per-defect errors with a sign. bias = predicted - true; negative is too shallow.

    Depth is the conditional physical depth. Errors describe matched defects
    only, so misses and false alarms are part of the same record.
    """
    guesses, actual = {p["id"]: p for p in predicted}, {g["id"]: g for g in truth}
    rows = []
    for m in matching["matched"]:
        p, g = guesses[m["predicted_id"]], actual[m["true_id"]]
        bias = shallow = None
        if true_depth is not None:
            bias = p["mean_depth_mm"] - g["mean_depth_mm"]
            # Every pixel of the true defect, including ones the outline missed.
            shallow = max(0., float((np.asarray(true_depth, float)-physical_depth)[g["mask"]].max()))
        rows.append({"predicted_id": p["id"], "true_id": g["id"], "true_centroid_mm": g["centroid_mm"], "predicted_centroid_mm": p["centroid_mm"],
                     "true_diameter_mm": g["equivalent_diameter_mm"], "predicted_diameter_mm": p["equivalent_diameter_mm"],
                     "true_depth_mm": g["mean_depth_mm"], "predicted_depth_mm": p["mean_depth_mm"] if true_depth is not None else None,
                     "location_error_mm": m["localization_error_mm"], "diameter_bias_mm": p["equivalent_diameter_mm"]-g["equivalent_diameter_mm"],
                     "depth_bias_mm": bias, "underestimated": None if bias is None else bool(bias < -(UNDERESTIMATE_MM+1e-6)),
                     "worst_pixel_underestimate_mm": shallow})
    merged = []
    for p in predicted:
        joined = [g["id"] for g in truth if (p["mask"] & g["mask"]).sum() >= MERGE_FRACTION*g["mask"].sum()]
        if len(joined) > 1:
            merged.append({"predicted_id": p["id"], "true_ids": joined})
    mean = lambda values: float(np.mean(values)) if values else None
    biases = [r["depth_bias_mm"] for r in rows if r["depth_bias_mm"] is not None]
    return {"true_defects": len(truth), "predicted_defects": len(predicted), "misses": matching["missed_defects"], "false_alarms": matching["false_positives"],
            "matched": rows, "merged_predictions": merged, "merge_fraction": MERGE_FRACTION,
            "depth_statistic": "conditional_physical_depth", "underestimate_threshold_mm": UNDERESTIMATE_MM, "depth_scored_defects": len(biases),
            "depth_abs_error_mm": mean([abs(b) for b in biases]), "depth_bias_mm": mean(biases), "underestimated_defects": sum(bool(r["underestimated"]) for r in rows),
            "worst_underestimate_defect_mean_mm": max([max(0., -b) for b in biases], default=None),
            "worst_underestimate_pixel_mm": max([r["worst_pixel_underestimate_mm"] for r in rows if r["worst_pixel_underestimate_mm"] is not None], default=None),
            "diameter_abs_error_mm": mean([abs(r["diameter_bias_mm"]) for r in rows]), "diameter_bias_mm": mean([r["diameter_bias_mm"] for r in rows]),
            "location_error_mm": mean([r["location_error_mm"] for r in rows])}


def evaluate(prediction, labels, plate_m, threshold=.5, min_iou=.1, *, instance_mode="components", center_threshold=.5,min_separation_mm=2.,center_tolerance_mm=10.):
    p = np.asarray(prediction["footprint"])
    depth = np.asarray(prediction["depth_mm"])
    physical_depth=np.asarray(prediction.get("conditional_depth_mm",depth))
    if p.shape != depth.shape or physical_depth.shape!=depth.shape or depth.ndim != 2 or not np.isfinite(p).all() or not np.isfinite(depth).all() or not np.isfinite(physical_depth).all():
        raise ValueError("evaluation requires finite footprint/depth maps on one grid")
    for target, valid in labels.values():
        if np.shape(target) != depth.shape or np.shape(valid) != depth.shape:
            raise ValueError("prediction and known-label grids must match")
    result = {}
    if "center" in labels and "center" in prediction:
        target,valid=labels["center"]
        result["centers"]=center_metrics(prediction["center"],target,valid,plate_m,center_threshold,center_tolerance_mm)
        if "global_center" in prediction:result["global_centers"]=center_metrics(prediction["global_center"],target,valid,plate_m,center_threshold,center_tolerance_mm)
    if "roi_coverage" in prediction:
        coverage=np.asarray(prediction["roi_coverage"])
        result["refinement_coverage"]={"plate_mean":float(coverage.mean())}
        if "footprint" in labels:
            target,valid=labels["footprint"];known_defect=valid&(target>=.5)
            result["refinement_coverage"]["true_defect_mean"]=float(coverage[known_defect].mean()) if known_defect.any() else None
    if "depth_mm" in labels:
        target, valid = labels["depth_mm"]
        result["material_loss_whole_known"] = errors(depth, target, valid)
        result["remaining_thickness_whole_known"] = errors(plate_m[2]*1000-depth, plate_m[2]*1000-target, valid)
        damaged = valid & (target > 0)
        result["material_loss_defect_known"] = errors(depth, target, damaged)
        result["physical_depth_defect_known"]=errors(physical_depth,target,damaged)
        result["physical_remaining_defect_known"]=errors(plate_m[2]*1000-physical_depth,plate_m[2]*1000-target,damaged)
        if "conditional_lower_mm" in prediction:
            lower,upper=prediction["conditional_lower_mm"],prediction["conditional_upper_mm"]
            result["conditional_uncertainty_defect_known"]={
                "coverage":float(((lower<=target)&(target<=upper))[damaged].mean()) if damaged.any() else None,
                "width_mm":float((upper-lower)[damaged].mean()) if damaged.any() else None}
        if np.all(valid):
            pixel_area = plate_m[0]*plate_m[1]*1e6 / target.size
            result["volume_absolute_error_mm3"] = float(abs(depth.sum()-target.sum()) * pixel_area)
        if "lower_mm" in prediction:
            lower, upper = prediction["lower_mm"], prediction["upper_mm"]
            if np.any(np.asarray(lower) > np.asarray(upper)):
                raise ValueError("invalid uncertainty interval")
            for name, mask in (("whole_known", valid), ("defect_known", damaged)):
                result["uncertainty_" + name] = {
                    "coverage": float(((lower <= target) & (target <= upper))[mask].mean()) if mask.any() else None,
                    "width_mm": float((upper-lower)[mask].mean()) if mask.any() else None}
        if "total_variance_mm2" in prediction and valid.sum() >= 2:
            std = np.sqrt(prediction["total_variance_mm2"])[valid]
            err = np.abs(depth-target)[valid]
            result["uncertainty_error_pearson"] = (float(np.corrcoef(std, err)[0, 1])
                if std.std() > 0 and err.std() > 0 else None)
    if "footprint" in labels:
        target, valid = labels["footprint"]
        mask, truth = p >= threshold, target >= .5
        result["overlap_known"] = overlap(mask[valid], truth[valid]) if valid.any() else {"dice": None, "iou": None}
        result["boundary"]=boundary_metrics(mask,truth,valid,plate_m)
        result["footprint_probability"]=probability_metrics(p,target,valid)
        area = plate_m[0]*plate_m[1]*1e6 / target.size
        result["false_positive_area_mm2"] = float((mask & ~truth & valid).sum()*area)
        result["missed_area_mm2"] = float((~mask & truth & valid).sum()*area)
        if np.all(valid):
            true_depth = None
            if "depth_mm" in labels and np.all(labels["depth_mm"][1]):
                true_depth = labels["depth_mm"][0]
            true_ids=labels.get("instance_id")
            true_ids=true_ids[0] if true_ids is not None and np.all(true_ids[1]) else None
            if instance_mode not in ("components","center"): raise ValueError("unknown instance extraction method")
            center=prediction.get("center") if instance_mode=="center" else None
            if instance_mode=="center" and center is None: raise ValueError("center separation requires center probability map")
            predicted=instances(mask,plate_m,physical_depth,center=center,center_threshold=center_threshold,min_separation_mm=min_separation_mm,barrier=prediction.get("separation"))
            ground=instances(truth,plate_m,true_depth,instance_ids=true_ids)
            result["instances"] = match_instances(predicted,ground,min_iou)
            if "conditional_depth_mm" in prediction or true_depth is None:
                result["defects"] = defect_report(predicted, ground, result["instances"], physical_depth, true_depth)
            result["instances"]["truth_source"]="instance_id" if true_ids is not None else "footprint_components"
            result["instances"]["depth_statistic"]="conditional_physical_depth" if "conditional_depth_mm" in prediction else "legacy_depth_field"
    return result
