"""Explicit D4 sensor/label transformations with physical eligibility guards."""
import copy

import numpy as np
import torch

TRANSFORMS=("r0","r90","r180","r270","mx","mx_r90","mx_r180","mx_r270")


def parts(transform):
    if transform not in TRANSFORMS: raise ValueError("unknown square/rectangle symmetry")
    reflected=transform.startswith("mx")
    angle=transform.split("_")[-1] if "_" in transform else "r0" if transform=="mx" else transform
    return reflected,int(angle[1:])//90


def coordinates(xy,transform):
    xy=np.asarray(xy,float).copy()
    reflected,k=parts(transform)
    if reflected: xy[...,0]=1-xy[...,0]
    for _ in range(k): xy=np.stack([1-xy[...,1],xy[...,0]],axis=-1)
    return xy


def spatial(value,transform):
    reflected,k=parts(transform)
    result=value.flip(-1) if reflected else value
    return torch.rot90(result,-k,(-2,-1))


def sensor_permutation(sample,transform):
    if transform=="r0": return np.arange(len(sample["sensors_xy_m"]))
    policy=sample.get("symmetry",{})
    if (transform not in policy.get("allowed",[]) or not policy.get("source")
            or any(policy.get(key) is not True for key in ("isotropic","boundary_invariant","sensor_equivalent"))):
        raise ValueError("symmetry requires explicit material/boundary/transducer invariance and approval metadata")
    if sample["observable"] not in ("voltage_v","arbitrary"):
        scalar=(sample["observable"] in ("displacement_m","velocity_m_s") and sample.get("observable_component")=="out_of_plane")
        if not scalar or policy.get("scalar_response") is not True:
            raise ValueError("mechanical vector/strain symmetry needs an explicitly invariant scalar component or orientation adapter")
    _,k=parts(transform)
    w,h=sample["plate_m"][:2]
    if k%2 and not np.isclose(w,h,rtol=0,atol=1e-12):
        raise ValueError("quarter-turn symmetry requires a square plate")
    sensors=np.asarray(sample["sensors_xy_m"])/[w,h]
    moved=coordinates(sensors,transform)
    distances=np.linalg.norm(moved[:,None,:]-sensors[None,:,:],axis=-1)
    mapping=distances.argmin(1)
    if np.any(distances[np.arange(len(sensors)),mapping]>1e-7) or len(set(mapping))!=len(sensors):
        raise ValueError("requested transformation is not an automorphism of this sensor layout")
    return mapping


def transform_sample(sample,transform,observed=None):
    """Return metadata and old-to-new record permutation without opening traces.

    File references follow their remapped TX/RX action; availability and an
    optional full-scan acquired mask follow exactly the same permutation.
    Independent IDs and split remain unchanged. Never persist as a new specimen.
    """
    mapping=sensor_permutation(sample,transform)
    result=copy.deepcopy(sample)
    for record in result["records"]:
        record["tx"],record["rx"]=int(mapping[record["tx"]]),int(mapping[record["rx"]])
    order=sorted(range(len(result["records"])),key=lambda i:(result["records"][i]["tx"],result["records"][i]["rx"],result["records"][i]["frequency_hz"]))
    inverse=np.argsort(order)
    result["records"]=[result["records"][i] for i in order]
    result["augmentation_transform"]=transform
    return result,inverse,None if observed is None else np.asarray(observed,bool)[order]


def transform_labels(labels,transform):
    return {name:(spatial(value,transform),spatial(valid,transform)) for name,(value,valid) in labels.items()}
