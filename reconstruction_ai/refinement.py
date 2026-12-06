"""Detached, deterministic physical ROI proposals; no label-derived proposals."""
import numpy as np
from scipy.ndimage import label,maximum_filter,distance_transform_edt


def propose_regions(center,footprint,plate_m,count,threshold,min_separation_mm):
    center=np.asarray(center,float);footprint=np.asarray(footprint,float)
    if center.shape!=footprint.shape or center.ndim!=2 or not np.isfinite(center).all() or not np.isfinite(footprint).all():
        raise ValueError("finite aligned center/footprint proposals required")
    if count<0 or not 0<=threshold<=1 or min_separation_mm<=0:raise ValueError("invalid proposal settings")
    dy,dx=plate_m[1]*1000/center.shape[0],plate_m[0]*1000/center.shape[1]
    components,n=label(footprint>=.5)
    peaks=(center>=threshold)&(center==maximum_filter(center,size=3,mode="constant"))
    plateaus,npk=label(peaks);candidates=[]
    for i in range(1,npk+1):
        ys,xs=np.nonzero(plateaus==i);j=np.argmin((ys-ys.mean())**2+(xs-xs.mean())**2)
        y,x=int(ys[j]),int(xs[j]);candidates.append((float(center[y,x]*(.5+.5*footprint[y,x])),y,x,"center"))
    # Every disconnected footprint gets a candidate even if its center is weak.
    distance=distance_transform_edt(footprint>=.5,sampling=(dy,dx))
    for i in range(1,n+1):
        y,x=np.unravel_index(np.argmax(np.where(components==i,distance,-1)),center.shape)
        candidates.append((float(footprint[y,x]*.5),int(y),int(x),"footprint-fallback"))
    selected=[];covered=set()
    while candidates and len(selected)<count:
        candidates.sort(key=lambda q:(-(q[0]+(.25 if components[q[1],q[2]]>0 and components[q[1],q[2]] not in covered else 0)),q[1],q[2],q[3]))
        score,y,x,source=candidates.pop(0)
        if any(np.hypot((y-p[0])*dy,(x-p[1])*dx)<min_separation_mm for p in selected):continue
        selected.append((y,x,score,source));covered.add(int(components[y,x]))
    return selected
