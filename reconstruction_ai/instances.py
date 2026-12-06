"""Center-seeded geodesic separation; no new dependency or physics calls."""
import heapq

import numpy as np
from scipy.ndimage import distance_transform_edt,label,maximum_filter


def separate(mask,center,plate_m,threshold=.5,min_separation_mm=2.,max_seeds=64,barrier=None):
    mask=np.asarray(mask,bool)
    center=np.asarray(center,float)
    barrier=np.zeros_like(center) if barrier is None else np.asarray(barrier,float)
    if barrier.shape!=mask.shape or not np.isfinite(barrier).all() or (barrier<0).any() or (barrier>1).any():raise ValueError("invalid separation probability")
    if mask.shape!=center.shape or not np.isfinite(center).all() or not 0<threshold<=1 or min_separation_mm<=0:
        raise ValueError("invalid center separation inputs")
    dy,dx=plate_m[1]*1000/mask.shape[0],plate_m[0]*1000/mask.shape[1]
    candidates=(center>=threshold)&mask&(center==maximum_filter(center,size=3,mode="constant"))
    plateaus,n=label(candidates)
    points=[]
    for i in range(1,n+1):
        ys,xs=np.nonzero(plateaus==i)
        centroid=np.array([ys.mean(),xs.mean()])
        j=np.argmin((ys-centroid[0])**2+(xs-centroid[1])**2)
        points.append((float(center[ys[j],xs[j]]),int(ys[j]),int(xs[j])))
    points.sort(key=lambda p:(-p[0],p[1],p[2]))
    seeds=[]
    for _,y,x in points:
        if all(np.hypot((y-yy)*dy,(x-xx)*dx)>=min_separation_mm for yy,xx in seeds): seeds.append((y,x))
    components,n=label(mask)
    distance=distance_transform_edt(mask,sampling=(dy,dx))
    for i in range(1,n+1):
        if not any(components[y,x]==i for y,x in seeds):
            # Never delete an unseeded footprint component or a missed center.
            y,x=np.unravel_index(np.argmax(np.where(components==i,distance,-1)),mask.shape)
            seeds.append((int(y),int(x)))
    if len(seeds)>max_seeds: raise ValueError("too many predicted centers/components; record this failure instead of discarding detections")
    ids=np.zeros(mask.shape,np.int32)
    costs=np.full(mask.shape,np.inf)
    queue=[]
    for i,(y,x) in enumerate(seeds,1):
        ids[y,x]=i; costs[y,x]=0; heapq.heappush(queue,(0.,i,y,x))
    while queue:
        cost,i,y,x=heapq.heappop(queue)
        if cost!=costs[y,x] or ids[y,x]!=i: continue
        for yy,xx,step in ((y-1,x,dy),(y+1,x,dy),(y,x-1,dx),(y,x+1,dx)):
            if not (0<=yy<mask.shape[0] and 0<=xx<mask.shape[1]) or not mask[yy,xx]: continue
            candidate=cost+step*(1+2*(barrier[y,x]+barrier[yy,xx]))/(.5*(distance[y,x]+distance[yy,xx])+min(dx,dy)*.1)
            if candidate<costs[yy,xx]:
                costs[yy,xx]=candidate; ids[yy,xx]=i
                heapq.heappush(queue,(candidate,i,yy,xx))
    return ids
