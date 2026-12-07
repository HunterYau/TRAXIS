"""Checked geometric permutation groups, without rounding-bin boundaries.

Coordinates are never changed. Candidate matches must be unambiguous, complete
commuting involutions. Matrix invariance is still independently checked by the
original mass-factor energy enclosure after constructing the four sectors.
"""
import numpy as np
from scipy.spatial import cKDTree


def orbit_labels(xyz,center):
    xyz=np.asarray(xyz,dtype=float);center=np.asarray(center,dtype=float)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or center.shape!=(2,) or not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(center).all():
        raise ValueError('Finite nonempty XYZ coordinates and XY center required')
    delta=xyz.copy();delta[:,:2]-=center;n=len(xyz);identity=np.arange(n)
    tolerance=64*np.finfo(float).eps*max(1.,float(abs(xyz).max()),float(abs(center).max()))
    tree=cKDTree(delta);maps=[];worst=0.
    for axis in (0,1):
        target=delta.copy();target[:,axis]*=-1.
        distance,indices=tree.query(target,k=2)
        if np.any(distance[:,0]>tolerance):
            raise ValueError('Local mass domain is not a complete reflection orbit: missing reflected node')
        if np.any(distance[:,1]<=2*tolerance):
            raise ValueError('Local mass reflection matching is ambiguous')
        permutation=indices[:,0]
        if not np.array_equal(permutation[permutation],identity):
            raise ValueError('Local reflection is not an involutive permutation')
        maps.append(permutation);worst=max(worst,float(distance[:,0].max()))
    x,y=maps
    if not np.array_equal(x[y],y[x]):raise ValueError('Local XY reflections do not commute')
    labels=np.full(n,-1,dtype=int);groups=[]
    for row in range(n):
        if labels[row]>=0:continue
        ids=np.unique([row,x[row],y[row],x[y[row]]])
        expected=(1 if abs(delta[row,0])<1e-12 else 2)*(1 if abs(delta[row,1])<1e-12 else 2)
        if len(ids)!=expected or np.any(labels[ids]>=0):raise ValueError('Incomplete or overlapping reflection orbit')
        labels[ids]=len(groups);groups.append(ids)
    # Preserve stable geometrical ordering independently of input node order.
    keys=np.array([np.mean(np.c_[abs(delta[g,:2]),delta[g,2]],axis=0) for g in groups])
    order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]));rank=np.empty(len(order),int);rank[order]=np.arange(len(order))
    return delta,rank[labels],dict(method='checked nearest-node reflection permutations',
        coordinate_tolerance_m=tolerance,maximum_matching_distance_m=worst,
        orbits=len(groups),involutions_verified=True,commutation_verified=True,
        coordinates_modified=False)
