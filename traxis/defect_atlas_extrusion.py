"""Budgeted Q2 atlas extrusion with sparse coordinate deduplication."""
from types import SimpleNamespace
import numpy as np
from .recess_hex import lagrange_values


def extrude_atlas(patches,subdivisions,zknots,*,grading=None,budget_bytes=None):
    import psutil
    zknots=np.asarray(zknots,dtype=float);n=subdivisions
    if type(n) is not int or n<1 or np.any(np.diff(zknots)<=0) or not np.isfinite(zknots).all():raise ValueError('Positive subdivision count and finite increasing layers required')
    planar_points=[];quads=[];labels=[];cuts={};offset=0
    for patch,controls in enumerate(patches):
        uc=np.linspace(-1,1,n+1) if grading is None or patch<4 else np.asarray(grading['disk' if patch<12 else 'outside'],float)
        vc=np.linspace(-1,1,n+1);cuts[patch]=(uc,vc)
        if min(uc[0],vc[0])!=-1 or max(uc[-1],vc[-1])!=1 or np.any(np.diff(uc)<=0):raise ValueError('Complete increasing patch cuts required')
        for i in range(len(uc)-1):
            for j in range(len(vc)-1):
                u=(uc[i]+uc[i+1])/2+np.array([-1.,0.,1.])*(uc[i+1]-uc[i])/2
                v=(vc[j]+vc[j+1])/2+np.array([-1.,0.,1.])*(vc[j+1]-vc[j])/2
                a=lagrange_values(2,u)[0];b=lagrange_values(2,v)[0]
                xy=np.einsum('ai,bj,ijc->abc',a,b,controls).reshape(9,2)
                planar_points.append(xy);quads.append(np.arange(offset,offset+9));labels.append((patch,i,j));offset+=9
    raw=np.concatenate(planar_points);_,first,inverse=np.unique(np.round(raw,14),axis=0,return_index=True,return_inverse=True)
    xy=raw[first];quads=inverse[np.asarray(quads)];z=np.r_[np.concatenate([[lo,(lo+hi)/2] for lo,hi in zip(zknots[:-1],zknots[1:])]),zknots[-1]]
    forecast=int(len(xy)*len(z))*200+len(quads)*(len(zknots)-1)*27*32
    if forecast>min(.5*psutil.virtual_memory().available,budget_bytes or .5*psutil.virtual_memory().available):raise MemoryError('Atlas extrusion exceeds available construction budget')
    xyz=np.empty((len(xy),len(z),3));xyz[:,:,:2]=xy[:,None,:];xyz[:,:,2]=z[None,:];xyz=xyz.reshape(-1,3)
    zcell=2*np.arange(len(zknots)-1)[:,None]+np.arange(3)[None,:]
    cells=(quads[:,None,:,None]*len(z)+zcell[None,:,None,:]).reshape(-1,27)
    planar={label:j*(len(zknots)-1)+len(zknots)-2 for j,label in enumerate(labels)}
    return SimpleNamespace(points_m=xyz,hexahedra=cells,element_nodes=cells,geometry_points_m=xyz,geometry_elements=cells,
        order=2,geometry_order=2,zknots=zknots,planar=planar,patch_cuts=cuts,subdivisions=n,
        atlas=np.zeros((len(xyz),3)),grading=grading,half_y=False,quarter_voltage=False)
