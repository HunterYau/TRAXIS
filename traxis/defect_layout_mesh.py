"""Conforming Q2 layout atlas for convergence experiments, no automatic run.

Copies of a common disk/square atlas share complete exterior faces. Local
grading and layer knots are explicit; no approximation is silently enabled.
This is an opt-in mesh family, not a replacement of existing plate settings.
"""
from types import SimpleNamespace
import numpy as np


def tiled_layout(material,*,tiles=(2,2),subdivisions=1,zknots=(0.,.00049375,.003175),
                 body_z=(0.,.0002),halfwidth=.003,defect_tiles=(),depth=.00049375,grading=None):
    from .pzt_contact_coupon_research import base_patches,mesh_from_patches
    from .defect_component_transfer_research import recessed_host
    if len(tiles)!=2 or any(type(n) is not int or n<1 for n in tiles):raise ValueError('Positive integer tile counts')
    patches,count,_=base_patches(material,halfwidth)
    host=mesh_from_patches(patches,subdivisions,zknots,grading=grading)
    body=mesh_from_patches(patches[:count],subdivisions,body_z,grading=grading)
    if defect_tiles and min(abs(np.asarray(zknots)-depth))>1e-13:raise ValueError('Explicit defect-floor layer required')
    cut=recessed_host(host,depth) if defect_tiles else host
    points=[];cells=[];centers=[];offset=0
    for i in range(tiles[0]):
        for j in range(tiles[1]):
            center=(np.array([i,j])+.5)*2*halfwidth;template=cut if (i,j) in defect_tiles else host
            xyz=template.points_m.copy();xyz[:,:2]+=center
            points.append(xyz);cells.append(template.hexahedra+offset);offset+=len(xyz);centers.append(center)
    points=np.concatenate(points);_,first,inverse=np.unique(np.round(points,13),axis=0,return_index=True,return_inverse=True)
    points=points[first];cells=inverse[np.concatenate(cells)]
    mesh=SimpleNamespace(points_m=points,hexahedra=cells,element_nodes=cells,geometry_points_m=points,
        geometry_elements=cells,order=2,geometry_order=2,plate=SimpleNamespace(thickness_m=float(zknots[-1]-zknots[0])))
    faces=[]
    for e,ids in enumerate(cells):
        for name,side,z in (('top',1,zknots[-1]),('bottom',0,zknots[0])):
            face=ids.reshape(9,3)[:,-1 if side else 0]
            if np.max(abs(points[face,2]-z))<1e-13:faces.append((name,e,2,side))
    mesh.boundary_faces=faces
    return mesh,body,np.asarray(centers)
