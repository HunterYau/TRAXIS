"""Conforming rectangular plate with explicit circular contact/recess patches.

Global structured exterior plus exact existing curved Q2 disk/square atlas.
Patch squares replace whole exterior cells; no overlap, hanging-node tie or
changed exterior polynomial rule. Refinement is an explicit convergence input.
"""
import numpy as np
from types import SimpleNamespace


def rectangular_atlas(material,dimensions,centers,*,radius=.0008,patch_halfwidth=.003,
                      bulk_spacing=.006,subdivisions=1,zknots=(0.,.00049375,.003175),body_z=(0.,.0002),defect_centers=(),depth=.00049375,host_budget_bytes=None):
    import psutil
    from .pzt_contact_coupon_research import base_patches
    from .defect_atlas_extrusion import extrude_atlas
    from .defect_component_transfer_research import recessed_host
    dimensions=np.asarray(dimensions,float);centers=np.asarray(centers,float).reshape(-1,2)
    defects=np.asarray(defect_centers,float).reshape(-1,2)
    if dimensions.shape!=(2,) or np.any(dimensions<=0) or not np.isfinite(dimensions).all() or min(radius,patch_halfwidth,bulk_spacing)<=0:raise ValueError('Finite positive geometry required')
    if radius>=patch_halfwidth:raise ValueError('Disk must fit in the square contact patch')
    allcenters=np.unique(np.concatenate([centers,defects]),axis=0)
    if not len(allcenters):raise ValueError('Explicit contact/defect centers required')
    for j,c in enumerate(allcenters):
        if np.any(c-patch_halfwidth<=0) or np.any(c+patch_halfwidth>=dimensions):raise ValueError('Interior contact patches required')
        if j and np.any(np.all(abs(allcenters[:j]-c)<2*patch_halfwidth-1e-13,axis=1)):raise ValueError('Overlapping square atlases need a conforming combined mesh input')
    knots=[]
    for axis,L in enumerate(dimensions):
        bounds=np.unique(np.r_[0.,L,allcenters[:,axis]-patch_halfwidth,allcenters[:,axis]+patch_halfwidth]);pieces=[]
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            inpatch=np.any((lo>=allcenters[:,axis]-patch_halfwidth-1e-13)&(hi<=allcenters[:,axis]+patch_halfwidth+1e-13))
            count=1 if inpatch else max(1,int(np.ceil((hi-lo)/bulk_spacing)))
            pieces.extend(np.linspace(lo,hi,count+1)[:-1])
        edges=np.r_[pieces,L];knots.append(edges)
        for c in allcenters[:,axis]:
            if np.any((edges>c-patch_halfwidth+1e-13)&(edges<c+patch_halfwidth-1e-13)):raise ValueError('Another atlas cuts a contact square; provide a conforming mesh instead')
    n=subdivisions
    if n not in (1,2,3,4):raise ValueError('Explicit atlas subdivisions 1..4')
    axes=[np.r_[np.concatenate([lo+(hi-lo)*np.arange(4*n)/(4*n) for lo,hi in zip(e[:-1],e[1:])]),e[-1]] for e in knots]
    z=np.r_[np.concatenate([np.array([lo,(lo+hi)/2]) for lo,hi in zip(zknots[:-1],zknots[1:])]),zknots[-1]]
    shape=(len(axes[0]),len(axes[1]),len(z));forecast=int(np.prod(shape))*400+int((shape[0]-1)*(shape[1]-1)*(len(z)-1)/8)*27*32
    budget=min(.5*psutil.virtual_memory().available,host_budget_bytes or .5*psutil.virtual_memory().available)
    if forecast>budget:raise MemoryError(f'Atlas construction forecast {forecast} exceeds current {int(budget)} bytes')
    points=np.stack(np.meshgrid(*axes,z,indexing='ij'),axis=-1).reshape(-1,3)
    ijk=np.indices(tuple((s-1)//2 for s in shape)).reshape(3,-1).T
    local=np.indices((3,3,3)).reshape(3,-1).T
    elements=((2*ijk[:,0,None]+local[None,:,0])*shape[1]+2*ijk[:,1,None]+local[None,:,1])*shape[2]+2*ijk[:,2,None]+local[None,:,2]
    xycenter=(points[elements[:,0],:2]+points[elements[:,-1],:2])/2;remove=np.zeros(len(elements),bool)
    for c in allcenters:remove|=np.all(abs(xycenter-c)<patch_halfwidth-1e-13,axis=1)
    elements=elements[~remove];pointsets=[points];cellsets=[elements];offset=len(points)
    scale=radius/.0008;patches,count,_=base_patches(material,patch_halfwidth/scale);patches=patches*scale
    template=extrude_atlas(patches,n,zknots,budget_bytes=host_budget_bytes);body=extrude_atlas(patches[:count],n,body_z,budget_bytes=host_budget_bytes)
    cut=recessed_host(template,depth) if len(defects) else template
    for c in allcenters:
        mesh=cut if np.any(np.linalg.norm(defects-c,axis=1)<1e-13) else template
        xyz=mesh.points_m.copy();xyz[:,:2]+=c;pointsets.append(xyz);cellsets.append(mesh.hexahedra+offset);offset+=len(xyz)
    allpoints=np.concatenate(pointsets);allcells=np.concatenate(cellsets);used=np.unique(allcells);mapused=np.full(len(allpoints),-1,int);mapused[used]=np.arange(len(used))
    allpoints=allpoints[used];allcells=mapused[allcells]
    _,first,inverse=np.unique(np.round(allpoints,13),axis=0,return_index=True,return_inverse=True)
    xyz=allpoints[first];cells=inverse[allcells]
    result=SimpleNamespace(points_m=xyz,hexahedra=cells,geometry_points_m=xyz,geometry_elements=cells,element_nodes=cells,
        order=2,geometry_order=2,plate=SimpleNamespace(thickness_m=float(zknots[-1]-zknots[0])),
        atlas_report=dict(dimensions_m=dimensions.tolist(),radius_m=radius,subdivisions=n,bulk_spacing_request_m=bulk_spacing,
            actual_exterior_max_edge_m=float(max(np.diff(e).max() for e in knots)/(2*n)),construction_forecast_bytes=forecast))
    result.boundary_faces=[]
    for side,name,zvalue in ((0,'bottom',z[0]),(1,'top',z[-1])):
        face=cells.reshape(-1,9,3)[:,:,-1 if side else 0]
        for e in np.flatnonzero(np.all(abs(xyz[face,2]-zvalue)<1e-13,axis=1)):result.boundary_faces.append((name,int(e),2,side))
    return result,body
