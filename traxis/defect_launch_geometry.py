"""Complete Q2 plate atlas with independently sized PZT and recess circles.

Original rectangular_atlas and all production meshes remain untouched.
Every patch meets a common square edge subdivision; no nonconforming tie.
"""
from types import SimpleNamespace
import numpy as np


def topology_counts(config,resolution):
    """Euler count of this conforming quadrilateral atlas, no 3-D allocation."""
    g=config['geometry'];n=resolution['subdivisions'];w=g['patch_halfwidth_m']
    centers=np.unique(np.array([p['center_xy_m'] for p in config['ports']]+[g['defect_center_xy_m']]),axis=0);counts=[]
    for axis,L in enumerate(g['dimensions_m']):
        edges=np.unique(np.r_[0.,L,centers[:,axis]-w,centers[:,axis]+w]);parents=0
        for lo,hi in zip(edges[:-1],edges[1:]):
            inside=any(lo>=c-w-1e-13 and hi<=c+w+1e-13 for c in centers[:,axis])
            parents+=1 if inside else max(1,int(np.ceil((hi-lo)/g['bulk_parent_spacing_m'])))
        counts.append(2*n*parents)
    quads=counts[0]*counts[1]+16*n*n*len(centers);boundary=2*sum(counts)
    xy=4*quads+boundary+1;inside=48*n*n-8*n+1;floor=2*resolution['host_z_m'].index(g['defect_depth_m'])
    host=xy*(2*len(resolution['host_z_m'])-1)-inside*floor;pztxy=48*n*n+8*n+1
    pzt=pztxy*(2*len(resolution['pzt_z_m'])-1);free=pzt-pztxy
    return dict(host_nodes=host,pzt_nodes_each=pzt,mechanical_dofs=3*host+3*free*len(config['ports']),
        host_elements=quads*(len(resolution['host_z_m'])-1)-12*n*n*(floor//2),pzt_elements_each=12*n*n*(len(resolution['pzt_z_m'])-1),
        exterior_max_requested_edge_m=g['bulk_parent_spacing_m']/(2*n),patch_square_edge_m=2*w/(2*n),count_method='Exact Euler/topological count for this atlas; verified on actual component mesh')


def make_mesh(config, resolution):
    from .piezoelectric import PiezoMaterial, read_profile
    from .pzt_contact_coupon_research import base_patches
    from .defect_atlas_extrusion import extrude_atlas
    from .defect_component_transfer_research import recessed_host
    from pathlib import Path
    import psutil
    root=Path(__file__).resolve().parents[1]
    pm=PiezoMaterial.from_profile(read_profile(root/config['material_profile']))
    g=config['geometry'];L=np.asarray(g['dimensions_m']);w=g['patch_halfwidth_m'];n=resolution['subdivisions']
    if type(n) is not int or not 1<=n<=12:raise ValueError('Explicit atlas subdivision 1..12')
    centers=[np.asarray(p['center_xy_m']) for p in config['ports']]
    center=np.asarray(g['defect_center_xy_m']);unique=[]
    for c in centers+[center]:
        if not any(np.linalg.norm(c-a)<1e-13 for a in unique):unique.append(c)
    if any(np.any(c-w<=0) or np.any(c+w>=L) for c in unique):raise ValueError('Patch outside plate')
    if any(np.all(abs(a-b)<2*w-1e-13) for i,a in enumerate(unique) for b in unique[:i]):raise ValueError('Overlapping contact squares')
    axes=[]
    for a,length in enumerate(L):
        bounds=np.unique(np.r_[0.,length,[c[a]-w for c in unique],[c[a]+w for c in unique]])
        edges=[]
        for lo,hi in zip(bounds[:-1],bounds[1:]):
            inside=any(lo>=c[a]-w-1e-13 and hi<=c[a]+w+1e-13 for c in unique)
            count=1 if inside else max(1,int(np.ceil((hi-lo)/g['bulk_parent_spacing_m'])))
            edges.extend(np.linspace(lo,hi,count+1)[:-1])
        edges=np.r_[edges,length]
        for c in unique:
            if np.any((edges>c[a]-w+1e-13)&(edges<c[a]+w-1e-13)):raise ValueError('Crossed patch grid')
        axes.append(np.r_[np.concatenate([lo+(hi-lo)*np.arange(4*n)/(4*n) for lo,hi in zip(edges[:-1],edges[1:])]),edges[-1]])
    zknots=np.asarray(resolution['host_z_m']);depth=g['defect_depth_m']
    if min(abs(zknots-depth))>1e-13:raise ValueError('Recess floor must be an existing plane')
    z=np.r_[np.concatenate([[lo,(lo+hi)/2] for lo,hi in zip(zknots[:-1],zknots[1:])]),zknots[-1]]
    shape=tuple(len(a) for a in axes)+(len(z),);forecast=int(np.prod(shape))*600
    if forecast>min(.55*psutil.virtual_memory().available,config['host_budget_bytes']):raise MemoryError('Mesh construction exceeds available RAM')
    points=np.stack(np.meshgrid(*axes,z,indexing='ij'),axis=-1).reshape(-1,3)
    ijk=np.indices(tuple((s-1)//2 for s in shape)).reshape(3,-1).T;local=np.indices((3,3,3)).reshape(3,-1).T
    cells=((2*ijk[:,0,None]+local[None,:,0])*shape[1]+2*ijk[:,1,None]+local[None,:,1])*shape[2]+2*ijk[:,2,None]+local[None,:,2]
    mid=(points[cells[:,0],:2]+points[cells[:,-1],:2])/2;remove=np.zeros(len(cells),bool)
    for c in unique:remove|=np.all(abs(mid-c)<w-1e-13,axis=1)
    sets=[points];conn=[cells[~remove]];offset=len(points);body=None
    for c in unique:
        defect=np.linalg.norm(c-center)<1e-13;r=g['defect_diameter_m']/2 if defect else g['pzt_radius_m']
        scale=r/.0008;patches,count,_=base_patches(pm,w/scale);patches*=scale
        mesh=extrude_atlas(patches,n,zknots,budget_bytes=config['host_budget_bytes'])
        if defect:
            mesh=recessed_host(mesh,depth);mesh.defect_radius_m=r
        else:
            candidate=extrude_atlas(patches[:count],n,resolution['pzt_z_m'],budget_bytes=config['host_budget_bytes'])
            if body is None:body=candidate
            elif not np.array_equal(body.points_m,candidate.points_m):raise ValueError('PZT bodies differ')
        xyz=mesh.points_m.copy();xyz[:,:2]+=c;sets.append(xyz);conn.append(mesh.hexahedra+offset);offset+=len(xyz)
    xyz=np.concatenate(sets);cells=np.concatenate(conn);used=np.unique(cells);lookup=np.full(len(xyz),-1,int);lookup[used]=np.arange(len(used))
    xyz=xyz[used];cells=lookup[cells];_,first,inverse=np.unique(np.round(xyz,13),axis=0,return_index=True,return_inverse=True)
    xyz=xyz[first];cells=inverse[cells]
    host=SimpleNamespace(points_m=xyz,hexahedra=cells,element_nodes=cells,geometry_points_m=xyz,geometry_elements=cells,order=2,geometry_order=2)
    if body is None:raise ValueError('A PZT patch separate from the defect is required')
    return host,body


def build(config,resolution):
    from .defect_complete_layout import CompleteDefectivePlate
    from .piezoelectric import PiezoMaterial,read_profile
    from .config import Material
    from pathlib import Path
    root=Path(__file__).resolve().parents[1];h,b=make_mesh(config,resolution)
    return CompleteDefectivePlate(h,b,Material(**config['host_material']),PiezoMaterial.from_profile(read_profile(root/config['material_profile'])),config['ports'],host_budget_bytes=config['host_budget_bytes'])
