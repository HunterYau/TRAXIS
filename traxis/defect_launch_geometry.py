"""Complete Q2 plate atlas with independently sized PZT and recess circles.

Original rectangular_atlas and all production meshes remain untouched.
Every patch meets a common square edge subdivision; no nonconforming tie.
"""
from types import SimpleNamespace
import numpy as np


def element_edge_lengths(mesh):
    """Largest of the 12 edge lengths of every 27-node Q2 hexahedron.

    Each edge is measured as the corner-midnode-corner polyline (>= the chord),
    using the lexicographic (i,j,k) node order of this atlas.
    """
    x=mesh.points_m[mesh.hexahedra];longest=np.zeros(len(x))
    for a in range(3):
        o=[d for d in range(3) if d!=a]
        for p in (0,2):
            for q in (0,2):
                ids=[]
                for step in range(3):
                    v=[0,0,0];v[a]=step;v[o[0]]=p;v[o[1]]=q;ids.append((v[0]*3+v[1])*3+v[2])
                length=np.linalg.norm(x[:,ids[1]]-x[:,ids[0]],axis=1)+np.linalg.norm(x[:,ids[2]]-x[:,ids[1]],axis=1)
                np.maximum(longest,length,out=longest)
    return longest


def requested_edge_m(config,resolution):
    """Hard maximum element edge: explicit `max_element_edge_m`, else bulk spacing/(2 n)."""
    return float(resolution.get('max_element_edge_m',config['geometry']['bulk_parent_spacing_m']/(2*resolution['subdivisions'])))


def mesh_version(resolution):
    """'v2' (default): hard maximum edge. 'v1': exact archived dd828e8 meshes (strips/patches may exceed)."""
    v=resolution.get('mesh_version','v2')
    if v not in ('v1','v2'):raise ValueError("mesh_version must be 'v1' or 'v2'")
    return v


def effective_subdivisions(config,resolution):
    """Smallest subdivision count >= the requested one for which every patch atlas
    (PZT and recess) and every patch-width strip has edges <= the requested limit.

    Patch squares must keep one parent interval (conforming atlas), so the only
    conforming way to shrink their strips and interiors is a larger common n.
    """
    from .piezoelectric import PiezoMaterial, read_profile
    from .pzt_contact_coupon_research import base_patches
    from .defect_atlas_extrusion import extrude_atlas
    from pathlib import Path
    g=config['geometry'];w=g['patch_halfwidth_m'];n=resolution['subdivisions'];limit=requested_edge_m(config,resolution)
    if type(n) is not int or not 1<=n<=12:raise ValueError('Explicit atlas subdivision 1..12')
    if mesh_version(resolution)=='v1':return n
    if np.max(np.diff(resolution['host_z_m']))>limit*(1+1e-12):raise ValueError('Host thickness layer exceeds the maximum element edge')
    pm=PiezoMaterial.from_profile(read_profile(Path(__file__).resolve().parents[1]/config['material_profile']))
    radii=sorted({g['defect_diameter_m']/2,g['pzt_radius_m']})
    for m in range(n,13):
        if 2*w/(2*m)>limit*(1+1e-12):continue
        worst=0.
        for r in radii:
            scale=r/.0008;patches,_,_=base_patches(pm,w/scale);patches=patches*scale
            worst=max(worst,element_edge_lengths(extrude_atlas(patches,m,[0.,1e-9])).max())
        if worst<=limit*(1+1e-12):return m
    raise ValueError('No subdivision <= 12 meets the maximum element edge; coarsen the request or reduce the patch size')


def topology_counts(config,resolution):
    """Euler count of this conforming quadrilateral atlas, no 3-D allocation."""
    g=config['geometry'];n=effective_subdivisions(config,resolution);w=g['patch_halfwidth_m'];parent=2*n*requested_edge_m(config,resolution) if mesh_version(resolution)=='v2' else g['bulk_parent_spacing_m']
    centers=np.unique(np.array([p['center_xy_m'] for p in config['ports']]+[g['defect_center_xy_m']]),axis=0);counts=[]
    for axis,L in enumerate(g['dimensions_m']):
        edges=np.unique(np.r_[0.,L,centers[:,axis]-w,centers[:,axis]+w]);parents=0
        for lo,hi in zip(edges[:-1],edges[1:]):
            inside=any(lo>=c-w-1e-13 and hi<=c+w+1e-13 for c in centers[:,axis])
            parents+=1 if inside else max(1,int(np.ceil((hi-lo)/parent-1e-12)))
        counts.append(2*n*parents)
    quads=counts[0]*counts[1]+16*n*n*len(centers);boundary=2*sum(counts)
    xy=4*quads+boundary+1;inside=48*n*n-8*n+1;floor=2*resolution['host_z_m'].index(g['defect_depth_m'])
    host=xy*(2*len(resolution['host_z_m'])-1)-inside*floor;pztxy=48*n*n+8*n+1
    pzt=pztxy*(2*len(resolution['pzt_z_m'])-1);free=pzt-pztxy
    return dict(host_nodes=host,pzt_nodes_each=pzt,mechanical_dofs=3*host+3*free*len(config['ports']),
        host_elements=quads*(len(resolution['host_z_m'])-1)-12*n*n*(floor//2),pzt_elements_each=12*n*n*(len(resolution['pzt_z_m'])-1),
        exterior_max_requested_edge_m=requested_edge_m(config,resolution),effective_subdivisions=n,mesh_version=mesh_version(resolution),patch_square_edge_m=2*w/(2*n),count_method='Exact Euler/topological count for this atlas; verified on actual component mesh')


def make_mesh(config, resolution):
    from .piezoelectric import PiezoMaterial, read_profile
    from .pzt_contact_coupon_research import base_patches
    from .defect_atlas_extrusion import extrude_atlas
    from .defect_component_transfer_research import recessed_host
    from pathlib import Path
    import psutil
    root=Path(__file__).resolve().parents[1]
    pm=PiezoMaterial.from_profile(read_profile(root/config['material_profile']))
    g=config['geometry'];L=np.asarray(g['dimensions_m']);w=g['patch_halfwidth_m']
    limit=requested_edge_m(config,resolution);n=effective_subdivisions(config,resolution);version=mesh_version(resolution)
    parent=2*n*limit if version=='v2' else g['bulk_parent_spacing_m']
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
            count=1 if inside else max(1,int(np.ceil((hi-lo)/parent-1e-12)))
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
    host=SimpleNamespace(points_m=xyz,hexahedra=cells,element_nodes=cells,geometry_points_m=xyz,geometry_elements=cells,order=2,geometry_order=2,
        requested_max_edge_m=limit,effective_subdivisions=n,mesh_version=version)
    if body is None:raise ValueError('A PZT patch separate from the defect is required')
    host.max_edge_m=float(element_edge_lengths(host).max())
    if version=='v2' and host.max_edge_m>limit*(1+1e-9):raise ValueError(f'Element edge {host.max_edge_m} m exceeds the hard limit {limit} m')
    return host,body


def build(config,resolution):
    from .defect_complete_layout import CompleteDefectivePlate
    from .piezoelectric import PiezoMaterial,read_profile
    from .config import Material
    from pathlib import Path
    root=Path(__file__).resolve().parents[1];h,b=make_mesh(config,resolution)
    return CompleteDefectivePlate(h,b,Material(**config['host_material']),PiezoMaterial.from_profile(read_profile(root/config['material_profile'])),config['ports'],host_budget_bytes=config['host_budget_bytes'])
