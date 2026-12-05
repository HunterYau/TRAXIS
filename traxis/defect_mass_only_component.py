"""Memory-bounded independent mass-only components, original Q2/Gauss forms.

No propagation, stiffness approximation or production builder modification.
Allows mass scalability tests without allocating unused elastic/electric
operators on a local 16-GB machine. Full-plate dimensions are rejected.
"""
import json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from .defect_extruded_optimization import ExtrudedRegion,_line_forms,ConsistentRegionMass
from .defect_mass_leaf_research import LeafCondensedMass
from .defect_launch_geometry import make_mesh
from .defect_complete_layout import shared_contact
from .recess_hex import lagrange_values

def planar_mass(xy,cells,q=6):
    x,w=np.polynomial.legendre.leggauss(q);n,d=lagrange_values(2,x);shape=np.einsum('ai,bj->abij',n,n).reshape(-1,9);ref=np.stack([np.einsum('ai,bj->abij',d,n).reshape(-1,9),np.einsum('ai,bj->abij',n,d).reshape(-1,9)],axis=1);weights=np.outer(w,w).ravel();A=sparse.csr_matrix((len(xy),len(xy)))
    for first in range(0,len(cells),128):
        c=cells[first:first+128];J=np.einsum('qai,eij->eqaj',ref,xy[c]);det=np.linalg.det(J)
        if np.any(det<=0):raise ArithmeticError('Invalid mass-only component geometry')
        values=np.einsum('qi,eq,qj->eij',shape,det*weights,shape);rr=np.repeat(c,9,axis=1).ravel();cc=np.tile(c,(1,9)).ravel();A+=sparse.coo_matrix((values.ravel(),(rr,cc)),shape=A.shape).tocsr()
    return A

class MassOperators:
    def __init__(self,mesh,q=6):
        xyz=mesh.points_m;cells=mesh.hexahedra;self.n=len(xyz);self.mesh=mesh;self.quadrature=q;scale=np.ptp(xyz,axis=0).max();_,first,plane=np.unique(np.round(xyz[:,:2]/scale,12),axis=0,return_index=True,return_inverse=True);_,fz,level=np.unique(np.round(xyz[:,2]/scale,12),return_index=True,return_inverse=True);xy=xyz[first,:2];z=xyz[fz,2];nz=len(z);keys=plane.astype(np.int64)*nz+level;order=np.argsort(keys);ordered=keys[order];cube=cells.reshape(-1,9,3);pp=plane[cube];zz=level[cube]
        if not np.all(pp==pp[:,:,:1]) or not np.all(zz==zz[:,:1,:]):raise ValueError('Exact straight extrusion required')
        layers={}
        for ids,l in zip(pp[:,:,0],zz[:,0,:]):layers.setdefault(tuple(map(int,l)),[]).append(tuple(map(int,ids)))
        groups=[]
        for key,foot in sorted(layers.items()):
            foot=tuple(sorted(foot))
            if groups and groups[-1][1][-1]==key[0] and groups[-1][0]==foot:groups[-1][1].extend(key[1:])
            else:groups.append((foot,list(key)))
        self.regions=[];self.matrix=sparse.csr_matrix((self.n,self.n));cache={}
        for footprint,zids in groups:
            original=np.asarray(footprint);support=np.unique(original);lookup=np.full(len(xy),-1,int);lookup[support]=np.arange(len(support));query=support[:,None]*nz+np.array(zids)[None,:];where=np.searchsorted(ordered,query)
            if np.any(where==len(ordered)) or np.any(ordered[where]!=query):raise ValueError('Missing extrusion node')
            grid=order[where]
            if footprint not in cache:cache[footprint]=planar_mass(xy[support],lookup[original],q)
            mass=cache[footprint];line=_line_forms(z[zids],q);r=ExtrudedRegion(grid,(None,None,(None,None,mass)),line);self.regions.append(r);local=sparse.kron(mass,line[0]).tocoo();g=grid.ravel();self.matrix+=sparse.coo_matrix((local.data,(g[local.row],g[local.col])),shape=(self.n,self.n)).tocsr()

def component(size=2,defective=True):
    import psutil
    from .config import Material
    from .piezoelectric import PiezoMaterial,read_profile
    root=Path(__file__).resolve().parents[1];cfg=json.loads((root/'configs/research/defect-h100-targeted-two-mesh.json').read_bytes());cfg['geometry'].update(dimensions_m=[.15,.05],defect_center_xy_m=[.075,.025]);cfg['ports'][0]['center_xy_m']=[.025,.025];cfg['ports'][1]['center_xy_m']=[.125,.025]
    if size not in (1,2,4,6):raise ValueError('Only bounded independent component sizes')
    resolution=dict(cfg['meshes'][1 if size==6 else 0],subdivisions=size);cfg['meshes']=[resolution]
    if not defective:cfg['geometry']['defect_depth_m']=0.
    h,b=make_mesh(cfg,resolution);return assemble(h,b,cfg)

def assemble(h,b,cfg):
    from .config import Material
    from .piezoelectric import PiezoMaterial,read_profile
    root=Path(__file__).resolve().parents[1];tick=time.perf_counter();host=MassOperators(h);body=MassOperators(b);hm=Material(**cfg['host_material']);pm=PiezoMaterial.from_profile(read_profile(root/cfg['material_profile']));nh,nb=host.n,body.n;lower=np.flatnonzero(abs(b.points_m[:,2])<1e-14);inside=np.setdiff1d(np.arange(nb),lower);nf=len(inside);n=3*nh+len(cfg['ports'])*3*nf;hmap=sparse.hstack([sparse.eye(3*nh),sparse.csr_matrix((3*nh,n-3*nh))],format='csr');maps=[]
    for j,port in enumerate(cfg['ports']):
        contact,sign,check=shared_contact(h,b,np.asarray(port['center_xy_m']),port['surface']);coo=contact.tocoo();rr=[];cc=[];vv=[]
        for axis in range(3):rr.extend(lower[coo.row]+axis*nb);cc.extend(coo.col+axis*nh);vv.extend(sign[axis]*coo.data);rr.extend(inside+axis*nb);cc.extend(3*nh+j*3*nf+axis*nf+np.arange(nf));vv.extend(np.ones(nf))
        maps.append(sparse.coo_matrix((vv,(rr,cc)),shape=(3*nb,n)).tocsr())
    labels=np.r_[np.repeat(np.arange(3),nh),np.tile(np.repeat(np.arange(3),nf),len(maps))];columns=[np.flatnonzero(labels==axis) for axis in range(3)];cols=columns[0];hmapping=hmap[:nh][:,cols];M=hmapping.T@(host.matrix*hm.density_kg_m3)@hmapping;inputs=[(host,hm.density_kg_m3,hmapping)]
    for t in maps:
        mapping=t[:nb][:,cols];M+=mapping.T@(body.matrix*pm.density_kg_m3)@mapping;inputs.append((body,pm.density_kg_m3,mapping))
    leaf=LeafCondensedMass(ConsistentRegionMass(inputs,len(cols)))
    p=SimpleNamespace(n=n,physical_dofs=n,free=np.arange(n),columns=columns,mass=[leaf]*3,host_mesh=h,body_mesh=b,host_tensor=host,body_tensor=body,host_material=hm,pzt_material=pm,ports=cfg['ports'],hmap=hmap,maps=maps,scalar_mass=M.tocsr(),close=lambda:None)
    return p,cfg,time.perf_counter()-tick

def fine_contact():
    from .piezoelectric import PiezoMaterial,read_profile
    from .pzt_contact_coupon_research import base_patches
    from .defect_atlas_extrusion import extrude_atlas
    root=Path(__file__).resolve().parents[1];cfg=json.loads((root/'configs/research/defect-h100-targeted-two-mesh.json').read_bytes());mesh=cfg['meshes'][1];cfg['meshes']=[mesh];cfg['geometry'].update(dimensions_m=[.035,.035],defect_center_xy_m=[.0175,.0175],defect_depth_m=0.);cfg['ports']=[dict(id='open',center_xy_m=[.0175,.0175],surface='top',driven=False)];pm=PiezoMaterial.from_profile(read_profile(root/cfg['material_profile']));scale=.0035/.0008;patches,count,_=base_patches(pm,.0175/scale);patches*=scale;h=extrude_atlas(patches,6,mesh['host_z_m'],budget_bytes=3_000_000_000);b=extrude_atlas(patches[:count],6,mesh['pzt_z_m'],budget_bytes=3_000_000_000);xyz=h.points_m.copy();xyz[:,:2]+=.0175;h=SimpleNamespace(points_m=xyz,hexahedra=h.hexahedra,element_nodes=h.hexahedra,geometry_points_m=xyz,geometry_elements=h.hexahedra,order=2,geometry_order=2);return assemble(h,b,cfg)
