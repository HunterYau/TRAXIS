"""Separate, bounded Qp/consistent-mass adaptation of the exact extrusion.

This is an accuracy-qualification backend, not a production selector. Existing
Q2/GPU/time-integration files are untouched. Geometry elevation represents the
original Q2 map exactly; it does NOT silently replace polynomial circles by
exact circles. All potentials, mechanical DOFs and electrode equations remain.
"""
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .spatial_dispersion_reference import basis
from .tensor_hex import line_rule
from .defect_extruded_optimization import ExtrudedOperators, ExtrudedRegion, sparse_bytes
from .defect_complete_layout import CompleteDefectivePlate


def elevate_q2(mesh, order, *, max_nodes=40000):
    """Nested polynomial space on the SAME curved map, with shared Qp nodes."""
    if mesh.order != 2 or order not in (2, 3, 4, 5):
        raise ValueError('Q2 geometry -> Q2/Q3/Q4/Q5 component elevation only')
    cells=np.asarray(mesh.hexahedra); points=np.asarray(mesh.points_m)
    if len(cells)*(order+1)**3>2_000_000:
        raise MemoryError('Component geometry staging bound exceeded')
    N,_=basis(line_rule(2)[0],line_rule(order)[0])
    shape=np.einsum('ai,bj,ck->abcijk',N,N,N).reshape((order+1)**3,27)
    raw=np.einsum('ij,ejk->eik',shape,points[cells]).reshape(-1,3)
    scale=float(np.ptp(points,axis=0).max())
    _,first,inverse=np.unique(np.round(raw/scale,12),axis=0,return_index=True,return_inverse=True)
    if len(first)>max_nodes:raise MemoryError('Bounded high-order component node budget exceeded')
    xyz=raw[first]
    if np.max(abs(xyz[inverse]-raw))>2e-12*scale:raise ArithmeticError('Coordinate merger changed geometry')
    h=inverse.reshape(len(cells),-1)
    return SimpleNamespace(points_m=xyz,hexahedra=h,element_nodes=h,order=order,geometry_order=2,
        geometry_points_m=points,geometry_elements=cells,original_geometry=mesh,
        geometry_elevation='Exactly the original Q2 polynomial, not a new circle',
        **{k:getattr(mesh,k) for k in ('corner_points_m','corner_elements') if hasattr(mesh,k)})


def line_forms_qp(z,order,quadrature):
    q,w=np.polynomial.legendre.leggauss(quadrature); nodes=line_rule(order)[0];N,G=basis(nodes,q)
    out=[np.zeros((len(z),len(z))) for _ in range(4)]
    for start in range(0,len(z)-1,order):
        ids=np.arange(start,start+order+1); h=(z[ids[-1]]-z[start])/2
        if h<=0 or np.max(abs(z[ids]-(z[start]+h+h*nodes)))>2e-12*h:
            raise ValueError('Affine GLL thickness layers required')
        for a,b,i in ((N,N,0),(N,G/h,1),(G/h,N,2),(G/h,G/h,3)):
            out[i][np.ix_(ids,ids)]+=a.T@((w*h)[:,None]*b)
    return tuple(out)


def planar_forms_qp(xy,cells,order,quadrature):
    q,w=np.polynomial.legendre.leggauss(quadrature);N,G=basis(line_rule(order)[0],q);nl=(order+1)**2
    shape=np.einsum('ai,bj->abij',N,N).reshape(-1,nl)
    ref=np.stack([np.einsum('ai,bj->abij',G,N).reshape(-1,nl),np.einsum('ai,bj->abij',N,G).reshape(-1,nl)],axis=1)
    weights=np.outer(w,w).ravel();out=[[sparse.csr_matrix((len(xy),len(xy))) for _ in range(3)] for _ in range(3)]
    for ids in cells:
        jac=ref@xy[ids];det=np.linalg.det(jac)
        if np.any(det<=0) or np.max(np.linalg.cond(jac))>1e6:raise ValueError('Invalid curved Qp map')
        grad=np.linalg.inv(jac)@ref;terms=(grad[:,0],grad[:,1],shape)
        rows=np.repeat(ids,nl);cols=np.tile(ids,nl)
        for a in range(3):
            for b in range(a,3):
                v=terms[a].T@((weights*det)[:,None]*terms[b])
                out[a][b]+=sparse.coo_matrix((v.ravel(),(rows,cols)),shape=(len(xy),len(xy))).tocsr()
    for a in range(3):
        for b in range(a+1,3):out[b][a]=out[a][b].T.tocsr()
    return out


class HighOrderExtrudedOperators(ExtrudedOperators):
    """Generic tensor discovery; reuses existing constitutive/action/mass code."""
    def __init__(self,mesh,*,quadrature=8,host_budget_bytes=None):
        tick=time.perf_counter();p=mesh.order;n=p+1;points=np.asarray(mesh.points_m);cells=np.asarray(mesh.hexahedra)
        if p not in (2,3,4,5) or not p+1<=quadrature<=16:raise ValueError('Q2..Q5, over-integrated consistent Gauss forms required')
        if points.dtype!=np.float64 or points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():raise ValueError('Finite FP64 Qp geometry required')
        if cells.ndim!=2 or cells.shape[1]!=n**3 or cells.dtype.kind not in 'iu' or not len(cells) or cells.min()<0 or cells.max()>=len(points):raise ValueError('Valid Qp connectivity required')
        if len(points)>40000 or len(cells)>4000:raise MemoryError('Component-only high-order adapter')
        import psutil
        forecast=len(points)*(p+2)**3*3*12*4
        if forecast>min(.65*psutil.virtual_memory().available,host_budget_bytes if host_budget_bytes is not None else float('inf')):raise MemoryError('Component Qp operator forecast exceeds available host budget')
        scale=float(np.ptp(points,axis=0).max())
        if scale<=0:raise ValueError('Nonzero geometry required')
        _,ix,plane=np.unique(np.round(points[:,:2]/scale,12),axis=0,return_index=True,return_inverse=True)
        _,iz,level=np.unique(np.round(points[:,2]/scale,12),return_index=True,return_inverse=True);xy=points[ix,:2];z=points[iz,2];nz=len(z)
        keys=plane.astype(np.int64)*nz+level;ordering=np.argsort(keys);sortedkeys=keys[ordering]
        if np.any(np.diff(sortedkeys)==0):raise ValueError('Duplicate physical nodes')
        layers={}
        for ids in cells:
            cube=ids.reshape(n*n,n);pp=plane[cube];zz=level[cube]
            if not np.all(pp==pp[:,:1]) or not np.all(zz==zz[:1]):raise ValueError('Straight thickness extrusion required')
            l=zz[0]
            if not np.array_equal(l,np.arange(l[0],l[0]+n)):raise ValueError('Nonconforming thickness')
            layers.setdefault(tuple(l.tolist()),[]).append(tuple(pp[:,0].tolist()))
        groups=[]
        for key,foot in sorted(layers.items()):
            foot=tuple(sorted(foot))
            if len(set(foot))!=len(foot):raise ValueError('Duplicate overlapping elements')
            if groups and groups[-1][1][-1]==key[0] and groups[-1][0]==foot:groups[-1][1].extend(key[1:])
            else:groups.append((foot,list(key)))
        self.mesh=mesh;self.n=len(points);self.quadrature=quadrature;self.regions=[];cache={}
        for foot,zids in groups:
            original=np.asarray(foot);support=np.unique(original);lookup=np.full(len(xy),-1,int);lookup[support]=np.arange(len(support))
            query=support[:,None]*nz+np.asarray(zids)[None,:];where=np.searchsorted(sortedkeys,query)
            if np.any(where>=len(sortedkeys)) or np.any(sortedkeys[where]!=query):raise ValueError('Incomplete extrusion')
            if foot not in cache:cache[foot]=planar_forms_qp(xy[support],lookup[original],p,quadrature)
            self.regions.append(ExtrudedRegion(ordering[where],cache[foot],line_forms_qp(z[zids],p,quadrature)))
        self.volume_m3=sum(float(r.planar[2][2].sum()*r.line[0].sum()) for r in self.regions)
        self.report=dict(order=p,geometry_order=mesh.geometry_order,quadrature=quadrature,nodes=self.n,elements=len(cells),
            full_consistent_mass=True,fp64=True,preprocessing_s=time.perf_counter()-tick,component_only=True,
            tensor_factor_bytes=sum(sparse_bytes(a) for r in self.regions for row in r.planar for a in row)+sum(a.nbytes for r in self.regions for a in r.line))


def shared_contact_qp(host,body,center,surface):
    if host.order!=body.order or surface not in ('top','bottom'):raise ValueError('Matching degree and explicit surface required')
    n=host.order+1;xyz=host.points_m;nb=len(body.points_m);lower=np.flatnonzero(abs(body.points_m[:,2]-body.points_m[:,2].min())<1e-14)
    signs=np.array([1.,1.,1.]) if surface=='top' else np.array([1.,-1.,-1.]);z=xyz[:,2].max() if surface=='top' else xyz[:,2].min()
    target=body.points_m[lower,:2]*signs[:2]+center;candidates=np.flatnonzero(abs(xyz[:,2]-z)<1e-13)
    distance,nearest=cKDTree(xyz[candidates,:2]).query(target);tol=max(1e-13,2e-11*np.ptp(xyz,axis=0).max());nodes=candidates[nearest]
    if distance.max()>tol or len(np.unique(nodes))!=len(nodes):raise ValueError('Nonconforming high-order contact')
    lookup=np.full(nb,-1,int);lookup[lower]=nodes;faces=body.hexahedra.reshape(-1,n*n,n)[:,:,0];faces=faces[np.all(lookup[faces]>=0,axis=1)]
    hostfaces=host.hexahedra.reshape(-1,n*n,n)[:,:,-1 if surface=='top' else 0];hostfaces=hostfaces[np.all(abs(xyz[hostfaces,2]-z)<tol,axis=1)]
    actual={tuple(sorted(map(int,f))):f.reshape(n,n) for f in hostfaces};expected=[tuple(sorted(map(int,f))) for f in lookup[faces]]
    if not expected or len(set(expected))!=len(expected) or any(f not in actual for f in expected):raise ValueError('Incomplete shared Qp face')
    for original,key in zip(lookup[faces],expected):
        f=actual[key];allowed=[np.rot90(f,k) for k in range(4)]+[np.rot90(f[:,::-1],k) for k in range(4)]
        if not any(np.array_equal(original.reshape(n,n),a) for a in allowed):raise ValueError('Invalid face orientation')
    C=sparse.coo_matrix((np.ones(len(lower)),(np.arange(len(lower)),nodes)),shape=(len(lower),len(xyz))).tocsr()
    rng=np.random.default_rng(540);u=rng.normal(size=len(xyz));force=rng.normal(size=len(lower))
    work=abs(force@(C@u)-u@(C.T@force))/max(np.linalg.norm(force)*np.linalg.norm(u[nodes]),1e-300)
    return C,signs,dict(surface=surface,trace_nodes=len(lower),matched_faces=len(expected),maximum_coordinate_error_m=float(distance.max()),relative_work_residual=float(work),complete_shared_face=True,order=host.order)


class HighOrderComponentPlate(CompleteDefectivePlate):
    """Bounded Qp frontend to UNCHANGED coupled consistent-mass equations.

    Deliberately no high-order full-plate launcher. Generic inherited sparse
    operators are valid; Q2-specific optimized stencils are not selected here.
    """
    def __init__(self,host,body,hm,pm,ports,*,fixed=(),quadrature=8,max_dofs=12000):
        ports=list(ports)
        if not 1<=len(ports)<=4:raise ValueError('One to four explicit component ports required')
        centers=np.asarray([p['center_xy_m'] for p in ports],float)
        if centers.shape!=(len(ports),2) or not np.isfinite(centers).all():raise ValueError('Finite port centers required')
        radius=np.linalg.norm(body.points_m[:,:2],axis=1).max()
        for j,p in enumerate(ports):
            if any(p['surface']==q['surface'] and np.linalg.norm(centers[j]-centers[k])<2*radius-1e-13 for k,q in enumerate(ports[:j])):raise ValueError('Overlapping PZT bodies')
        nh=len(host.points_m);nb=len(body.points_m);lower=np.flatnonzero(abs(body.points_m[:,2]-body.points_m[:,2].min())<1e-14)
        inside=np.setdiff1d(np.arange(nb),lower);nf=len(inside);nd=3*nh+3*nf*len(ports)
        if not 1<=max_dofs<=24000 or nd>max_dofs:raise MemoryError('Component-only coupled Qp DOF bound')
        import psutil
        # Broad CSR + factor/staging allowance, distinct from a measured peak.
        forecast=nd*max(4096,32*(host.order+2)**3)
        if forecast>.65*psutil.virtual_memory().available:raise MemoryError('Component assembly forecast exceeds current available RAM budget')
        self.host_mesh=host;self.body_mesh=body;self.host_material=hm;self.pzt_material=pm;self.ports=list(ports)
        ho=HighOrderExtrudedOperators(host,quadrature=quadrature);bo=HighOrderExtrudedOperators(body,quadrature=quadrature)
        hmap=sparse.hstack([sparse.eye(3*nh),sparse.csr_matrix((3*nh,nd-3*nh))],format='csr');maps=[];checks=[]
        for j,p in enumerate(ports):
            C,sign,check=shared_contact_qp(host,body,p['center_xy_m'],p['surface']);coo=C.tocoo();rows=[];cols=[];values=[]
            for axis in range(3):
                rows.extend(lower[coo.row]+axis*nb);cols.extend(coo.col+axis*nh);values.extend(sign[axis]*coo.data)
                rows.extend(inside+axis*nb);cols.extend(3*nh+j*3*nf+axis*nf+np.arange(nf));values.extend(np.ones(nf))
            maps.append(sparse.coo_matrix((values,(rows,cols)),shape=(3*nb,nd)).tocsr());checks.append(check)
        components=np.r_[np.repeat(np.arange(3),nh),np.tile(np.repeat(np.arange(3),nf),len(ports))]
        fixed=np.asarray(fixed,int)
        if np.any(fixed<0) or np.any(fixed>=nd):raise ValueError('Invalid fixed coordinates')
        self.free=np.setdiff1d(np.arange(nd),fixed);self.physical_dofs=nd
        self._initialize(ho,bo,hmap[:,self.free],[t[:,self.free] for t in maps],components[self.free],hm,pm,tuple(j for j,p in enumerate(ports) if p.get('driven',False)))
        self.report.update(component_only=True,contact_checks=checks,order=host.order,production_defaults_changed=False,full_plate_qualified=False)
