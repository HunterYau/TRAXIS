"""Exact conforming complete-layout assembly, independent of production defaults.

Every physical transducer is a resolved body. Top/bottom poses use proper
rotations, not material/poling sign guesses. Compatible host/body faces share
all nine Q2 trace nodes and their geometry; a coincident subset is insufficient.
"""
import time
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .defect_plate_unified import UnifiedDefectivePlate
from .defect_scalable_assembly import ScalableExtrudedOperators


def shared_contact(host,body,center,surface):
    if surface not in ('top','bottom'):raise ValueError('Explicit top/bottom surface required')
    xyz=host.points_m;nb=len(body.points_m);lower=np.flatnonzero(abs(body.points_m[:,2]-body.points_m[:,2].min())<1e-14)
    signs=np.array([1.,1.,1.]) if surface=='top' else np.array([1.,-1.,-1.])
    z=xyz[:,2].max() if surface=='top' else xyz[:,2].min()
    target=body.points_m[lower,:2]*signs[:2]+center
    candidates=np.flatnonzero(abs(xyz[:,2]-z)<1e-13);distance,nearest=cKDTree(xyz[candidates,:2]).query(target)
    tolerance=max(1e-13,2e-11*np.ptp(xyz,axis=0).max())
    if distance.max()>tolerance:raise ValueError('Complete layout needs a matching conforming trace; no automatic non-nested tie')
    nodes=candidates[nearest]
    if len(np.unique(nodes))!=len(nodes):raise ValueError('Collapsed contact')
    lower_lookup=np.full(nb,-1,int);lower_lookup[lower]=nodes
    faces=body.hexahedra.reshape(-1,9,3)[:,:,0]
    faces=faces[np.all(lower_lookup[faces]>=0,axis=1)]
    host_face=host.hexahedra.reshape(-1,9,3)[:,:,-1 if surface=='top' else 0]
    host_face=host_face[np.all(abs(xyz[host_face,2]-z)<tolerance,axis=1)]
    actual={tuple(sorted(map(int,f))):f.reshape(3,3) for f in host_face}
    expected=[tuple(sorted(map(int,f))) for f in lower_lookup[faces]]
    if not len(expected) or len(set(expected))!=len(expected) or any(f not in actual for f in expected):
        raise ValueError('Contact nodes coincide but Q2 surface faces are incompatible')
    for original,key in zip(lower_lookup[faces],expected):
        host_nodes=actual[key]
        orientations=[np.rot90(host_nodes,k) for k in range(4)]+[np.rot90(host_nodes[:,::-1],k) for k in range(4)]
        if not any(np.array_equal(original.reshape(3,3),allowed) for allowed in orientations):
            raise ValueError('Q2 face connectivity is not an affine reference-square orientation')
    contact=sparse.coo_matrix((np.ones(len(lower)),(np.arange(len(lower)),nodes)),shape=(len(lower),len(xyz))).tocsr()
    rng=np.random.default_rng(540);u=rng.normal(size=len(xyz));force=rng.normal(size=len(lower))
    work=abs(force@(contact@u)-u@(contact.T@force))/max(np.linalg.norm(force)*np.linalg.norm(u[nodes]),1e-300)
    return contact,signs,dict(surface=surface,center_xy_m=list(map(float,center)),trace_nodes=len(lower),matched_faces=len(expected),
        maximum_coordinate_error_m=float(distance.max()),relative_work_residual=float(work),
        contact='Complete shared Q2 faces; identical displacement map and force transpose',parametric_face_orientation_verified=True,accuracy_reference='Conforming shared-node formulation')


class CompleteDefectivePlate(UnifiedDefectivePlate):
    """Scalable sparse/extruded assembly; reference equations inherited verbatim."""
    def __init__(self,host_mesh,body_mesh,host_material,pzt_material,ports,*,fixed=(),quadrature=6,host_budget_bytes=None,operator_factory=None):
        tick=time.perf_counter();ports=list(ports)
        if not 1<=len(ports)<=16:raise ValueError('One to sixteen explicit physical ports required')
        centers=np.array([p['center_xy_m'] for p in ports],dtype=float)
        if centers.shape!=(len(ports),2) or not np.isfinite(centers).all():raise ValueError('Finite centers required')
        radius=np.linalg.norm(body_mesh.points_m[:,:2],axis=1).max()
        for j,p in enumerate(ports):
            for k,q in enumerate(ports[:j]):
                if p['surface']==q['surface'] and np.linalg.norm(centers[j]-centers[k])<2*radius-1e-13:raise ValueError('Overlapping same-surface PZTs')
        self.host_mesh=host_mesh;self.body_mesh=body_mesh;self.host_material=host_material;self.pzt_material=pzt_material;self.ports=ports
        factory=operator_factory or ScalableExtrudedOperators
        host=factory(host_mesh,quadrature=quadrature,host_budget_bytes=host_budget_bytes)
        body=factory(body_mesh,quadrature=quadrature,host_budget_bytes=host_budget_bytes)
        nh,nb=host.n,body.n;lower=np.flatnonzero(abs(body_mesh.points_m[:,2]-body_mesh.points_m[:,2].min())<1e-14)
        internal=np.setdiff1d(np.arange(nb),lower);nf=len(internal);n=3*nh+3*nf*len(ports)
        hmap=sparse.hstack([sparse.eye(3*nh),sparse.csr_matrix((3*nh,n-3*nh))],format='csr');maps=[];checks=[]
        for j,p in enumerate(ports):
            contact,sign,check=shared_contact(host_mesh,body_mesh,centers[j],p['surface']);coo=contact.tocoo();rows=[];cols=[];values=[]
            for axis in range(3):
                rows.extend(lower[coo.row]+axis*nb);cols.extend(coo.col+axis*nh);values.extend(sign[axis]*coo.data)
                rows.extend(internal+axis*nb);cols.extend(3*nh+j*3*nf+axis*nf+np.arange(nf));values.extend(np.ones(nf))
            maps.append(sparse.coo_matrix((values,(rows,cols)),shape=(3*nb,n)).tocsr());checks.append(check)
        components=np.r_[np.repeat(np.arange(3),nh),np.tile(np.repeat(np.arange(3),nf),len(ports))]
        fixed=np.asarray(fixed,dtype=int)
        if np.any(fixed<0) or np.any(fixed>=n):raise ValueError('Invalid fixed coordinates')
        self.free=np.setdiff1d(np.arange(n),fixed);self.physical_dofs=n
        driven=tuple(j for j,p in enumerate(ports) if p.get('driven',False))
        self._initialize(host,body,hmap[:,self.free],[t[:,self.free] for t in maps],components[self.free],host_material,pzt_material,driven)
        self.report.update(assembly_s=time.perf_counter()-tick,physical_transducers=len(ports),contact_checks=checks,
            complete_layout_contacts_verified=True,all_transducers_active=True,production_defaults_changed=False,
            shared_interface=True,top_bottom_rotations='proper local-to-world diag(1,1,1) / diag(1,-1,-1)',
            host_assembly=host.report,body_assembly=body.report)
        from .defect_extruded_optimization import sparse_bytes
        self.report['assembled_sparse_bytes']=sum(sparse_bytes(a) for a in (self.k,self.m,self.bi,self.di,self.g))

    def device_operator(self,*,native=True,budget_bytes=None):
        if self.device is not None and self.device.closed:self.device=None
        if self.device is not None and self.device.native!=native:raise ValueError('Close the existing owner before changing backends')
        if self.device is None:
            from .gpu_defect_complete import DeviceCompletePlate
            self.device=DeviceCompletePlate(self,native=native,budget_bytes=budget_bytes)
        return self.device

    def fine_columns(self,boxes=(),edge_width_m=0.):
        """Whole host XY columns + every contact/physical PZT; no mass lumping."""
        nh=self.host_tensor.n;xyz=self.host_mesh.points_m;selected=np.zeros(nh,bool)
        for box in boxes:
            x0,x1,y0,y1=map(float,box)
            if not x0<=x1 or not y0<=y1:raise ValueError('Ordered XY box required')
            selected|=(xyz[:,0]>=x0-1e-13)&(xyz[:,0]<=x1+1e-13)&(xyz[:,1]>=y0-1e-13)&(xyz[:,1]<=y1+1e-13)
        if edge_width_m<0:raise ValueError('Nonnegative edge strip')
        if edge_width_m:
            selected|=np.any((xyz[:,:2]-xyz[:,:2].min(axis=0)<edge_width_m)|(xyz[:,:2].max(axis=0)-xyz[:,:2]<edge_width_m),axis=1)
        for t in self.maps:
            # Lower-body contact rows contain only mapped host coordinates.
            physical_ids=self.free[np.unique(t.indices)]
            selected[physical_ids[physical_ids<3*nh]%nh]=True
        xy=np.round(xyz[:,:2],13);_,inverse=np.unique(xy,axis=0,return_inverse=True)
        # Recess columns and a complete element halo are fine even if the
        # defect is remote from every transducer. Existing user boxes add to it.
        low=np.full(inverse.max()+1,np.inf);high=np.full(inverse.max()+1,-np.inf)
        np.minimum.at(low,inverse,xyz[:,2]);np.maximum.at(high,inverse,xyz[:,2])
        defect=(low>xyz[:,2].min()+1e-13)|(high<xyz[:,2].max()-1e-13)
        if defect.any():
            local=defect[inverse];touch=np.any(local[self.host_mesh.hexahedra],axis=1)
            selected[np.unique(self.host_mesh.hexahedra[touch])]=True
        columns=np.zeros(inverse.max()+1,bool);columns[inverse[selected]]=True;selected=columns[inverse]
        physical=np.r_[np.tile(selected,3),np.ones(self.physical_dofs-3*nh,bool)]
        return physical[self.free]
