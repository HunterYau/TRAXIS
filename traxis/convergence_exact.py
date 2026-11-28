"""Exact optimized convergence operator assembly; all old builders retained."""
from types import SimpleNamespace
import time
import numpy as np
from scipy import sparse
_HOST_UPPER_CACHE={}


def reduced_sparse(reference,max_workspace_mib=1024):
    """Verified extrusion: unchanged six-point XY, exact three-point Z forms."""
    import psutil
    from traxis.spectral_extruded_quadrature import ExtrudedTensorReference
    r=ExtrudedTensorReference(reference);mesh=r.mesh;n=r.n;ne=len(mesh.hexahedra)
    if ne*14*27**2*24*2>min(max_workspace_mib*2**20,.3*psutil.virtual_memory().available):raise MemoryError('Sparse reduced assembly workspace')
    tick=time.perf_counter();N=np.einsum('ai,bj,ck->abcijk',r.N,r.N,r.Nz).reshape(108,27)
    ref=np.stack([np.einsum('ai,bj,ck->abcijk',*a).reshape(108,27) for a in r.axes],axis=1)
    rows=[[],[],[],[]];cols=[[],[],[],[]];values=[[],[],[],[]];C,E,eps=r.material.stress_charge
    for e,ids in enumerate(mesh.hexahedra):
        grad=r.inverse[e].reshape(108,3,3)@ref;w=r.weight[e].ravel();strain=np.zeros((108,6,81))
        for i in range(3):strain[:,i,i*27:(i+1)*27]=grad[:,i]
        for k,i,j in ((3,1,2),(4,0,2),(5,0,1)):
            strain[:,k,i*27:(i+1)*27]=grad[:,j];strain[:,k,j*27:(j+1)*27]=grad[:,i]
        K=np.einsum('qji,jk,qkl,q->il',strain,C,strain,w,optimize=True)
        B=np.einsum('qji,jk,qkl,q->il',strain,E.T,grad,w,optimize=True)
        D=np.einsum('qji,jk,qkl,q->il',grad,eps,grad,w,optimize=True)
        M=r.material.density_kg_m3*N.T@(w[:,None]*N);vector=np.concatenate([ids+i*n for i in range(3)])
        for k,(a,rr,cc) in enumerate(((K,vector,vector),(M,ids,ids),(B,vector,ids),(D,ids,ids))):
            rows[k].append(np.repeat(rr,len(cc)));cols[k].append(np.tile(cc,len(rr)));values[k].append(a.ravel())
    matrices=[]
    for k,size in enumerate(((3*n,3*n),(n,n),(3*n,n),(n,n))):
        matrices.append(sparse.coo_matrix((np.concatenate(values[k]),(np.concatenate(rows[k]),np.concatenate(cols[k]))),shape=size).tocsr())
        rows[k].clear();cols[k].clear();values[k].clear()
    return SimpleNamespace(stiffness=matrices[0],mass=sparse.block_diag([matrices[1]]*3,format='csr'),coupling=matrices[2],dielectric=matrices[3],
        sparse_core_setup_seconds=time.perf_counter()-tick,sparse_core_mesh=reference.mesh,sparse_core_material=reference.material,
        quadrature=[6,6,3])


def build_system(base,mesh,attachments,masses,*,backend='exact',native=True):
    """Reference: original local adapter; exact: compatible successful optimizations."""
    if backend=='reference':
        from traxis.gpu_local_aluminum import build_system as original
        return original(base,mesh,attachments,masses,native=native)
    if backend!='exact' or not native:raise ValueError('Choose exact/native or retained reference')
    from traxis import gpu_spectral_solver_optimized as old
    from traxis.gpu_local_aluminum import clone
    from traxis.gpu_extruded_pzt import DeviceExtrudedTensor,warp_mass_view
    from traxis.gpu_aligned_elastic import AlignedMappedHost
    from traxis.gpu_sparse_pzt_core import SparsePZTCore
    cache={}
    class Group(old.GroupedPZT):
        def __init__(self,data,ports,tensor):
            super().__init__(data,ports,tensor)
            try:
                if id(data) not in cache:cache[id(data)]=reduced_sparse(data.tensor)
                self.tensor=SparsePZTCore(data.tensor,self.count,assembly=cache[id(data)],max_device_mib=1024,include_diagnostics=False)
                self.tensor.report['quadrature']=[6,6,3]
            except MemoryError as exc:
                self.tensor=DeviceExtrudedTensor(data.tensor,self.count)
                self.tensor.report=dict(self.tensor.report,fallback_reason=str(exc))
            except BaseException:self.factor.close();raise
            self.extra_gpu_bytes+=self.tensor.bytes()
    try:s=clone(old.build_system,GroupedPZT=Group)(base,mesh,attachments,masses,native=True,condensed_mass=True)
    finally:cache.clear()
    try:
        storage=s.stiffness.storage;s.reference_advanced_host=storage.base
        storage.base=AlignedMappedHost(storage.base.reference)
        s.warp_mass_view=warp_mass_view(s.condensed_mass);s.inverse_mass_inplace=s.warp_mass_view.apply
        s.screen['convergence_exact']=dict(mass='consistent exact thickness Schur and shared warp RHS',electrical='grouped exact native SpSM',
            pzt=[g.tensor.report for g in storage.groups],aluminum='aligned six-stress mapped tensor',precision='float64',approximation=False)
        return s
    except BaseException:s.close();raise


def assembled_upper(layout,mesh,body_upper,progress=lambda **k:None):
    """Ke<=Ue Me survives congruence/assembly, including tied consistent mass.

    The effective PZT element bound already includes the pointwise dielectric
    upper constitutive tensor. It bounds condensed/open electrical stiffness.
    This is a floating-point enclosure, not interval arithmetic.
    """
    from traxis.tensor_hex import element_matrices
    from traxis.lts_configuration_research import dense_element_upper
    geometries={tuple(np.diag(np.linalg.inv(layout.jacobian)))}
    geometries.update(tuple(v) for q in mesh.patches for v in q.block.inverse)
    uppers=[]
    for i,inv in enumerate(sorted(geometries)):
        key=(layout.order,tuple(inv),mesh.material.young_pa,mesh.material.poisson,mesh.material.density_kg_m3)
        if key not in _HOST_UPPER_CACHE:
            k,_,mass=element_matrices(layout.order,np.diag(1/np.array(inv)),mesh.material,'gll')
            r=1/np.sqrt(np.tile(mass,3));_HOST_UPPER_CACHE[key]=dense_element_upper(k*r[:,None]*r[None,:])['upper_s2']
        uppers.append(_HOST_UPPER_CACHE[key])
        progress(phase='element_bounds',completed=i+1,total=len(geometries))
    bound=max(max(uppers),body_upper)*(1+1e-10)
    return dict(upper_s2=bound,ordinary_dt_s=2/np.sqrt(bound),host_upper_s2=max(uppers),body_upper_s2=body_upper,
        actual_host_shapes=len(uppers),method='maximum of actual local form bounds; no dense global matrix',formal_interval_certificate=False)
