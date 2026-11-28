"""Separate exact FP64 6x6x3 tensor kernel, including grouped PZT adapter.

Only quadrature contraction scheduling/storage changes. Existing coupled
mass, electrical factors, interface mapping and LTS algorithms are reused.
"""
import numpy as np
from traxis.gpu_spectral_partial import KERNEL
from traxis.gpu_compact_pzt_geometry import compress_geometry
from traxis.spectral_extruded_quadrature import ExtrudedTensorReference,thickness_basis


def kernel_source():
    required=('#define NQ 216','int x=t/(Q*Q),y=(t/Q)%Q,z=t%Q;',
        'for(int z=0;z<Q;++z)','v[(x*Q+y)*Q+z]',
        'const double* inv,const double* w,','double density) {',
        'int e=blockIdx.x,t=threadIdx.x;','const int* ids=all_ids+e*NP;',
        'const double* J=inv+(e*NQ+t)*9;','w[e*NQ+t]')
    if any(fragment not in KERNEL for fragment in required):
        raise RuntimeError('Reference kernel changed; use original implementation until adapter is revalidated')
    code=KERNEL.replace('#define NQ 216','#define QZ 3\n#define NQ (Q*Q*QZ)')
    code=code.replace('int x=t/(Q*Q),y=(t/Q)%Q,z=t%Q;', 'int x=t/(Q*QZ),y=(t/QZ)%Q,z=t%QZ;')
    code=code.replace('for(int z=0;z<Q;++z)', 'for(int z=0;z<QZ;++z)')
    code=code.replace('v[(x*Q+y)*Q+z]', 'v[(x*Q+y)*QZ+z]')
    code=code.replace('const double* inv,const double* w,', 'const double* Nz,const double* Gz,const double* inv,const double* w,')
    code=code.replace('double density) {','double density,const double* wz,int ne) {')
    code=code.replace('int e=blockIdx.x,t=threadIdx.x;', 'int e=blockIdx.x%ne,t=threadIdx.x,batch=blockIdx.x/ne;')
    code=code.replace('const int* ids=all_ids+e*NP;', 'const int* ids=all_ids+e*NP;u+=(mode==0?3*n:n)*batch;mechanical+=3*n*batch;scalar+=n*batch;')
    for pattern,replacement in [('N,N,N,a,b','N,N,Nz,a,b'),('G,N,N,a,b','G,N,Nz,a,b'),
                                 ('N,G,N,a,b','N,G,Nz,a,b'),('N,N,G,a,b','N,N,Gz,a,b')]:
        code=code.replace(pattern,replacement)
    code=code.replace('const double* J=inv+(e*NQ+t)*9;',
        'const double* v=inv+e*(4*Q*Q+1)+4*(t/QZ);'
        'double J[9]={v[0],v[1],0.,v[2],v[3],0.,0.,0.,inv[e*(4*Q*Q+1)+4*Q*Q]};')
    return code.replace('w[e*NQ+t]','(w[e*Q*Q+t/QZ]*wz[t%QZ])')


class DeviceExtrudedTensor:
    def __init__(self,reference,batches=1):
        import cupy as cp
        if type(batches) is not int or not 1<=batches<=32:raise ValueError('Batches 1..32 required')
        checked=ExtrudedTensorReference(reference)
        packed,weight,_,_=compress_geometry(reference);Nz,Gz,wz=thickness_basis()
        self.cp=cp;self.n=reference.n;self.ne=len(reference.mesh.hexahedra);self.batches=batches
        self.ids=cp.asarray(reference.mesh.hexahedra,dtype=cp.int32)
        self.N,self.G,self.Nz,self.Gz=[cp.asarray(v,order='C') for v in (reference.N,reference.G,Nz,Gz)]
        self.packed=cp.asarray(packed,order='C');self.weight=cp.asarray(weight,order='C');self.wz=cp.asarray(wz)
        self.C,self.E,self.eps=[cp.asarray(v,order='C') for v in reference.material.stress_charge]
        self.density=reference.material.density_kg_m3;self.report=checked.report
        self.inverse=object()  # reject incompatible old expanded-geometry ABI
        self.kernel=cp.RawKernel(kernel_source(),'apply',options=('--std=c++11','--fmad=false'))
    def apply(self,u,mechanical,scalar,mode=0):
        arrays=(u,mechanical,scalar)
        if mode not in (0,1,2,3):raise ValueError('Unknown tensor mode')
        if any(x.dtype!=np.dtype('float64') or not x.flags.c_contiguous for x in arrays):raise TypeError('Contiguous FP64 buffers required')
        if u.size!=(3 if mode==0 else 1)*self.n*self.batches or mechanical.size!=3*self.n*self.batches or scalar.size!=self.n*self.batches:
            raise ValueError('Wrong grouped tensor buffers')
        for i,x in enumerate(arrays):
            for y in arrays[i+1:]:
                if max(x.data.ptr,y.data.ptr)<min(x.data.ptr+x.nbytes,y.data.ptr+y.nbytes):raise ValueError('Overlapping tensor buffers')
        mechanical.fill(0.);scalar.fill(0.)
        self.kernel((self.ne*self.batches,),(128,),(self.ids,self.N,self.G,self.Nz,self.Gz,self.packed,self.weight,
            self.C,self.E,self.eps,u,mechanical,scalar,np.int32(self.n),np.int32(mode),np.float64(self.density),self.wz,np.int32(self.ne)))
    def bytes(self):
        return sum(x.nbytes for x in (self.ids,self.N,self.G,self.Nz,self.Gz,self.packed,self.weight,self.wz,self.C,self.E,self.eps))


def warp_mass_view(reference):
    """Reuse existing exact factors; do not duplicate their storage/ownership."""
    from traxis.gpu_spectral_mass_remedies import WarpCondensedMass,KERNEL as MASS_KERNEL
    obj=object.__new__(WarpCondensedMass)
    obj.__dict__.update(reference.__dict__)
    obj.reference=reference;obj.bodies=[dict(b) for b in reference.bodies]
    module=obj.cp.RawModule(code=MASS_KERNEL,options=('--std=c++11','--fmad=false'))
    obj.weighted_kernel=module.get_function('free_weighted');obj.warp_kernel=module.get_function('host_pack_warp')
    for b in obj.bodies:b['weighted']=obj.cp.empty(3*b['nxy'],dtype=obj.cp.float64)
    extra=sum(b['weighted'].nbytes for b in obj.bodies)
    obj.report=dict(reference.report,shared_factors=True,extra_gpu_bytes=reference.report['extra_gpu_bytes']+extra)
    obj.additional_bytes=extra
    return obj


def build_system(base,mesh,attachments=(),masses=(),*,warp_mass=False,pzt_backend='extruded',mass_backend='warp',**kwargs):
    """Opt-in exact adapter; reuses all existing initializer/fallback ownership."""
    from traxis import gpu_spectral_solver_optimized as original
    from traxis.gpu_local_aluminum import clone
    if pzt_backend not in ('extruded','sparse'):raise ValueError('Choose explicit extruded or sparse research backend')
    if mass_backend not in ('warp','ragged'):raise ValueError('Choose warp or ragged mass research backend')
    if mass_backend=='ragged' and not warp_mass:raise ValueError('Ragged mass requires explicit warp_mass opt-in')
    assemblies={}
    class Group(original.GroupedPZT):
        def __init__(self,data,attachments,reference_tensor):
            super().__init__(data,attachments,reference_tensor)
            try:
                if pzt_backend=='sparse':
                    from traxis.gpu_sparse_pzt_core import SparsePZTCore,prepare
                    try:
                        if id(data) not in assemblies:assemblies[id(data)]=prepare(data.tensor)
                        self.tensor=SparsePZTCore(data.tensor,self.count,assembly=assemblies[id(data)],include_diagnostics=False)
                    except MemoryError as error:
                        self.tensor=DeviceExtrudedTensor(data.tensor,self.count)
                        self.tensor.report=dict(self.tensor.report,sparse_fallback_reason=str(error))
                else:self.tensor=DeviceExtrudedTensor(data.tensor,self.count)
                self.extra_gpu_bytes+=self.tensor.bytes()
            except BaseException:
                self.factor.close();raise
    if warp_mass and not kwargs.get('condensed_mass',False):raise ValueError('Warp reuse requires exact condensed mass')
    try:system=clone(original.build_system,GroupedPZT=Group)(base,mesh,attachments,masses,**kwargs)
    finally:assemblies.clear()  # GPU owns its CSR arrays; release setup-only CPU matrices
    system.screen['advanced_pzt_core']=[dict(group.tensor.report) for group in (system.stiffness.storage.groups or [])]
    if warp_mass:
        try:
            system.warp_mass_view=warp_mass_view(system.condensed_mass)
            system.inverse_mass_inplace=system.warp_mass_view.apply
            system.screen['warp_shared_factor_extra_bytes']=system.warp_mass_view.additional_bytes
            if mass_backend=='ragged':
                from traxis.gpu_ragged_spectral_mass import RaggedCondensedMass
                try:ragged=RaggedCondensedMass(system,mesh,attachments)
                except MemoryError as error:system.screen['ragged_mass_fallback_reason']=str(error)
                else:
                    system.ragged_mass=ragged;system.inverse_mass_inplace=ragged.apply
                    system.native_factors.extend(ragged.factors);system.screen['ragged_mass']=ragged.report
                    original_close=system.close
                    def close():
                        try:ragged.close()
                        finally:original_close()
                    system.close=close
        except BaseException:
            system.close();raise
    return system


def gpu_lts_simulate(*args,**kwargs):
    """Reuse unchanged existing exact-optimization LTS executor."""
    from traxis.gpu_spectral_solver_optimized import gpu_lts_simulate as run
    return run(*args,**kwargs)
