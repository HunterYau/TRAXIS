"""Separate equivalent mapped-host and grouped-PZT operators for original LTS.

No global plate matrices, no new time recurrence, no approximated mass/electrics.
Reference operators remain allocated/available. Intended for component validation
before any full-model adoption.
"""
import numpy as np
from scipy import sparse
from traxis.gpu_tensor import KERNEL as HOST_KERNEL
from traxis.gpu_elements import _Storage,GPUElementOperator
from traxis.gpu_local_aluminum import (HybridActions,HybridReusable,clone,
    build_system as reference_build)
from traxis.gpu_local_aluminum_batched import build_system as batched_build
from traxis.gpu_spectral_partial import KERNEL as PZT_KERNEL
from traxis.gpu_spectral_matrixfree import csr_arrays

GROUP_KERNELS=r'''
extern "C" __global__ void pull(const int* ptr,const int* col,const double* v,
 const long long* ids,const double* x,double* u,int n,int batches){
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t<3*n*batches){int b=t/(3*n),c=(t/n)%3,r=t%n,row=b*n+r;double s=0.;
 for(int j=ptr[row];j<ptr[row+1];++j)s+=v[j]*x[ids[3*col[j]+c]];u[t]=s;}}
extern "C" __global__ void push(const int* ptr,const int* col,const double* v,
 const long long* ids,const double* u,double* x,int n,int q){
 int t=blockIdx.x*blockDim.x+threadIdx.x;
 if(t<3*q){int r=t/3,c=t%3;double s=0.;for(int j=ptr[r];j<ptr[r+1];++j){int k=col[j];s+=v[j]*u[(k/n)*3*n+c*n+k%n];}x[ids[t]]+=s;}}
extern "C" __global__ void extract(const int* ids,const double* charge,double* rhs,int n,int ni,int batches){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<ni*batches)rhs[t]=charge[(t/ni)*n+ids[t%ni]];}
extern "C" __global__ void insert(const int* ids,const double* rhs,double* phi,int n,int ni,int batches){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<ni*batches)phi[(t/ni)*n+ids[t%ni]]=rhs[t];}
extern "C" __global__ void rank_one(const int* starts,const long long* ids,const double* g,
 const double* cap,const bool* open,const double* x,double* out){
 int b=blockIdx.x,t=threadIdx.x;if(!open[b])return;__shared__ double sums[256];double s=0.;
 int start=starts[b],stop=starts[b+1];for(int i=start+t;i<stop;i+=256)s+=g[i]*x[ids[i]];
 sums[t]=s;__syncthreads();for(int d=128;d;d/=2){if(t<d)sums[t]+=sums[t+d];__syncthreads();}
 for(int i=start+t;i<stop;i+=256)out[ids[i]]+=g[i]*sums[0]/cap[b];}
'''

class MappedHost:
    """Apply only retained parent elements directly to hybrid coordinates."""
    def __init__(self,reference):
        self.reference=reference;self.cp=reference.cp;self.mesh=reference.mesh
        self.base=reference.base;self.ns=reference.ns
        cp=self.cp;m=self.mesh
        if m.n>=np.iinfo(np.int32).max:raise ValueError('Mapped host requires 32-bit scalar node indices')
        # Check topology before any device read; removed nodes must never occur
        # in retained elements. Chunk metadata to avoid a whole-plate gather.
        p=self.base.layout.order;nx,ny,nz=self.base.layout.cells
        i,j,k=np.indices((p+1,)*3).reshape(3,-1)
        retained=np.setdiff1d(np.arange(self.base.ne),m.removed_elements)
        for start in range(0,len(retained),1024):
            e=retained[start:start+1024,None];ex=e//(ny*nz);ey=(e//nz)%ny;ez=e%nz
            nodes=((ex*p+i)*(ny*p+1)+ey*p+j)*(nz*p+1)+ez*p+k
            if np.any(m.old_to_new[nodes]<0):raise ValueError('Retained host cell references a removed node')
        self.map=cp.asarray(m.old_to_new,dtype=cp.int32)
        self.full_ids=np.setdiff1d(np.arange(self.base.ne),m.removed_elements).astype(np.int32)
        self.full=cp.asarray(self.full_ids);self.selected=None
        self.blocks=[b for sign,b in reference.blocks if sign>0]
        code=HOST_KERNEL.replace('tensor_apply(','mapped_apply(').replace('int ne) {',
            'int ne,const int* selected,const int* mapping) {').replace('int q=order+1,n=q*q*q;',
            'e=selected[e];\n int q=order+1,n=q*q*q;')
        line='node=((long long)(ex*order+i)*(ny*order+1)+ey*order+j)*(nz*order+1)+ez*order+k;'
        if line not in code:raise RuntimeError('Reference host source changed')
        code=code.replace(line,line+'node=mapping[node];')
        self.kernel=cp.RawKernel(code,'mapped_apply',options=('--std=c++11',f'-DLOCAL_NODES={(m.base.order+1)**3}'))
        self.extra_gpu_bytes=self.map.nbytes+self.full.nbytes
    def select(self,fine):
        selected=self.reference.select(fine)
        selected=np.setdiff1d(selected,self.mesh.removed_elements).astype(np.int32)
        self.selected=self.cp.asarray(selected);return selected
    def launch(self,x,out,local=False):
        b=self.base;nx,ny,nz=b.layout.cells;selected=self.selected if local else self.full
        if selected is None:raise RuntimeError('Select fine elements before local action')
        out.fill(0.)
        if len(selected):self.kernel((len(selected),),(b.screen['kernel_threads'],),
            (b.derivative,b.weights,b.inverse,x,out,np.int32(nx),np.int32(ny),np.int32(nz),np.int32(b.layout.order),
             np.int64(self.ns),np.float64(b.determinant),np.float64(b.lam),np.float64(b.mu),np.float64(1.),
             np.int32(len(selected)),selected,self.map))
        for block in self.blocks:out[block.ids]+=block.apply(x)
    def _launch(self,x,out,stiffness_scale=0.,mass_scale=0.,*,inverse=False):
        if inverse or mass_scale:raise ValueError('Use exact mass actions')
        self.launch(x,out)
        if stiffness_scale!=1.:out*=stiffness_scale

class GroupTensor:
    def __init__(self,reference,batches):
        self.__dict__.update(reference.__dict__);self.batches=batches
        head='int e=blockIdx.x,t=threadIdx.x;const int* ids=all_ids+e*NP;'
        if head not in PZT_KERNEL:raise RuntimeError('Reference PZT source changed')
        code=PZT_KERNEL.replace('double density) {','double density,int ne) {').replace(head,
            'int e=blockIdx.x%ne,t=threadIdx.x,batch=blockIdx.x/ne;const int* ids=all_ids+e*NP;'
            'u+=(mode==0?3*n:n)*batch;mechanical+=3*n*batch;scalar+=n*batch;')
        self.kernel=self.cp.RawKernel(code,'apply',options=('--std=c++11','--fmad=false'))
    def apply(self,u,mechanical,scalar,mode):
        mechanical.fill(0.);scalar.fill(0.)
        self.kernel((self.ne*self.batches,),(256,),(self.ids,self.N,self.G,self.inverse,self.weight,
            self.C,self.E,self.eps,u,mechanical,scalar,np.int32(self.n),np.int32(mode),np.float64(self.density),np.int32(self.ne)))

class GroupedPZT:
    def __init__(self,data,attachments,reference_tensor):
        import cupy as cp
        from traxis.gpu_cached_lu import CachedLU
        from traxis.gpu_native_cusparse import NativeCachedLU,NativeLibrary
        self.cp=cp;self.count=len(attachments);self.n=data.n;self.ni=len(data.inside)
        factor=data.electrical_lu
        reserve=4*sum(a.nbytes for a in (factor.L.data,factor.L.indices,factor.L.indptr,factor.U.data,factor.U.indices,factor.U.indptr))
        reserve+=self.count*(15*self.n*8+len(attachments[0].indices)*32)+64*2**20
        if reserve>.4*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Insufficient GPU headroom for grouped PZT and fallback')
        self.tensor=GroupTensor(reference_tensor,self.count)
        mapping=sparse.block_diag([a.t for a in attachments],format='csr')
        self.q=mapping.shape[1];self.t=csr_arrays(mapping);self.tt=csr_arrays(mapping.T)
        self.ids=cp.asarray(np.concatenate([a.indices[a.positions] for a in attachments],axis=0).ravel(),dtype=cp.int64)
        self.u=cp.empty(self.count*3*self.n);self.k=cp.empty_like(self.u);self.correction=cp.empty_like(self.u)
        self.charge=cp.empty(self.count*self.n);self.phi=cp.empty_like(self.charge);self.dummy=cp.empty_like(self.charge)
        self.inside=cp.asarray(data.inside,dtype=cp.int32)
        self.factor=NativeCachedLU(CachedLU(data.electrical_lu,self.count),NativeLibrary())
        self.g=cp.asarray(np.concatenate([a.coupling for a in attachments]))
        self.gids=cp.asarray(np.concatenate([a.indices for a in attachments]),dtype=cp.int64)
        self.starts=cp.asarray(np.r_[0,np.cumsum([len(a.indices) for a in attachments])],dtype=cp.int32)
        self.cap=cp.asarray([a.total_capacitance_f for a in attachments]);self.open=cp.asarray([a.electrical=='open' for a in attachments])
        self.module=cp.RawModule(code=GROUP_KERNELS,options=('--std=c++11','--fmad=false'))
        self.ops={name:self.module.get_function(name) for name in ['pull','push','extract','insert','rank_one']}
        self.extra_gpu_bytes=self.factor.bytes()+sum(a.nbytes for a in (*self.t,*self.tt,self.ids,self.u,self.k,
            self.correction,self.charge,self.phi,self.dummy,self.inside,self.g,self.gids,self.starts,self.cap,self.open))
    def launch(self,name,n,args):self.ops[name](((n+255)//256,),(256,),args)
    def apply(self,x,out):
        n,q,b=self.n,self.q,self.count;ni=self.ni
        self.launch('pull',3*n*b,(*self.t,self.ids,x,self.u,np.int32(n),np.int32(b)))
        self.tensor.apply(self.u,self.k,self.charge,0)
        self.launch('extract',ni*b,(self.inside,self.charge,self.factor.rhs,np.int32(n),np.int32(ni),np.int32(b)))
        value=self.factor.solve();self.phi.fill(0.)
        self.launch('insert',ni*b,(self.inside,value,self.phi,np.int32(n),np.int32(ni),np.int32(b)))
        self.tensor.apply(self.phi,self.correction,self.dummy,3)
        self.cp.add(self.k,self.correction,out=self.k)
        self.launch('push',3*q,(*self.tt,self.ids,self.k,out,np.int32(n),np.int32(q)))
        self.ops['rank_one']((b,),(256,),(self.starts,self.gids,self.g,self.cap,self.open,x,out))

class OptimizedStorage(_Storage):
    def __init__(self,reference,host,groups):
        self.__dict__.update(reference.__dict__);self.reference=reference;self.base=host;self.groups=groups
    def matvec(self,matrix,values):return self.reference.matvec(matrix,values)
    def add_pzt(self,x,out):
        if self.groups is None:
            for p in self.device_patches:out[p.ids]+=p.stiffness(x[p.ids])
        else:
            for group in self.groups:group.apply(x,out)
    def stiffness_into(self,x,out,local=False):
        self.base.launch(x[:self.host_dofs],out[:self.host_dofs],local=local)
        out[self.host_dofs:].fill(0.);self.add_pzt(x,out)
    def _launch(self,x,out,stiffness_scale=0.,mass_scale=0.,*,inverse=False):
        if inverse or mass_scale:raise ValueError('Use exact mass actions')
        self.stiffness_into(x,out)
        if stiffness_scale!=1.:out*=stiffness_scale
        self.applications+=1

class FastActions(HybridActions):
    def local(self,x):
        cp=self.storage.cp;projected=cp.where(self.fine,x,0.);result=cp.empty_like(x)
        self.storage.stiffness_into(projected,result,local=True);self.local_count+=1
        return self.inverse(result)

class FastReusable(HybridReusable):
    def local_into(self,x,out):
        self.storage.stiffness_into(x,out,local=True);self.inverse_into(out)

def build_system(base,mesh,attachments=(),masses=(),*,guard=None,native=False,
                 mapped_host=True,group_electrical=True,batched_mass=True,condensed_mass=False,gll_mass=False):
    if not native:raise ValueError('Use the retained reference for non-native execution')
    if condensed_mass and gll_mass:raise ValueError('Choose exact condensation OR approximate GLL mass')
    system=(batched_build if batched_mass and not (condensed_mass or gll_mass) else reference_build)(base,mesh,attachments,masses,guard=guard,native=True)
    reference=system.stiffness.storage;groups=[]
    try:
        if condensed_mass or gll_mass:
            if gll_mass:
                from traxis.gpu_gll_spectral_mass import GLLBatchedMass
                condensed=GLLBatchedMass(system,mesh,attachments)
            else:
                from traxis.gpu_condensed_spectral_mass import CondensedBatchedMass
                condensed=CondensedBatchedMass(system,mesh,attachments)
            system.reference_inverse_mass_inplace=system.inverse_mass_inplace
            system.inverse_mass_inplace=condensed.apply;system.condensed_mass=condensed
            if gll_mass:
                system.reference_mass_quadratic=system.mass_quadratic
                system.mass_quadratic=condensed.mass_quadratic
                system.reference_mass_diagonal=system.mass_diagonal
                system.mass_diagonal=condensed.cp.asnumpy(condensed.diagonal)
                system.reference_stable_dt_s=system.stable_dt_s
                system.stable_dt_s/=np.sqrt(condensed.report['consistent_to_gll_mass_bound'])
                system.screen['stable_dt_s']=system.stable_dt_s
                system.screen['stability_qualification']='Approximate GLL research mass: full-system LTS certificate not established'
            system.native_factors.append(condensed.factor)
            system.screen['gll_mass' if gll_mass else 'condensed_mass']=condensed.report
            system.screen['device_storage_screen_mib']+=condensed.report['extra_gpu_bytes']/2**20
            old_close=system.close
            def close_condensed():
                try:condensed.factor.close()
                finally:old_close()
            system.close=close_condensed
        if group_electrical:
            for data_id in set(id(a.data) for a in attachments):
                selected=[a for a in attachments if id(a.data)==data_id];data=selected[0].data
                pzt_patches=[p for p in reference.device_patches if hasattr(p,'component')]
                ref=pzt_patches[next(i for i,a in enumerate(attachments) if id(a.data)==data_id)].component.tensor
                group=GroupedPZT(data,selected,ref);groups.append(group);system.native_factors.append(group.factor)
        host=MappedHost(reference.base) if mapped_host else reference.base
        storage=OptimizedStorage(reference,host,groups if group_electrical else None)
        if gll_mass:
            count=len(mesh.mass_blocks)
            if len(storage.patches)!=count+len(condensed.body_actions):raise ValueError('Unexpected diagnostic mass ordering')
            storage.patches=list(storage.patches[:count])+[(ids,k,mass,inv)
                for (ids,k,old_mass,inv),mass in zip(storage.patches[count:],condensed.body_actions)]
        system.screen['equivalent_extra_gpu_bytes']=sum(g.extra_gpu_bytes for g in groups)+getattr(host,'extra_gpu_bytes',0)
        system.screen['device_storage_screen_mib']+=system.screen['equivalent_extra_gpu_bytes']/2**20
        system.reference_stiffness=system.stiffness;system.stiffness=GPUElementOperator(storage,1.,0.)
        system.screen['spectral_optimization_options']=dict(mapped_host=mapped_host,group_electrical=group_electrical,
            batched_mass=batched_mass and not (condensed_mass or gll_mass),condensed_mass=condensed_mass,gll_mass=gll_mass)
        close_reference=system.close
        def close():
            try:
                for group in groups:group.factor.close()
            finally:close_reference()
        system.close=close;return system
    except BaseException:
        for group in groups:group.factor.close()
        system.close();raise

def gpu_lts_simulate(system,*args,**kwargs):
    """Unchanged executor code objects with separate, equivalent action factories."""
    from traxis import gpu_lts_optimized as original
    if kwargs.get('substeps',2)!=2:raise ValueError('Use reference for other ratios')
    if kwargs.get('screen_stability',True):raise NotImplementedError('No new full-system certificate')
    execute=clone(original._execute,ReusableActions=FastReusable,LocalActions=FastActions)
    simulate=clone(original.gpu_lts_simulate,_execute=execute)
    return simulate(system,*args,**kwargs)
