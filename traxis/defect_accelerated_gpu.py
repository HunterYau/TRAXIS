"""Separate exact GPU adapters for the complete consistent-mass defect model.

Reference solvers/integrators are never patched. Individual switches permit
paired qualification. All quadrature, electric unknowns, contact maps and FP64
mass entries are retained. Tensor paths require the existing affine extrusion
contract; there is no unannounced approximation or backend fallback.
"""
import hashlib,time
import numpy as np
from scipy import sparse
from .gpu_defect_mass_leaf_research import DeviceLeafMass,KERNEL as LEAF_CODE
from .gpu_defect_complete import BudgetedLeafMass,BudgetedSeparatedDielectric
from .gpu_defect_extruded_optimization import _Owner


CODE=r'''
extern "C" __global__ void gather(const long long* ids,const double* x,double* b,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)b[i]=x[ids[i]];}
extern "C" __global__ void scatter_add(const long long* ids,const double* b,double* x,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[ids[i]]+=b[i];}
extern "C" __global__ void scatter_set(const long long* ids,const double* b,double* x,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)x[ids[i]]=b[i];}
extern "C" __global__ void recurrence(const double* old,const double* u,const double* a,
 const double* drive,const double* sample,double* out,double H2,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){double v=a[i]-drive[i]*sample[0];v*=-H2;out[i]=(u[i]+u[i]-old[i])+v;}}
extern "C" __global__ void advance(double* old,double* u,const double* a,
 const double* drive,const double* sample,double H2,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){double previous=u[i];double v=a[i]-drive[i]*sample[0];v*=-H2;u[i]=(previous+previous-old[i])+v;old[i]=previous;}}
extern "C" __global__ void finish_record(const double* value,const double* inverse_cap,
 double* trace,int* counter,int offset,int ports){
 int p=threadIdx.x;if(p<ports)trace[(long long)(counter[0]+1)*ports+p]=value[offset+p]*inverse_cap[p];
 __syncthreads();if(p==0)counter[0]++;}
'''


class SparseAction:
    """Existing warp CSR arithmetic with explicit fixed buffers, no empty work."""
    def __init__(self,a):
        import cupy as cp
        from .gpu_sparse_pzt_core import KERNEL
        a=a.tocsr(copy=True);a.sum_duplicates();a.eliminate_zeros();a.sort_indices()
        if max(a.shape)>np.iinfo(np.int32).max or a.nnz>np.iinfo(np.int32).max:raise MemoryError('CSR exceeds int32 contract')
        self.cp=cp;self.shape=a.shape;self.nnz=a.nnz;self.closed=False
        self.arrays=[cp.asarray(v,dtype=d) for v,d in ((a.indptr,cp.int32),(a.indices,cp.int32),(a.data,cp.float64))]
        self.kernel=cp.RawModule(code='#define BATCHES 1\n'+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply')
        self.bytes=sum(v.nbytes for v in self.arrays)
    def apply(self,x,y):
        if self.closed or x.dtype!=np.dtype('float64') or y.dtype!=np.dtype('float64') or x.shape!=(self.shape[1],1) or y.shape!=(self.shape[0],1):raise ValueError('Fixed independent FP64 CSR buffers required')
        self.kernel(((self.shape[0]+7)//8,),(256,),(*self.arrays,x,y,np.int32(self.shape[0]),np.int32(self.shape[1])))
    def bind_stream(self,stream):pass
    def close(self):self.closed=True


class MultiRHSLeafMass(DeviceLeafMass):
    """Resource-budgeted buffer construction; inherited exact solve unchanged.

    Existing DeviceLeafMass has a component-only 1-GiB cap. BudgetedLeafMass
    has fixed nrhs=1. This constructor extends that plumbing to nrhs>1;
    apply(), packing/condensation/reconstruction kernels remain inherited.
    """
    def __init__(self,leaf,nrhs,*,native=True,budget_bytes=None):
        import cupy as cp
        forecast=self.initial_forecast(leaf,nrhs)
        if forecast>min(.65*cp.cuda.runtime.memGetInfo()[0],budget_bytes or float('inf')):raise MemoryError('Shared mass forecast exceeds actual GPU headroom')
        self._initialize(nrhs,native);self.n=leaf.n;self.nr=len(leaf.reference.retained);self.nc=len(leaf.core)
        try:
            self.retained=cp.asarray(leaf.reference.retained,dtype=cp.int64);self.core=cp.asarray(leaf.core,dtype=cp.int64)
            self.boundary_rhs=cp.empty((self.nr,nrhs),dtype=cp.float64,order='F');self.boundary_solution=cp.empty_like(self.boundary_rhs)
            self.schur=self._factor(leaf.factor,nrhs);self.parts=[]
            for j,p in enumerate(leaf.reference.parts):
                end=leaf.by_part.get(j);nx,nz=p.ids.shape
                extra=None if end is None else dict(ids=cp.asarray(end.ids,dtype=cp.int64),other=self._csr(end.other),transpose=self._csr(end.other.T),alpha=float(end.cross/end.diagonal),diagonal=float(end.diagonal))
                self.parts.append(dict(nx=nx,nz=nz,ids=cp.asarray(p.ids,dtype=cp.int64),zi=cp.asarray(p.zi,order='C'),w=cp.asarray(p.w,order='C'),
                    boundary=self._csr(p.boundary),transpose=self._csr(p.boundary.T),leaf=extra,factor=self._factor(p.factor,(nz+int(extra is not None))*nrhs)))
            module=cp.RawModule(code=LEAF_CODE,options=('--std=c++11','--fmad=false'))
            self.leaf_kernels={k:module.get_function(k) for k in ('core_pack','leaf_condense','leaf_pack','core_scatter','leaf_scatter')}
            self.report=dict(leaf.report,nrhs=nrhs,forecast_bytes=forecast,factor_bytes=sum(f.bytes() for f in self.factors),graph_supported=native,shared=True)
        except BaseException:self.close();raise
    def initial_forecast(self,leaf,nrhs):
        return 64*(leaf.factor.nnz+sum(p.factor.nnz for p in leaf.reference.parts))+leaf.n*nrhs*8*12


def leaf_identity(leaf):
    """Exact byte fingerprint, not a numerical-similarity reuse heuristic."""
    h=hashlib.sha256()
    def array(x):
        x=np.asarray(x);h.update(str((x.shape,x.dtype)).encode());h.update(x.tobytes())
    def matrix(a):
        a=a.tocsr();array(a.indptr);array(a.indices);array(a.data)
    def factor(f):matrix(f.L);matrix(f.U);array(f.perm_r);array(f.perm_c)
    array(leaf.reference.retained);array(leaf.core);factor(leaf.factor)
    for j,p in enumerate(leaf.reference.parts):
        array(p.ids);array(p.zi);array(p.w);matrix(p.boundary);factor(p.factor)
        e=leaf.by_part.get(j);h.update(str(e is None).encode())
        if e is not None:array(e.ids);matrix(e.other);array([e.diagonal,e.cross])
    return h.hexdigest()


class SharedCartesianMass:
    def __init__(self,plate,*,native=True,budget_bytes=None,leaf_factory=None):
        import cupy as cp
        tick=time.perf_counter();identities=[leaf_identity(m) for m in plate.mass]
        if len(set(identities))!=1 or len({len(c) for c in plate.columns})!=1:raise ValueError('Cartesian mass systems differ; explicitly select retained reference')
        self.cp=cp;self.n=plate.n;self.scalar_n=len(plate.columns[0]);self.closed=False
        self.ids=cp.asarray(np.concatenate(plate.columns),dtype=cp.int64)
        self.b=cp.empty((self.scalar_n,3),dtype=cp.float64,order='F');self.answer=cp.empty_like(self.b)
        self.owner=(MultiRHSLeafMass if leaf_factory is None else leaf_factory)(plate.mass[0],3,native=native,budget_bytes=budget_bytes)
        mod=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.gather=mod.get_function('gather');self.scatter=mod.get_function('scatter_set')
        self.report=dict(shared_scalar_factors=True,Cartesian_rhs=3,exact_identity_sha256=identities[0],factor_bytes=self.owner.report['factor_bytes'],setup_s=time.perf_counter()-tick)
    def apply(self,x,y):
        self.gather(((self.n+255)//256,),(256,),(self.ids,x,self.b,np.int32(self.n)))
        self.owner.apply(self.b,self.answer)
        self.scatter(((self.n+255)//256,),(256,),(self.ids,self.answer,y,np.int32(self.n)))
    def bind_stream(self,s):self.owner.bind_stream(s)
    def close(self):
        if not self.closed:self.owner.close();self.closed=True


TENSOR_CODE=r'''
extern "C" __global__ void tensor_action(
 const int* p0,const int* c0,const double* v0,const int* p1,const int* c1,const double* v1,
 const int* p2,const int* c2,const double* v2,const int* p3,const int* c3,const double* v3,
 const long long* ids,const double* signs,const double* z,const double* x,double* y,int rows){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;if(row>=rows)return;
 const int* ps[4]={p0,p1,p2,p3};const int* cs[4]={c0,c1,c2,c3};const double* vs[4]={v0,v1,v2,v3};
 double total[NZ];for(int t=0;t<NZ;t++)total[t]=0.;
 for(int q=0;q<4;q++){
  double acc[NZ];for(int t=0;t<NZ;t++)acc[t]=0.;
  for(int j=ps[q][row]+lane;j<ps[q][row+1];j+=32){int col=cs[q][j];double value=vs[q][j];
   for(int t=0;t<NZ;t++){long long at=(long long)col*NZ+t;acc[t]+=value*signs[at]*x[ids[at]];}}
  for(int t=0;t<NZ;t++)for(int d=16;d;d/=2)acc[t]+=__shfl_down_sync(0xffffffff,acc[t],d);
  if(lane==0)for(int t=0;t<NZ;t++)for(int s=0;s<NZ;s++)total[t]+=z[q*NZ*NZ+t*NZ+s]*acc[s];
 }
 if(lane==0)for(int t=0;t<NZ;t++){long long at=(long long)row*NZ+t;y[ids[at]]+=signs[at]*total[t];}
}
'''


class TensorMechanical:
    """Exact four-term planar/thickness contractions; no 3-D CSR stiffness."""
    def __init__(self,plate):
        import cupy as cp
        from .defect_component_optimized import isotropic_tensor
        tick=time.perf_counter();self.cp=cp;self.n=plate.n;self.closed=False;self.regions=[];cache={};stored=0
        c,e,eps=plate.pzt_material.stress_charge
        inputs=[(plate.host_tensor,plate.hmap,isotropic_tensor(plate.host_material))]+[(plate.body_tensor,t,c) for t in plate.maps]
        for op,mapping,C in inputs:
            if np.any(np.diff(mapping.indptr)!=1) or np.any(abs(abs(mapping.data)-1)>2e-12):raise ValueError('Tensor adapter requires qualified signed shared-node maps')
            for number,r in enumerate(op.regions):
                nz=r.grid.shape[1]
                if not 1<=nz<=16:raise ValueError('Bounded register thickness 1..16 required')
                key=(id(op),number,C.tobytes())
                if key not in cache:
                    blocks=r.constitutive_blocks(C,np.zeros((3,6)),np.zeros((3,3)))['stiffness'];arrays=[]
                    for b in blocks:
                        b=b.tocsr();b.eliminate_zeros();b.sort_indices()
                        if b.nnz>np.iinfo(np.int32).max:raise MemoryError('Planar CSR index overflow')
                        a=[cp.asarray(v,dtype=d) for v,d in ((b.indptr,cp.int32),(b.indices,cp.int32),(b.data,cp.float64))];arrays.extend(a);stored+=sum(v.nbytes for v in a)
                    cache[key]=arrays
                local=np.concatenate([r.grid+a*op.n for a in range(3)]);ids=mapping.indices[local];signs=mapping.data[local]
                if len(np.unique(ids))!=ids.size:raise ValueError('Region has duplicate physical outputs; no unsafe scatter')
                z=np.asarray(r.line);kernel=cp.RawModule(code=f'#define NZ {nz}\n'+TENSOR_CODE,options=('--std=c++11','--fmad=false')).get_function('tensor_action')
                entry=dict(arrays=cache[key],ids=cp.asarray(ids,dtype=cp.int64),signs=cp.asarray(signs),z=cp.asarray(z),rows=local.shape[0],kernel=kernel)
                stored+=entry['ids'].nbytes+entry['signs'].nbytes+entry['z'].nbytes;self.regions.append(entry)
        self.report=dict(matrix_free_in_thickness=True,full_3d_stiffness_stored=False,regions=len(self.regions),planar_operator_sets=len(cache),stored_bytes=stored,setup_s=time.perf_counter()-tick,quadrature=plate.host_tensor.quadrature)
    def apply(self,x,y):
        y.fill(0.)
        for r in self.regions:
            r['kernel'](((r['rows']+7)//8,),(256,),(*r['arrays'],r['ids'],r['signs'],r['z'],x,y,np.int32(r['rows'])))
    def bind_stream(self,s):pass
    def close(self):self.closed=True


class CompactElectrical:
    def __init__(self,plate,*,native=True,budget_bytes=None):
        import cupy as cp
        self.cp=cp;self.closed=False;self.count=len(plate.maps);self.ne=len(plate.inside)
        ids=np.union1d(plate.bi.nonzero()[0],plate.g.nonzero()[0]);self.ids=cp.asarray(ids,dtype=cp.int64);self.n=len(ids)
        B=plate.bi[ids];g=plate.g[ids][:,plate.receivers]
        self.B=SparseAction(B);self.BT=SparseAction(B.T);self.g=SparseAction(g);self.gT=SparseAction(g.T)
        self.electric=BudgetedSeparatedDielectric(plate.electrical,self.count,native=native,budget_bytes=budget_bytes) if plate.electrical is not None else None
        if self.electric is None:raise ValueError('Select retained electrical reference for nonseparable dielectric')
        self.u=cp.empty((self.n,1),dtype=cp.float64,order='F');self.force=cp.empty_like(self.u);self.feedback=cp.empty_like(self.u)
        self.rhs=cp.empty((self.ne*self.count,1),dtype=cp.float64,order='F');self.eta=cp.empty_like(self.rhs)
        self.ports=cp.empty((len(plate.receivers),1),dtype=cp.float64,order='F');self.inverse_cap=cp.asarray((1/plate.cap[plate.receivers])[:,None])
        mod=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.gather=mod.get_function('gather');self.scatter=mod.get_function('scatter_add')
        self.report=dict(compact_rows=self.n,global_rows=plate.n,empty_global_rows_removed=plate.n-self.n,batched_electrical=True)
    def add(self,x,y):
        self.gather(((self.n+255)//256,),(256,),(self.ids,x,self.u,np.int32(self.n)))
        self.BT.apply(self.u,self.rhs);self.electric.apply(self.rhs.reshape(self.ne,self.count,order='F'),self.eta.reshape(self.ne,self.count,order='F'));self.B.apply(self.eta,self.force)
        if len(self.ports):
            self.gT.apply(self.u,self.ports);self.cp.multiply(self.ports,self.inverse_cap,out=self.ports);self.g.apply(self.ports,self.feedback);self.cp.add(self.force,self.feedback,out=self.force)
        self.scatter(((self.n+255)//256,),(256,),(self.ids,self.force,y,np.int32(self.n)))
    def bind_stream(self,s):self.electric.bind_stream(s)
    def close(self):
        if not self.closed:
            self.electric.close()
            for x in (self.B,self.BT,self.g,self.gT):x.close()
            self.closed=True


class AcceleratedPlate:
    def __init__(self,plate,*,compact=True,shared_mass=True,tensor=True,native=True,budget_bytes=None,mass_backend=None,mass_halo=3,mass_target=32,mass_storage='float64',mass_cache=None):
        import cupy as cp
        from .gpu_defect_complete import DeviceCompletePlate
        tick=time.perf_counter();self.cp=cp;self.native=native;self.n=plate.n;self.closed=False;self.children=[];self.options=dict(compact=compact,shared_mass=shared_mass,tensor=tensor,mass_backend=mass_backend,mass_halo=mass_halo,mass_target=mass_target,mass_storage=mass_storage)
        try:
            if tensor=='packed':
                from .defect_packed_tensor import PackedTensorMechanical
                self.mechanical=PackedTensorMechanical(plate)
            else:self.mechanical=TensorMechanical(plate) if tensor else SparseAction(plate.k)
            self.children.append(self.mechanical)
            if mass_backend=='local_inverse':
                from .defect_local_inverse_mass import LocalInverseSharedMass
                self.mass=LocalInverseSharedMass(plate,native=native,budget_bytes=budget_bytes,halo=mass_halo,target=mass_target,storage=mass_storage,cache=mass_cache)
            elif mass_backend=='spsv':
                from .defect_native_spsv import VectorLeafMass
                self.mass=VectorLeafMass(plate.grouped_mass,native=native,budget_bytes=budget_bytes)
            elif mass_backend=='substructured':
                from .defect_substructured_mass import SubstructuredSharedMass
                self.mass=SubstructuredSharedMass(plate,native=native,budget_bytes=budget_bytes,target=mass_target)
            elif mass_backend is None:self.mass=SharedCartesianMass(plate,native=native,budget_bytes=budget_bytes) if shared_mass else BudgetedLeafMass(plate.grouped_mass,native=native,budget_bytes=budget_bytes)
            else:raise ValueError('Unknown mass backend; no implicit fallback')
            self.children.append(self.mass)
            if compact:self.electrical=CompactElectrical(plate,native=native,budget_bytes=budget_bytes);self.children.append(self.electrical)
            else:
                # Keep the original coupling arithmetic as the independent
                # comparator, without uploading a second mechanical matrix.
                view=type('ElectricalReference',(),{})();view.__dict__.update(plate.__dict__);view.k=sparse.csr_matrix(plate.k.shape)
                self.electrical=DeviceCompletePlate(view,native=native,budget_bytes=budget_bytes);self.children.append(self.electrical)
            self.force=cp.empty((self.n,1),dtype=cp.float64,order='F');self.feedback=cp.empty_like(self.force)
            self.report=dict(options=self.options,mechanical=self.mechanical.report if hasattr(self.mechanical,'report') else dict(csr_bytes=self.mechanical.bytes),mass=self.mass.report,electrical=self.electrical.report,setup_s=time.perf_counter()-tick,no_implicit_fallback=True,fp64=True)
        except BaseException:self.close();raise
    def stiffness(self,x,y):
        self.mechanical.apply(x,y)
        if self.options['compact']:self.electrical.add(x,y)
        else:self.electrical.stiffness(x,self.feedback);self.cp.add(y,self.feedback,out=y)
    def apply(self,x,y):self.stiffness(x,self.force);self.mass.apply(self.force,y)
    def bind_stream(self,s):
        for child in self.children:child.bind_stream(s)
    def close(self):
        if not self.closed:
            for child in self.children:child.close()
            self.closed=True


class EquivalentUniformLF2:
    """Original uniform LF2 expression, fused; no new integration algorithm."""
    def __init__(self,plate,partition,force,*,native=True,budget_bytes=None,ratio=1,reference_operator=False,**options):
        import cupy as cp
        if ratio!=1:raise ValueError('Select original mass-compatible reference for LTS; no silent substitution')
        self.plate=plate;self.partition=partition;self.physical_force=np.asarray(force).copy();self.closed=False;self.projector=None
        if reference_operator:
            from .gpu_defect_complete import DeviceCompletePlate
            self.owner=DeviceCompletePlate(plate,native=native,budget_bytes=budget_bytes)
        else:self.owner=AcceleratedPlate(plate,native=native,budget_bytes=budget_bytes,**options)
        self.cp=cp;self.n=plate.n
        self.drive=cp.asarray(plate.grouped_mass.solve(force)[:,None],order='F');self.acceleration=cp.empty_like(self.drive);self.work=[self.acceleration]
        m=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.result=m.get_function('recurrence');self.update=m.get_function('advance')
        self.subtract=cp.ElementwiseKernel('float64 a,float64 drive,raw float64 sample','float64 y','y=a-drive*sample[0];','accelerated_lf2_source64')
    def apply(self,old,u,out,H,ratio,samples):
        if ratio!=1:raise ValueError('Uniform reference only')
        self.owner.apply(u,self.acceleration);self.result(((self.n+255)//256,),(256,),(old,u,self.acceleration,self.drive,samples,out,np.float64(H*H),np.int32(self.n)))
    def advance(self,old,u,H,samples):
        self.owner.apply(u,self.acceleration);self.update(((self.n+255)//256,),(256,),(old,u,self.acceleration,self.drive,samples,np.float64(H*H),np.int32(self.n)))
    def bind_stream(self,s):self.owner.bind_stream(s)
    def close(self):
        if not self.closed:self.owner.close();self.closed=True
