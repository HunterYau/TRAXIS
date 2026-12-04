"""FP64 symmetric local inverse plus certified fixed residual corrections.

This solves the ORIGINAL consistent mass to a strict tolerance; it is not
mass lumping. B is symmetrized. q=||I-BA||_inf<1 proves B positive definite
and bounds the eigenvalues of the error operator. Fixed corrections preserve
linearity and symmetry. All FP64 residuals use the original matrix. Local
tests must additionally quantify finite-precision errors and transient drift.
"""
import math,time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve
from .defect_accelerated_gpu import MultiRHSLeafMass,SharedCartesianMass
from .defect_substructured_mass import scalar_coordinates,DenseSmallFactor


def local_inverse(A,xy,*,target=64,halo=3,max_patch=1536,tolerance=1e-14,storage='float64',cache=None):
    import psutil
    tick=time.perf_counter();scale=1/np.sqrt(A.diagonal());A=(sparse.diags(scale)@A@sparse.diags(scale)).tocsr();A.eliminate_zeros();n=A.shape[0]
    import hashlib,json,os
    from pathlib import Path
    key=hashlib.sha256(Path(__file__).read_bytes()+repr((target,halo,max_patch,tolerance,storage,A.shape)).encode())
    for a in (A.indptr,A.indices,A.data,np.asarray(xy)):key.update(np.ascontiguousarray(a).view(np.uint8))
    stem=Path(cache)/key.hexdigest() if cache is not None else None
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda:f.read(8*2**20),b''):h.update(block)
        return h.hexdigest()
    if stem is not None and stem.with_suffix('.json').exists():
        meta=json.loads(stem.with_suffix('.json').read_bytes());archive=stem.with_suffix('.npz')
        if meta['sha256']!=digest(archive):raise ValueError('Cached inverse checksum mismatch; preserve cache for investigation')
        if meta['report_sha256']!=hashlib.sha256(json.dumps(meta['report'],sort_keys=True).encode()).hexdigest():raise ValueError('Cached inverse certificate checksum mismatch')
        with np.load(archive,allow_pickle=False) as z:B=sparse.csr_matrix((z['data'],z['indices'],z['indptr']),shape=A.shape)
        return A,B,scale,dict(meta['report'],cache_reused=True,cache_read_s=time.perf_counter()-tick)
    span=np.ptp(xy[:,:2],axis=0);width=np.sqrt(max(np.prod(span),1e-20)*target/n)
    bins=np.floor((xy[:,:2]-xy[:,:2].min(axis=0))/max(width,1e-12)).astype(np.int64);_,labels=np.unique(bins,axis=0,return_inverse=True)
    order=np.argsort(labels,kind='stable');pending=list(np.split(order,np.flatnonzero(np.diff(labels[order]))+1));groups=[]
    while pending:
        ids=pending.pop()
        if len(ids)<=target:groups.append(ids);continue
        axis=int(np.argmax(np.ptp(xy[ids],axis=0)));order=ids[np.argsort(xy[ids,axis],kind='stable')];cut=len(order)//2
        pending.extend((order[:cut],order[cut:]))
    indptr=np.zeros(n+1,np.int64);entries=[None]*n;peak=0;nnz=0
    completed=0;last_progress=time.perf_counter()
    for inside in groups:
        patch=inside
        for _ in range(halo):patch=np.union1d(patch,np.unique(A[patch].indices))
        if len(patch)>max_patch:raise MemoryError('Local inverse patch exceeds bounded preprocessing contract')
        peak=max(peak,len(patch));R=np.zeros((len(patch),len(inside)));R[np.searchsorted(patch,inside),np.arange(len(inside))]=1.
        factor=cho_factor(A[patch][:,patch].toarray(),lower=True);values=cho_solve(factor,R).T
        for ids,row in zip(inside,values):entries[ids]=(patch.copy(),row.copy());indptr[ids+1]=len(patch);nnz+=len(patch)
        if nnz*24>min(.3*psutil.virtual_memory().available,8*2**30):raise MemoryError('Local inverse exceeds actual host assembly headroom')
        completed+=len(inside);now=time.perf_counter()
        if n>20000 and now-last_progress>5:
            print('MASS INVERSE construction',completed,'/',n,f'{100*completed/n:.1f}%',f'stopwatch {now-tick:.1f}s ETA {(n-completed)*(now-tick)/completed:.1f}s',flush=True);last_progress=now
    np.cumsum(indptr,out=indptr)
    B=sparse.csr_matrix((np.concatenate([p[1] for p in entries]),np.concatenate([p[0] for p in entries]),indptr),shape=A.shape);B=((B+B.T)*.5).tocsr();del entries
    if storage not in ('float64','float32','float16'):raise ValueError('Explicit supported preconditioner storage required')
    # Bound the ACTUAL stored coefficients after rounding, not the FP64
    # precursor. Physical A, state, residuals and accumulations remain FP64.
    B.data=B.data.astype(storage).astype(np.float64)
    q=0.
    for first in range(0,n,512):
        end=min(first+512,n);R=-(B[first:end]@A);R=R+sparse.coo_matrix((np.ones(end-first),(np.arange(end-first),np.arange(first,end))),shape=(end-first,n)).tocsr()
        q=max(q,float(np.asarray(abs(R).sum(axis=1)).max()))
        now=time.perf_counter()
        if n>20000 and now-last_progress>5:print('MASS INVERSE contraction certificate',end,'/',n,f'{100*end/n:.1f}%',f'stopwatch {now-tick:.1f}s',flush=True);last_progress=now
    q=q*(1+1e-10)+1e-12
    if not 0<q<.8:raise ArithmeticError(f'Local inverse does not have a useful contraction certificate: {q}')
    steps=max(1,int(math.ceil(math.log(tolerance)/math.log(q))))
    if steps>24:raise ArithmeticError('Too many fixed corrections; choose a stronger local inverse or exact LU')
    report=dict(n=n,halo=halo,target=target,maximum_patch=peak,approximate_inverse_nnz=B.nnz,contraction_infinity_upper=q,
        fixed_applications=steps,analytic_relative_energy_error_upper=q**steps,preprocessing_s=time.perf_counter()-tick,
        symmetric_positive=True,preconditioner_storage=storage,physical_matrix_precision='FP64',state_and_accumulation_precision='FP64',full_consistent_mass_preserved=True,numerical_certificate_not_interval_arithmetic=True,cache_reused=False)
    if stem is not None:
        stem.parent.mkdir(parents=True,exist_ok=True);temp=stem.with_suffix('.tmp.npz');np.savez(temp,data=B.data,indices=B.indices,indptr=B.indptr);os.replace(temp,stem.with_suffix('.npz'))
        meta=dict(sha256=digest(stem.with_suffix('.npz')),report=report,report_sha256=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest());temp=stem.with_suffix('.tmp.json');temp.write_text(json.dumps(meta));os.replace(temp,stem.with_suffix('.json'))
    return A,B,scale,report


class LocalInverseFactor:
    def __init__(self,A,xy,nrhs,*,halo=3,target=64,storage='float64',cache=None):
        import cupy as cp
        from .gpu_sparse_pzt_core import KERNEL
        self.cp=cp;self.n=A.shape[0];self.nrhs=nrhs;self.closed=False
        A,B,scale,self.report=local_inverse(A,xy,halo=halo,target=target,storage=storage,cache=cache);self.scale=cp.asarray(scale);self.arrays=[]
        if max(A.nnz,B.nnz)>np.iinfo(np.int32).max:raise MemoryError('Certified inverse CSR index overflow')
        forecast=12*A.nnz+(np.dtype(storage).itemsize+4)*B.nnz+self.n*nrhs*8*8
        if forecast>.55*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Actual GPU headroom insufficient for certified inverse')
        for a,value_type in ((A,cp.float64),(B,cp.dtype(storage))):self.arrays.append((tuple(cp.asarray(v,dtype=t) for v,t in ((a.indptr,cp.int32),(a.indices,cp.int32),(a.data,value_type))),a.shape))
        prefix=f'#define BATCHES {nrhs}\n'
        self.kernels=[cp.RawModule(code=prefix+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply')]
        if storage=='float16':bcode='#include <cuda_fp16.h>\n'+KERNEL.replace('const double* val','const half* val').replace('double v=val[j];','double v=(double)__half2float(val[j]);')
        elif storage=='float32':bcode=KERNEL.replace('const double* val','const float* val')
        else:bcode=KERNEL
        self.kernels.append(cp.RawModule(code=prefix+bcode,options=('--std=c++11','--fmad=false')).get_function('multiply'))
        self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs);self.b=cp.empty_like(self.rhs);self.x=cp.empty_like(self.rhs);self.residual=cp.empty_like(self.rhs);self.delta=cp.empty_like(self.rhs)
        self.scaling=cp.RawKernel('''extern "C" __global__ void scale_fixed(const double* x,const double* s,double* y,int n,int count){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*count)y[i]=x[i]*s[i%n];}''','scale_fixed',options=('--std=c++11','--fmad=false'))
    def multiply(self,index,x,y):
        a,shape=self.arrays[index];self.kernels[index](((self.n+7)//8,),(256,),(*a,x,y,np.int32(self.n),np.int32(self.n)))
    def solve(self):
        args=(np.int32(self.n),np.int32(self.nrhs));grid=((self.n*self.nrhs+255)//256,)
        self.scaling(grid,(256,),(self.rhs,self.scale,self.b,*args));self.multiply(1,self.b,self.x)
        for _ in range(1,self.report['fixed_applications']):
            self.multiply(0,self.x,self.residual);self.cp.subtract(self.b,self.residual,out=self.residual);self.multiply(1,self.residual,self.delta);self.cp.add(self.x,self.delta,out=self.x)
        self.scaling(grid,(256,),(self.x,self.scale,self.result,*args));return self.result
    def bind_stream(self,s):pass
    def close(self):self.closed=True
    def bytes(self):return sum(v.nbytes for a,_ in self.arrays for v in a)+sum(a.nbytes for a in (self.scale,self.rhs,self.result,self.b,self.x,self.residual,self.delta))


class LocalInverseLeafMass(MultiRHSLeafMass):
    def initial_forecast(self,leaf,nrhs):
        # Original LU factors are retained on the CPU, never uploaded here.
        # Each actual replacement factor checks free VRAM before allocation;
        # the study additionally checks its complete prepared forecast.
        return leaf.n*nrhs*8*12
    def __init__(self,leaf,nrhs,plate,*,halo=3,target=64,storage='float64',cache=None,**kwargs):
        coords=scalar_coordinates(plate);self.equations={id(leaf.factor):(leaf.matrix,coords[leaf.reference.retained[leaf.core]],False)}
        for p in leaf.reference.parts:self.equations[id(p.factor)]=(p.a,coords[p.ids[:,0]],True)
        self.halo=halo;self.target=target;self.storage=storage;self.cache=cache;self.inverse_cache={};super().__init__(leaf,nrhs,**kwargs)
        self.report.update(inner_factors=[f.report for f in self.factors],FP64_residual_correction=True,original_LU_preserved=True)
    def _factor(self,reference,nrhs):
        A,xy,planar=self.equations[id(reference)]
        if planar and A.shape[0]<=2048:
            import hashlib
            a=A.tocsr();key=hashlib.sha256(a.indptr.tobytes()+a.indices.tobytes()+a.data.tobytes()).hexdigest();f=DenseSmallFactor(A,nrhs,self.inverse_cache.get(key));self.inverse_cache[key]=f.inverse
        else:f=LocalInverseFactor(A,xy,nrhs,halo=self.halo,target=self.target,storage=self.storage,cache=self.cache)
        self.factors.append(f);return f


class LocalInverseSharedMass(SharedCartesianMass):
    def __init__(self,plate,*,native=True,budget_bytes=None,halo=3,target=64,storage='float64',cache=None):
        super().__init__(plate,native=native,budget_bytes=budget_bytes,leaf_factory=lambda leaf,nrhs,**kw:LocalInverseLeafMass(leaf,nrhs,plate,halo=halo,target=target,storage=storage,cache=cache,**kw))
        self.report.update(local_inverse=self.owner.report,factor_bytes=sum(f.bytes() for f in self.owner.factors),additional_error_target=1e-14,exact_consistent_mass_model=True,inverse_uses_fixed_FP64_residual_corrections=True)
