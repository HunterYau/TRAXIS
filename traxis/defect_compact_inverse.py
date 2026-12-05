"""Certified sparsification of the INVERSE preconditioner, not physical M.

Separate from every previous solver. Symmetric coefficient dropping is followed
by a fresh ||I-BS||_inf enclosure. Fixed Richardson/Chebyshev polynomials retain
linearity, symmetry and a requested inverse-energy accuracy. All values FP64.
"""
import hashlib,json,math,time,os
from pathlib import Path
import numpy as np
from scipy import sparse
from .defect_local_inverse_mass import local_inverse,LocalInverseFactor
from .defect_accelerated_gpu import MultiRHSLeafMass,SharedCartesianMass
from .defect_substructured_mass import scalar_coordinates,DenseSmallFactor

def certificate(S,B,*,block=256):
    """Independent numerical spectral enclosure; not interval arithmetic."""
    n=S.shape[0];q=0.
    for start in range(0,n,block):
        end=min(start+block,n);r=-(B[start:end]@S)+sparse.coo_matrix((np.ones(end-start),(np.arange(end-start),np.arange(start,end))),shape=(end-start,n))
        q=max(q,float(np.asarray(abs(r).sum(axis=1)).max()))
    return q*(1+1e-10)+1e-12

def polynomial(q,tolerance,method):
    if not 0<q<.8 or not 1e-14<=tolerance<=1e-8:raise ValueError('Positive useful certificate and explicit qualified tolerance required')
    if method=='richardson':
        k=max(1,int(math.ceil(math.log(tolerance)/math.log(q))));error=q**k
    elif method=='chebyshev':
        r=q/(1+math.sqrt(1-q*q));k=max(1,int(math.ceil(math.log(tolerance/2)/math.log(r))));error=2*r**k/(1+r**(2*k))
    else:raise ValueError('Fixed Richardson or Chebyshev inverse polynomial required')
    if k>64:raise ArithmeticError('Excessive certified inverse work; use retained fallback explicitly')
    return k,error

def sparsify(S,B,drop,tolerance=1e-10,method='richardson'):
    if not 0<=drop<=.1:raise ValueError('Bounded explicit inverse coefficient threshold required')
    tick=time.perf_counter();B=B.tocsr(copy=True);B.sum_duplicates();B.sort_indices();original=B.nnz;diag=B.diagonal()
    if np.any(diag<=0):raise ArithmeticError('Nonpositive inverse-preconditioner diagonal')
    rows=np.repeat(np.arange(B.shape[0]),np.diff(B.indptr));keep=(abs(B.data)>=drop*np.sqrt(diag[rows]*diag[B.indices]))|(rows==B.indices);B.data[~keep]=0.;B.eliminate_zeros()
    delta=B-B.T
    if delta.nnz and abs(delta.data).max()>1e-14:raise ArithmeticError('Sparsification lost symmetry')
    q=certificate(S,B)
    if not 0<q<.8:raise ArithmeticError(f'Sparsified inverse lacks useful SPD enclosure: q={q}; physical matrix never altered')
    k,error=polynomial(q,tolerance,method)
    return B,dict(n=S.shape[0],original_inverse_nnz=original,inverse_nnz=B.nnz,physical_mass_nnz=S.nnz,drop=drop,method=method,tolerance=tolerance,contraction_infinity_upper=q,fixed_applications=k,analytic_relative_energy_error_upper=error,preprocessing_s=time.perf_counter()-tick,physical_mass_unchanged=True,FP64=True,symmetric_positive=True,numerical_certificate_not_interval_arithmetic=True)

def prepare(A,xy,*,drop=.001,tolerance=1e-10,method='richardson',source_cache=None,cache=None):
    tick=time.perf_counter();S,B,d,source=local_inverse(A,xy,halo=4,target=16,storage='float64',cache=source_cache)
    key=hashlib.sha256(Path(__file__).read_bytes()+repr((drop,tolerance,method,S.shape)).encode())
    for v in (S.indptr,S.indices,S.data,B.indptr,B.indices,B.data):key.update(np.ascontiguousarray(v).view(np.uint8))
    stem=Path(cache)/key.hexdigest() if cache is not None else None
    if stem is not None and stem.with_suffix('.json').exists():
        meta=json.loads(stem.with_suffix('.json').read_bytes());path=stem.with_suffix('.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256'] or hashlib.sha256(json.dumps(meta['report'],sort_keys=True).encode()).hexdigest()!=meta['report_sha256']:raise ValueError('Compressed inverse cache/certificate checksum mismatch')
        with np.load(path,allow_pickle=False) as z:compressed=sparse.csr_matrix((z['data'],z['indices'],z['indptr']),shape=S.shape)
        return S,compressed,d,dict(meta['report'],cache_reused=True,cache_read_s=time.perf_counter()-tick)
    B,r=sparsify(S,B,drop,tolerance,method);r.update(source_inverse=source,cache_reused=False,total_preparation_s=time.perf_counter()-tick)
    if stem is not None:
        stem.parent.mkdir(parents=True,exist_ok=True);temp=stem.with_suffix('.tmp.npz');np.savez(temp,data=B.data,indices=B.indices,indptr=B.indptr);os.replace(temp,stem.with_suffix('.npz'));meta=dict(report=r,sha256=hashlib.sha256(stem.with_suffix('.npz').read_bytes()).hexdigest(),report_sha256=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest());temp=stem.with_suffix('.tmp.json');temp.write_text(json.dumps(meta));os.replace(temp,stem.with_suffix('.json'))
    return S,B,d,r

class CompactInverseFactor(LocalInverseFactor):
    """Same fixed-buffer interface, a much smaller certified inverse stencil."""
    def __init__(self,A,xy,nrhs,*,drop=.001,tolerance=1e-10,method='richardson',source_cache=None,cache=None):
        import cupy as cp
        from .gpu_sparse_pzt_core import KERNEL
        self.cp=cp;self.n=A.shape[0];self.nrhs=nrhs;self.closed=False
        S,B,scale,self.report=prepare(A,xy,drop=drop,tolerance=tolerance,method=method,source_cache=source_cache,cache=cache)
        forecast=12*(S.nnz+B.nnz)+self.n*nrhs*8*10
        if forecast>.55*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Actual local GPU headroom insufficient')
        self.scale=cp.asarray(scale);self.arrays=[]
        for a in (S,B):
            if a.nnz>np.iinfo(np.int32).max:raise MemoryError('Compressed inverse CSR index overflow')
            self.arrays.append((tuple(cp.asarray(v,dtype=t) for v,t in ((a.indptr,cp.int32),(a.indices,cp.int32),(a.data,cp.float64))),a.shape))
        kernel=cp.RawModule(code=f'#define BATCHES {nrhs}\n'+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply');self.kernels=[kernel,kernel]
        self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs);self.b=cp.empty_like(self.rhs);self.x=cp.empty_like(self.rhs);self.residual=cp.empty_like(self.rhs);self.delta=cp.empty_like(self.rhs)
        self.scaling=cp.RawKernel('''extern "C" __global__ void scale_fixed(const double* x,const double* s,double* y,int n,int count){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*count)y[i]=x[i]*s[i%n];}''','scale_fixed',options=('--std=c++11','--fmad=false'))
        self.method=method;self.old=cp.empty_like(self.rhs);self.tmp=cp.empty_like(self.rhs);self.coefficients=[]
        self.cheb_update=cp.ElementwiseKernel('float64 x,float64 old,float64 delta,float64 a,float64 beta','float64 y','y=(x+a*delta)+beta*(x-old);','compact_inverse_cheb64')
        q=self.report['contraction_infinity_upper'];rho=q
        for _ in range(1,self.report['fixed_applications']):
            nxt=1/(2/q-rho);self.coefficients.append((2*nxt/q,nxt*rho));rho=nxt
    def solve(self):
        if self.method=='richardson':return super().solve()
        args=(np.int32(self.n),np.int32(self.nrhs));grid=((self.n*self.nrhs+255)//256,);self.scaling(grid,(256,),(self.rhs,self.scale,self.b,*args));self.multiply(1,self.b,self.x);self.old.fill(0.);x,old,tmp=self.x,self.old,self.tmp
        for alpha,beta in self.coefficients:
            self.multiply(0,x,self.residual);self.cp.subtract(self.b,self.residual,out=self.residual);self.multiply(1,self.residual,self.delta);self.cheb_update(x,old,self.delta,alpha,beta,tmp);old,x,tmp=x,tmp,old
        self.scaling(grid,(256,),(x,self.scale,self.result,*args));return self.result
    def bytes(self):return super().bytes()+self.old.nbytes+self.tmp.nbytes

class CompactInverseLeaf(MultiRHSLeafMass):
    def initial_forecast(self,leaf,nrhs):return leaf.n*nrhs*8*12
    def __init__(self,leaf,nrhs,plate,*,drop=.001,tolerance=1e-10,method='richardson',source_cache=None,cache=None,**kwargs):
        coords=scalar_coordinates(plate);self.equations={id(leaf.factor):(leaf.matrix,coords[leaf.reference.retained[leaf.core]],False)}
        for p in leaf.reference.parts:self.equations[id(p.factor)]=(p.a,coords[p.ids[:,0]],True)
        self.inverse_cache={};self.settings=dict(drop=drop,tolerance=tolerance,method=method,source_cache=source_cache,cache=cache);super().__init__(leaf,nrhs,**kwargs);self.report.update(inner_factors=[f.report for f in self.factors],compact_inverse_stencil=True)
    def _factor(self,reference,nrhs):
        A,xy,planar=self.equations[id(reference)]
        if planar and A.shape[0]<=2048:
            a=A.tocsr();key=hashlib.sha256(a.indptr.tobytes()+a.indices.tobytes()+a.data.tobytes()).hexdigest();f=DenseSmallFactor(A,nrhs,self.inverse_cache.get(key));self.inverse_cache[key]=f.inverse
        else:f=CompactInverseFactor(A,xy,nrhs,**self.settings)
        self.factors.append(f);return f

class CompactInverseMass(SharedCartesianMass):
    def __init__(self,plate,*,native=True,budget_bytes=None,**settings):
        super().__init__(plate,native=native,budget_bytes=budget_bytes,leaf_factory=lambda leaf,nrhs,**kw:CompactInverseLeaf(leaf,nrhs,plate,**settings,**kw));bound=max((f.report.get('analytic_relative_energy_error_upper',0.) for f in self.owner.factors),default=0.);self.report.update(compact_inverse_stencil=True,inverse_energy_error_bound=bound,inner_factors=[f.report for f in self.owner.factors],factor_bytes=sum(f.bytes() for f in self.owner.factors))
