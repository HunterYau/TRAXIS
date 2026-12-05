"""Separate FSAI / fixed Chebyshev consistent-mass inverse.

G is a lower factored approximate inverse (Kolotilina--Yeremin construction).
We solve C z = G b with C=G A G.T, returning G.T z. Fixed iterations preserve
linearity and symmetric positive inverse action. The original FP64 physical
matrix is retained. No mass lumping, state-dependent stopping or warm start.
"""
import math,time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve
from .defect_accelerated_gpu import MultiRHSLeafMass,SharedCartesianMass
from .defect_substructured_mass import DenseSmallFactor

def factorized_inverse(A,*,power=1,tolerance=1e-14,max_pattern=512):
    import psutil
    if power not in (1,2,3):raise ValueError('Explicit bounded graph powers 1..3')
    start=time.perf_counter();scale=1/np.sqrt(A.diagonal());S=(sparse.diags(scale)@A@sparse.diags(scale)).tocsr();S.eliminate_zeros();S.sort_indices();n=S.shape[0]
    if n>500000:raise MemoryError('Component/research factor cap; no unqualified production allocation')
    rows=[];columns=[];values=[];largest=0;last=start
    for i in range(n):
        ids=np.array([i],int)
        for _ in range(power):ids=np.union1d(ids,np.unique(S[ids].indices))
        ids=ids[ids<=i]
        if len(ids)>max_pattern:raise MemoryError('FSAI row pattern exceeds bounded local solve')
        e=np.zeros(len(ids));e[-1]=1.;w=cho_solve(cho_factor(S[ids][:,ids].toarray(),lower=True),e)
        if w[-1]<=0:raise ArithmeticError('FSAI nonpositive scaling')
        rows.extend([i]*len(ids));columns.extend(ids);values.extend(w/np.sqrt(w[-1]));largest=max(largest,len(ids))
        if len(values)*96>.3*psutil.virtual_memory().available:raise MemoryError('FSAI construction exceeds available host headroom')
        now=time.perf_counter()
        if n>20000 and now-last>5:print('FSAI construction',i+1,'/',n,'ETA s',round((n-i-1)*(now-start)/(i+1),1),flush=True);last=now
    G=sparse.coo_matrix((values,(rows,columns)),shape=S.shape).tocsr();del rows,columns,values;GT=G.T.tocsr();q=0.;diagonal_error=0.
    # No global B=G.T G or dense transformed operator is stored.
    for first in range(0,n,256):
        end=min(first+256,n);C=(G[first:end]@S)@GT;diag=np.asarray(C[np.arange(end-first),np.arange(first,end)]).ravel();diagonal_error=max(diagonal_error,float(abs(diag-1).max()))
        R=C-sparse.coo_matrix((np.ones(end-first),(np.arange(end-first),np.arange(first,end))),shape=(end-first,n));q=max(q,float(np.asarray(abs(R).sum(axis=1)).max()))
    q=q*(1+1e-10)+1e-12
    if not 0<q<1:raise ArithmeticError(f'FSAI positive spectral enclosure unresolved: ||C-I||inf={q}; no approximate fallback')
    lo,hi=1-q,1+q;condition=hi/lo;r=(math.sqrt(condition)-1)/(math.sqrt(condition)+1);degree=max(1,int(math.ceil(math.log(tolerance/2)/math.log(r))))
    if degree>128:raise ArithmeticError('FSAI fixed polynomial exceeds bounded workload')
    return S,G,GT,scale,dict(n=n,power=power,factor_nnz=G.nnz,physical_mass_nnz=S.nnz,maximum_row_pattern=largest,transformed_identity_infinity_bound=q,lower=lo,upper=hi,degree=degree,analytic_inverse_energy_error_upper=2*r**degree/(1+r**(2*degree)),diagonal_normalization_error=diagonal_error,preprocessing_s=time.perf_counter()-start,original_consistent_mass_preserved=True,numerical_certificate_not_interval_arithmetic=True)

class FactoredMassFactor:
    def __init__(self,A,nrhs,*,power=1):
        import cupy as cp
        from .gpu_sparse_pzt_core import KERNEL
        self.cp=cp;self.n=A.shape[0];self.nrhs=nrhs;self.closed=False
        S,G,GT,scale,self.report=factorized_inverse(A,power=power);forecast=12*(S.nnz+G.nnz+GT.nnz)+self.n*nrhs*8*12
        if forecast>.55*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('FSAI factor exceeds actual GPU headroom')
        self.arrays=[]
        for a in (S,G,GT):
            if a.nnz>np.iinfo(np.int32).max:raise MemoryError('FSAI CSR index overflow')
            self.arrays.append(tuple(cp.asarray(v,dtype=t) for v,t in ((a.indptr,cp.int32),(a.indices,cp.int32),(a.data,cp.float64))))
        self.scale=cp.asarray(scale);self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs)
        self.b=cp.empty_like(self.rhs);self.c=cp.empty_like(self.rhs);self.work=[cp.empty_like(self.rhs) for _ in range(3)];self.tmp=cp.empty_like(self.rhs);self.tmp2=cp.empty_like(self.rhs);self.cx=cp.empty_like(self.rhs)
        self.multiply_kernel=cp.RawModule(code=f'#define BATCHES {nrhs}\n'+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply')
        self.scale_kernel=cp.RawKernel('''extern "C" __global__ void scale_rows(const double* x,const double* d,double* y,int n,int k){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*k)y[i]=x[i]*d[i%n];}''','scale_rows',options=('--std=c++11','--fmad=false'))
        self.initialize=cp.ElementwiseKernel('float64 b,float64 invd','float64 x,float64 old','x=b*invd;old=0.;','fsai_initialize64')
        self.advance=cp.ElementwiseKernel('float64 b,float64 cx,float64 x,float64 old,float64 a,float64 beta','float64 y','y=(x+a*(b-cx))+beta*(x-old);','fsai_chebyshev64')
        d=(self.report['upper']+self.report['lower'])/2;c=(self.report['upper']-self.report['lower'])/2;rho=c/d;self.coefficients=[];self.invd=1/d
        for _ in range(1,self.report['degree']):next_rho=1/(2*d/c-rho);self.coefficients.append((2*next_rho/c,next_rho*rho));rho=next_rho
    def multiply(self,j,x,y):self.multiply_kernel(((self.n+7)//8,),(256,),(*self.arrays[j],x,y,np.int32(self.n),np.int32(self.n)))
    def solve(self):
        grid=((self.n*self.nrhs+255)//256,);args=(np.int32(self.n),np.int32(self.nrhs));self.scale_kernel(grid,(256,),(self.rhs,self.scale,self.b,*args));self.multiply(1,self.b,self.c);x,old,out=self.work;self.initialize(self.c,self.invd,x,old)
        for alpha,beta in self.coefficients:
            self.multiply(2,x,self.tmp);self.multiply(0,self.tmp,self.tmp2);self.multiply(1,self.tmp2,self.cx);self.advance(self.c,self.cx,x,old,alpha,beta,out);old,x,out=x,out,old
        self.multiply(2,x,self.tmp);self.scale_kernel(grid,(256,),(self.tmp,self.scale,self.result,*args));return self.result
    def bind_stream(self,s):pass
    def close(self):self.closed=True
    def bytes(self):return sum(x.nbytes for a in self.arrays for x in a)+sum(x.nbytes for x in [self.scale,self.rhs,self.result,self.b,self.c,*self.work,self.tmp,self.tmp2,self.cx])

class FactoredLeafMass(MultiRHSLeafMass):
    def initial_forecast(self,leaf,nrhs):return leaf.n*nrhs*8*12
    def __init__(self,leaf,nrhs,*,power=1,**kwargs):
        self.equations={id(leaf.factor):(leaf.matrix,False)};self.equations.update({id(p.factor):(p.a,True) for p in leaf.reference.parts});self.power=power;self.inverse_cache={};super().__init__(leaf,nrhs,**kwargs);self.report['inner_factors']=[f.report for f in self.factors]
    def _factor(self,reference,nrhs):
        A,planar=self.equations[id(reference)]
        if planar and A.shape[0]<=2048:
            import hashlib
            a=A.tocsr();key=hashlib.sha256(a.indptr.tobytes()+a.indices.tobytes()+a.data.tobytes()).hexdigest();f=DenseSmallFactor(A,nrhs,self.inverse_cache.get(key));self.inverse_cache[key]=f.inverse
        else:f=FactoredMassFactor(A,nrhs,power=self.power)
        self.factors.append(f);return f

class FactoredSharedMass(SharedCartesianMass):
    def __init__(self,plate,*,native=True,budget_bytes=None,power=1):
        super().__init__(plate,native=native,budget_bytes=budget_bytes,leaf_factory=lambda leaf,nrhs,**kw:FactoredLeafMass(leaf,nrhs,power=power,**kw));self.report.update(factorized_consistent_mass=True,inner=self.owner.report)
