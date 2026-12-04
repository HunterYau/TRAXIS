"""Fixed linear FP64 polynomial solves inside the unchanged leaf mass inverse.

The full consistent matrices are retained. Element energy enclosures bound
the spectrum, including the retained Schur complement by Schur monotonicity.
No residual-dependent iteration count or warm start is used: broadband
linearity, self-adjointness and repeatability remain explicit contracts.
Original exact sparse LU remains separately selectable as the oracle.
"""
import time,math
import numpy as np
from scipy import sparse
from .defect_accelerated_gpu import MultiRHSLeafMass,SharedCartesianMass


def planar_mass_enclosure(op):
    from .recess_hex import lagrange_values
    x,w=np.polynomial.legendre.leggauss(op.quadrature);n,d=lagrange_values(2,x)
    N=np.einsum('ai,bj->abij',n,n).reshape(-1,9)
    G=np.stack([np.einsum('ai,bj->abij',d,n),np.einsum('ai,bj->abij',n,d)],axis=2).reshape(-1,2,9)
    weights=np.outer(w,w).ravel();lo=float('inf');hi=0.;count=0
    # Identical lower/upper footprints need only one actual planar cell check.
    xyz=op.mesh.points_m;faces=op.mesh.hexahedra.reshape(-1,9,3)[:,:,0]
    _,plane=np.unique(xyz[:,:2],axis=0,return_inverse=True);_,first=np.unique(plane[faces],axis=0,return_index=True)
    for ids in faces[first]:
        J=np.einsum('qai,ij->qaj',G,xyz[ids,:2]);det=np.linalg.det(J)
        if det.min()<=0:raise ValueError('Invalid planar mass geometry')
        m=N.T@((weights*det)[:,None]*N);s=1/np.sqrt(np.diag(m));a=s[:,None]*m*s[None,:];ev=np.linalg.eigvalsh((a+a.T)/2)
        lo=min(lo,float(ev[0]));hi=max(hi,float(ev[-1]));count+=1
    return dict(lower=lo*(1-1e-10),upper=hi*(1+1e-10),elements=count,scope='Actual Gauss-Q2 planar element/diagonal eigenvalue enclosure, numerical padding 1e-10')


def mass_enclosure(plate):
    tick=time.perf_counter();rows=[planar_mass_enclosure(op) for op in (plate.host_tensor,plate.body_tensor)]
    # A one-dimensional Q2 consistent element, scaled by its own diagonal,
    # has eigenvalues .5,1.25,1.25. Assembly preserves these energy bounds.
    return dict(planar_lower=min(r['lower'] for r in rows),planar_upper=max(r['upper'] for r in rows),
        full_lower=.5*min(r['lower'] for r in rows),full_upper=1.25*max(r['upper'] for r in rows),
        parts=rows,preprocessing_s=time.perf_counter()-tick,consistent_mass_unchanged=True)


CODE=r'''
extern "C" __global__ void initialize(const double* b,const double* scale,double* x,double* previous,double invd,int n,int nrhs){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*nrhs){x[i]=b[i]*scale[i%n]*invd;previous[i]=0.;}}
extern "C" __global__ void iterate(const int* ptr,const int* col,const double* val,const double* scale,
 const double* b,const double* x,const double* old,double* y,double alpha,double beta,int n,int nrhs){
 int row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;if(row>=n)return;
 for(int k=0;k<nrhs;k++){double sum=0.;
  for(int j=ptr[row]+lane;j<ptr[row+1];j+=32)sum+=val[j]*x[col[j]+(long long)k*n];
  for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
  if(lane==0){long long i=row+(long long)k*n;double r=b[i]*scale[row]-sum;y[i]=(x[i]+alpha*r)+beta*(x[i]-old[i]);}}
}
extern "C" __global__ void finalize(const double* x,const double* scale,double* y,int n,int nrhs){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*nrhs)y[i]=x[i]*scale[i%n];}
'''


class PolynomialFactor:
    def __init__(self,A,diagonal,lower,upper,nrhs,tolerance=2e-15):
        import cupy as cp
        if not 0<lower<upper or not 0<tolerance<=1e-12:raise ValueError('Positive enclosed spectrum and strict tolerance required')
        self.cp=cp;self.n=A.shape[0];self.nrhs=nrhs;self.closed=False
        d=(upper+lower)/2;c=(upper-lower)/2;r=(math.sqrt(upper/lower)-1)/(math.sqrt(upper/lower)+1)
        self.degree=int(math.ceil(math.log(tolerance/2)/math.log(r)));self.bound=2*r**self.degree/(1+r**(2*self.degree))
        if self.degree>128:raise ValueError('Polynomial degree exceeds bounded qualification; select LU reference')
        scale=1/np.sqrt(np.asarray(diagonal));A=(sparse.diags(scale)@A@sparse.diags(scale)).tocsr();A.eliminate_zeros();A.sort_indices()
        self.arrays=[cp.asarray(v,dtype=t) for v,t in ((A.indptr,cp.int32),(A.indices,cp.int32),(A.data,cp.float64))];self.scale=cp.asarray(scale)
        self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs);self.work=[cp.empty_like(self.rhs) for _ in range(3)]
        mod=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.init=mod.get_function('initialize');self.iterate=mod.get_function('iterate');self.finish=mod.get_function('finalize')
        self.coefficients=[];rho=c/d
        for _ in range(1,self.degree):
            next_rho=1/(2*d/c-rho);self.coefficients.append((2*next_rho/c,next_rho*rho));rho=next_rho
        self.invd=1/d;self.report=dict(degree=self.degree,analytic_residual_upper=self.bound,lower=lower,upper=upper,n=self.n,nrhs=nrhs,linear_fixed_polynomial=True,fp64=True)
    def solve(self):
        n,nrhs=map(np.int32,(self.n,self.nrhs));x,old,out=self.work
        self.init(((self.n*self.nrhs+255)//256,),(256,),(self.rhs,self.scale,x,old,np.float64(self.invd),n,nrhs))
        for alpha,beta in self.coefficients:
            self.iterate(((self.n+7)//8,),(256,),(*self.arrays,self.scale,self.rhs,x,old,out,np.float64(alpha),np.float64(beta),n,nrhs));old,x,out=x,out,old
        self.finish(((self.n*self.nrhs+255)//256,),(256,),(x,self.scale,self.result,n,nrhs));return self.result
    def bind_stream(self,s):pass
    def close(self):self.closed=True
    def bytes(self):return sum(a.nbytes for a in [*self.arrays,self.scale,self.rhs,self.result,*self.work])


class PolynomialLeafMass(MultiRHSLeafMass):
    def __init__(self,leaf,nrhs,plate,enclosure,**kwargs):
        self.equations={id(leaf.factor):(leaf.matrix,plate.m.diagonal()[plate.columns[0]][leaf.reference.retained[leaf.core]],enclosure['full_lower'],enclosure['full_upper'])}
        for p in leaf.reference.parts:self.equations[id(p.factor)]=(p.a,p.a.diagonal(),enclosure['planar_lower'],enclosure['planar_upper'])
        super().__init__(leaf,nrhs,**kwargs)
        self.report.update(polynomial_factors=[f.report for f in self.factors],exact_LU_reference_preserved=True,approximate_linear_algebra=True)
    def _factor(self,reference,nrhs):
        A,D,lo,hi=self.equations[id(reference)];f=PolynomialFactor(A,D,lo,hi,nrhs);self.factors.append(f);return f


class PolynomialSharedMass(SharedCartesianMass):
    def __init__(self,plate,*,native=True,budget_bytes=None):
        # Share the existing gather/scatter construction and exact identity
        # verification; exchange only the independently verified scalar solver.
        enclosure=mass_enclosure(plate)
        super().__init__(plate,native=native,budget_bytes=budget_bytes,leaf_factory=lambda leaf,nrhs,**kw:PolynomialLeafMass(leaf,nrhs,plate,enclosure,**kw))
        self.report=dict(self.report,polynomial=self.owner.report,enclosure=enclosure,factor_bytes=sum(f.bytes() for f in self.owner.factors),mass_model='Original full consistent mass, fixed FP64 solve residual <=2e-15 analytically plus floating-point error')
