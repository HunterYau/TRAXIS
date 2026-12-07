"""All-sector local mass block diagonalization, NOT physical symmetry loss.

Both independent XY reflection characters are retained. A general RHS is
transformed into all four sectors and reconstructed. Only geometrically
invariant bounded scalar mass factors are eligible. Off-block FP64 effects
are explicitly bounded; the physical reference A is never modified.
"""
import time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve

def reflection_blocks(A,xyz,center,*,orbit_matching='checked'):
    tick=time.perf_counter();n=A.shape[0]
    if n>4096:raise MemoryError('Bounded local planar reflection factor only')
    scale=1/np.sqrt(A.diagonal());S=(sparse.diags(scale)@A@sparse.diags(scale)).tocsr()
    if orbit_matching=='checked':
        from .defect_reflection_orbits import orbit_labels
        delta,labels,matching=orbit_labels(xyz,center)
    elif orbit_matching=='rounded-reference':
        delta=xyz.copy();delta[:,:2]-=np.asarray(center);keys=np.round(np.c_[abs(delta[:,:2]),delta[:,2]],13);_,labels=np.unique(keys,axis=0,return_inverse=True)
        matching=dict(method='legacy rounded coordinate bins',coordinates_modified=False)
    else:raise ValueError('Explicit checked or rounded-reference orbit matching required')
    Qs=[];inverse=[];blocks=[]
    for px,py in ((0,0),(1,0),(0,1),(1,1)):
        rr=[];cc=[];vv=[];col=0
        for group in range(labels.max()+1):
            ids=np.flatnonzero(labels==group);xzero=abs(delta[ids[0],0])<1e-12;yzero=abs(delta[ids[0],1])<1e-12
            if len(ids)!=(1 if xzero else 2)*(1 if yzero else 2):raise ValueError('Local mass domain is not a complete reflection orbit')
            if px and xzero or py and yzero:continue
            sign=np.where(delta[ids,0]<-1e-12,-1.,1.)**px*np.where(delta[ids,1]<-1e-12,-1.,1.)**py;rr.extend(ids);cc.extend([col]*len(ids));vv.extend(sign/np.sqrt(len(ids)));col+=1
        Q=sparse.coo_matrix((vv,(rr,cc)),shape=(n,col)).tocsr();D=(Q.T@S@Q).tocsr();inv=cho_solve(cho_factor(D.toarray(),lower=True),np.eye(col));Qs.append(Q);blocks.append(D);inverse.append(inv)
    Q=sparse.hstack(Qs,format='csr');orth=sparse.linalg.norm(Q.T@Q-sparse.eye(n));projected=sum((q@a@q.T for q,a in zip(Qs,blocks)),sparse.csr_matrix(A.shape));R=(S-projected).tocsr();R.eliminate_zeros();bound=0.
    for q,inv in zip(Qs,inverse):bound_vector=abs(q)@(abs(inv)@np.asarray(abs(q).sum(axis=0)).ravel());bound+=float(np.max(bound_vector,initial=0))
    residual_norm=float(np.max(np.asarray(abs(R).sum(axis=1)),initial=0));energy_error=bound*residual_norm*(1+1e-10)+1e-13
    if Q.shape!=(n,n) or orth>2e-12 or energy_error>1e-10:raise ArithmeticError(('Local all-sector mass invariance unresolved',orth,energy_error))
    return [(sparse.diags(scale)@q).tocsr() for q in Qs],inverse,dict(n=n,sector_sizes=[q.shape[1] for q in Qs],original_dense_bytes=n*n*8,block_dense_bytes=sum(x.nbytes for x in inverse),inverse_energy_error_bound=energy_error,offblock_infinity_norm=residual_norm,orthogonality_error=orth,all_four_sectors_retained=True,diagonal_normalization_for_conditioning_only=True,setup_s=time.perf_counter()-tick,FP64=True,physical_mass_unchanged=True,orbit_matching=matching)

RECONSTRUCT=r'''
extern "C" __global__ void combine(const int* index,const double* weight,const double* a,const double* b,const double* c,const double* d,double* out,int n,int n0,int n1,int n2,int n3,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n*count)return;int i=t%n,k=t/n;const double* values[4]={a,b,c,d};int sizes[4]={n0,n1,n2,n3};double sum=0.;
 for(int p=0;p<4;p++){int j=index[p*n+i];if(j>=0)sum+=weight[p*n+i]*values[p][j+k*sizes[p]];}out[t]=sum;}
'''

class ReflectionFactor:
    def __init__(self,A,xyz,center,nrhs):
        import cupy as cp
        from .gpu_sparse_pzt_core import KERNEL
        from .defect_native_dgemm import NativeDgemm
        tick=time.perf_counter();Q,inverse,self.report=reflection_blocks(A,xyz,center);self.n=A.shape[0];self.nrhs=nrhs;self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs);self.parts=[];self.closed=False;index=np.full((4,self.n),-1,np.int32);weights=np.zeros((4,self.n));self.kernel=cp.RawModule(code=f'#define BATCHES {nrhs}\n'+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply')
        for j,(q,inv) in enumerate(zip(Q,inverse)):
            qt=q.T.tocsr();arrays=tuple(cp.asarray(v,dtype=t) for v,t in ((qt.indptr,cp.int32),(qt.indices,cp.int32),(qt.data,cp.float64)));n=qt.shape[0];b=cp.empty((n,nrhs),dtype=cp.float64,order='F');x=cp.empty_like(b);dev=cp.asarray(inv,order='F');plan=NativeDgemm(dev,b,x);coo=q.tocoo();index[j,coo.row]=coo.col;weights[j,coo.row]=coo.data;self.parts.append(dict(arrays=arrays,n=n,rhs=b,result=x,inverse=dev,plan=plan))
        self.index=cp.asarray(index);self.weights=cp.asarray(weights);self.combine=cp.RawKernel(RECONSTRUCT,'combine',options=('--std=c++11','--fmad=false'));self.report.update(nrhs=nrhs,total_setup_s=time.perf_counter()-tick)
    def solve(self):
        for p in self.parts:self.kernel(((p['n']+7)//8,),(256,),(*p['arrays'],self.rhs,p['rhs'],np.int32(p['n']),np.int32(self.n)));p['plan'].solve()
        self.combine(((self.n*self.nrhs+255)//256,),(256,),(self.index,self.weights,*[p['result'] for p in self.parts],self.result,np.int32(self.n),*[np.int32(p['n']) for p in self.parts],np.int32(self.nrhs)));return self.result
    def bind_stream(self,s):
        for p in self.parts:p['plan'].bind_stream(s)
    def close(self):
        if not self.closed:
            for p in self.parts:p['plan'].close()
            self.closed=True
    def bytes(self):return self.rhs.nbytes+self.result.nbytes+self.index.nbytes+self.weights.nbytes+sum(sum(a.nbytes for a in p['arrays'])+sum(p[k].nbytes for k in ('rhs','result','inverse')) for p in self.parts)
