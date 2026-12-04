"""Exact bounded-block substructuring inside consistent mass inversion.

Interior blocks are chosen by graph separation, not physical approximation.
Their states are reconstructed in each inverse action. Dense inverses are
bounded local blocks; no dense full-domain inverse is formed. Prior leaf/LU
implementations remain selectable. All arithmetic/storage is FP64.
"""
import time,hashlib
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve
from scipy.sparse.linalg import splu
from .defect_accelerated_gpu import MultiRHSLeafMass,SharedCartesianMass,CODE,SparseAction
from .gpu_cached_lu import CachedLU
from .gpu_native_cusparse import NativeCachedLU,NativeLibrary


def scalar_coordinates(plate):
    xyz=plate.host_mesh.points_m;body=plate.body_mesh.points_m
    free=np.flatnonzero(body[:,2]>body[:,2].min()+1e-14);sets=[np.tile(xyz,(3,1))]
    for port in plate.ports:
        sign=np.array([1.,1.,1.]) if port['surface']=='top' else np.array([1.,-1.,-1.])
        local=body[free]*sign;local[:,:2]+=port['center_xy_m'];local[:,2]+=xyz[:,2].max() if port['surface']=='top' else xyz[:,2].min()
        sets.append(np.tile(local,(3,1)))
    return np.vstack(sets)[plate.free][plate.columns[0]]


def structure(A,xy,*,target=96,max_block=1024):
    """Exact principal-block Schur, every cross-bin graph endpoint retained."""
    tick=time.perf_counter();A=A.tocsr();n=A.shape[0];span=np.ptp(xy[:,:2],axis=0);area=max(np.prod(span),1e-20)
    width=np.sqrt(area*target/max(n,1));bins=np.floor((xy[:,:2]-xy[:,:2].min(axis=0))/max(width,1e-12)).astype(np.int64)
    _,labels=np.unique(bins,axis=0,return_inverse=True);boundary=np.zeros(n,bool)
    rows=np.repeat(np.arange(n),np.diff(A.indptr));cross=labels[rows]!=labels[A.indices];boundary[rows[cross]]=True;boundary[A.indices[cross]]=True
    blocks=[]
    for label in np.unique(labels):
        ids=np.flatnonzero((labels==label)&~boundary)
        if len(ids)>max_block:boundary[ids]=True
        elif len(ids):blocks.append(ids)
    keep=np.flatnonzero(boundary);inside=np.concatenate(blocks) if blocks else np.array([],int)
    if not len(blocks) or len(keep)>.95*n:raise ValueError('No useful exact graph substructure at this target')
    S=A[keep][:,keep].tocsc();data=[];largest=0;inverse_bytes=0
    for ids in blocks:
        ii=A[ids][:,ids].toarray();ii=(ii+ii.T)/2;inv=cho_solve(cho_factor(ii,lower=True),np.eye(len(ids)))
        coupling=A[ids][:,keep].tocsr();support=np.unique(coupling.indices);c=coupling[:,support].toarray();update=c.T@inv@c
        rr,cc=np.meshgrid(support,support,indexing='ij');S-=sparse.coo_matrix((update.ravel(),(rr.ravel(),cc.ravel())),shape=S.shape).tocsc()
        data.append(SimpleNamespace(ids=ids,inverse=inv,coupling=coupling));largest=max(largest,len(ids));inverse_bytes+=inv.nbytes
    S=((S+S.T)*.5).tocsc();factor=splu(S,permc_spec='MMD_AT_PLUS_A')
    report=dict(n=n,retained=len(keep),eliminated=len(inside),blocks=len(data),maximum_dense_block=largest,dense_block_bytes=inverse_bytes,
        schur_factor_nnz=factor.nnz,original_nnz=A.nnz,preprocessing_s=time.perf_counter()-tick,target=target,exact_block_elimination=True)
    return SimpleNamespace(n=n,keep=keep,inside=inside,blocks=data,matrix=S,factor=factor,report=report)


BLOCK_CODE=r'''
extern "C" __global__ void block_inverse(const int* starts,const int* offsets,const double* values,
 const double* x,double* y,int blocks,int count,int rows){
 int b=blockIdx.x;if(b>=blocks)return;int n=starts[b+1]-starts[b],first=starts[b];
 int lane=threadIdx.x%32,warp=threadIdx.x/32;
 for(int k=0;k<count;k++)for(int i=warp;i<n;i+=blockDim.x/32){double sum=0.;
 for(int j=lane;j<n;j+=32)sum+=values[offsets[b]+(long long)i*n+j]*x[first+j+(long long)k*rows];
 for(int d=16;d;d/=2)sum+=__shfl_down_sync(0xffffffff,sum,d);
 if(lane==0)y[first+i+(long long)k*rows]=sum;}}
extern "C" __global__ void pack(const long long* ids,const double* x,double* y,int n,int total,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*count){int row=t%n,k=t/n;y[t]=x[ids[row]+(long long)k*total];}}
extern "C" __global__ void unpack(const long long* ids,const double* x,double* y,int n,int total,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*count){int row=t%n,k=t/n;y[ids[row]+(long long)k*total]=x[t];}}
'''


class DenseSmallFactor:
    def __init__(self,A,nrhs,inverse=None):
        import cupy as cp
        n=A.shape[0]
        if n>2048 or n*n*8>34*2**20:raise MemoryError('Dense factor restricted to small planar blocks')
        self.cp=cp;self.n=n;self.nrhs=nrhs;self.closed=False
        self.inverse=cp.asarray(cho_solve(cho_factor(A.toarray(),lower=True),np.eye(n)),order='F') if inverse is None else inverse
        self.rhs=cp.empty((n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs)
        from .defect_native_dgemm import NativeDgemm
        self.plan=NativeDgemm(self.inverse,self.rhs,self.result)
        self.report=dict(backend='bounded FP64 dense planar inverse',n=n,nrhs=nrhs,inverse_bytes=self.inverse.nbytes)
    def solve(self):self.plan.solve();return self.result
    def bind_stream(self,s):self.plan.bind_stream(s)
    def close(self):
        if not self.closed:self.plan.close();self.closed=True
    def bytes(self):return self.inverse.nbytes+self.rhs.nbytes+self.result.nbytes


class SubstructuredFactor:
    def __init__(self,reference,nrhs,native=True):
        import cupy as cp
        self.cp=cp;self.ref=reference;self.n=reference.n;self.nrhs=nrhs;self.closed=False
        self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs)
        inside=reference.inside;self.ids=cp.asarray(inside,dtype=cp.int64);self.keep=cp.asarray(reference.keep,dtype=cp.int64)
        self.block_rhs=cp.empty((len(inside),nrhs),dtype=cp.float64,order='F');self.block_solution=cp.empty_like(self.block_rhs);self.work=cp.empty_like(self.block_rhs)
        # Stack independent inverses and coupling in the identical block order.
        starts=np.r_[0,np.cumsum([len(p.ids) for p in reference.blocks])];offsets=np.r_[0,np.cumsum([p.inverse.size for p in reference.blocks])]
        self.starts=cp.asarray(starts,dtype=cp.int32);self.offsets=cp.asarray(offsets,dtype=cp.int32);self.values=cp.asarray(np.concatenate([p.inverse.ravel() for p in reference.blocks]))
        C=sparse.vstack([p.coupling for p in reference.blocks],format='csr');self.C=C
        from .gpu_sparse_pzt_core import KERNEL
        self.arrays=[]
        for a in (C,C.T):
            a=a.tocsr();self.arrays.append((tuple(cp.asarray(v,dtype=d) for v,d in ((a.indptr,cp.int32),(a.indices,cp.int32),(a.data,cp.float64))),a.shape))
        self.csr=cp.RawModule(code=f'#define BATCHES {nrhs}\n'+KERNEL,options=('--std=c++11','--fmad=false')).get_function('multiply')
        module=cp.RawModule(code=BLOCK_CODE,options=('--std=c++11','--fmad=false'));self.pack=module.get_function('pack');self.unpack=module.get_function('unpack');self.inverse=module.get_function('block_inverse')
        self.schur=NativeCachedLU(CachedLU(reference.factor,nrhs),NativeLibrary()) if native else CachedLU(reference.factor,nrhs)
        self.core_rhs=cp.empty((len(reference.keep),nrhs),dtype=cp.float64,order='F');self.core_work=cp.empty_like(self.core_rhs)
        self.report=dict(reference.report,nrhs=nrhs,backend='exact GPU block interiors + native sparse Schur')
    def multiply(self,index,x,y):
        arrays,shape=self.arrays[index];self.csr(((shape[0]+7)//8,),(256,),(*arrays,x,y,np.int32(shape[0]),np.int32(shape[1])))
    def blocks(self,x,y):self.inverse((len(self.ref.blocks),),(256,),(self.starts,self.offsets,self.values,x,y,np.int32(len(self.ref.blocks)),np.int32(self.nrhs),np.int32(len(self.ref.inside))))
    def solve(self):
        n,nrhs,nf,nc=map(np.int32,(self.n,self.nrhs,len(self.ref.inside),len(self.ref.keep)))
        self.pack(((int(nf)*int(nrhs)+255)//256,),(256,),(self.ids,self.rhs,self.block_rhs,nf,n,nrhs));self.blocks(self.block_rhs,self.block_solution)
        self.pack(((int(nc)*int(nrhs)+255)//256,),(256,),(self.keep,self.rhs,self.core_rhs,nc,n,nrhs));self.multiply(1,self.block_solution,self.core_work)
        self.cp.subtract(self.core_rhs,self.core_work,out=self.schur.rhs);answer=self.schur.solve()
        self.multiply(0,answer,self.work);self.cp.subtract(self.block_rhs,self.work,out=self.work);self.blocks(self.work,self.block_solution)
        self.unpack(((int(nc)*int(nrhs)+255)//256,),(256,),(self.keep,answer,self.result,nc,n,nrhs))
        self.unpack(((int(nf)*int(nrhs)+255)//256,),(256,),(self.ids,self.block_solution,self.result,nf,n,nrhs));return self.result
    def bind_stream(self,s):self.schur.bind_stream(s)
    def close(self):
        if not self.closed:self.schur.close();self.closed=True
    def bytes(self):return self.values.nbytes+sum(v.nbytes for a,_ in self.arrays for v in a)+self.schur.bytes()+sum(x.nbytes for x in (self.rhs,self.result,self.block_rhs,self.block_solution,self.work,self.core_rhs,self.core_work))


class SubstructuredLeafMass(MultiRHSLeafMass):
    def __init__(self,leaf,nrhs,plate,*,target=128,substructure=True,**kwargs):
        coords=scalar_coordinates(plate);self.equations={id(leaf.factor):(leaf.matrix,coords[leaf.reference.retained[leaf.core]],False)}
        for p in leaf.reference.parts:self.equations[id(p.factor)]=(p.a,coords[p.ids[:,0]],True)
        self.substructure=substructure;self.target=target;self.cached_inverse={};super().__init__(leaf,nrhs,**kwargs)
        self.report.update(inner_factors=[f.report if hasattr(f,'report') else dict(backend='native sparse LU') for f in self.factors],exact_substructure=True)
    def _factor(self,reference,nrhs):
        A,xy,planar=self.equations[id(reference)]
        if planar and A.shape[0]<=2048:
            a=A.tocsr();key=hashlib.sha256(a.indptr.tobytes()+a.indices.tobytes()+a.data.tobytes()).hexdigest();f=DenseSmallFactor(A,nrhs,self.cached_inverse.get(key));self.cached_inverse[key]=f.inverse
        elif self.substructure:
            model=structure(A,xy,target=self.target);f=SubstructuredFactor(model,nrhs,self.native)
        else:return super()._factor(reference,nrhs)
        self.factors.append(f);return f


class SubstructuredSharedMass(SharedCartesianMass):
    def __init__(self,plate,*,native=True,budget_bytes=None,target=128,substructure=True):
        super().__init__(plate,native=native,budget_bytes=budget_bytes,leaf_factory=lambda leaf,nrhs,**kw:SubstructuredLeafMass(leaf,nrhs,plate,target=target,substructure=substructure,**kw))
        self.report=dict(self.report,substructure=self.owner.report,factor_bytes=sum(f.bytes() for f in self.owner.factors))
