"""All four exact reflection sectors in one persistent FP64 batched GEMM.

No spatial/physical symmetry reduction. Padding is zero algebra, not a change
of the inverse. Reference factor and all-sector error enclosure are retained.
"""
import ctypes as ct
import numpy as np
from .defect_native_dgemm import NativeDgemm,P,I


class NativeBatchDgemm(NativeDgemm):
    def __init__(self,A,B,C):
        import cupy as cp
        if A.ndim!=3 or B.ndim!=3 or C.shape!=B.shape or A.shape[0]!=A.shape[1] or A.shape[0]!=B.shape[0] or A.shape[2]!=B.shape[2]:raise ValueError('Padded square independent FP64 batches required')
        if any(v.dtype!=cp.float64 or not v.flags.f_contiguous for v in (A,B,C)):raise TypeError('FP64 Fortran batches')
        dummy=cp.empty((1,1),dtype=cp.float64,order='F');super().__init__(dummy,dummy,dummy)
        f=self.dll.cublasDgemmStridedBatched;f.restype=I;f.argtypes=[P,I,I,I,I,I,P,P,I,ct.c_longlong,P,I,ct.c_longlong,P,P,I,ct.c_longlong,I]
        n,rhs,batch=B.shape;self.A,self.B,self.C=A,B,C;self.gemm=f
        self.args=(self.handle,0,0,n,rhs,n,self.alpha.ctypes.data,A.data.ptr,n,n*n,B.data.ptr,n,n*rhs,self.beta.ctypes.data,C.data.ptr,n,n*rhs,batch)
        mode=I();fn=self.dll.cublasGetMathMode;fn.argtypes=[P,ct.POINTER(I)];fn.restype=I;self.check(fn(self.handle,ct.byref(mode)))
        self.identity.update(argument_count=18,batches=batch,math_mode=mode.value,Tensor_Core_execution_verified=False,precision_emulation=False)


CODE=r'''
extern "C" __global__ void project(const int* ptr,const int* col,const double* value,const double* rhs,double* b,const int* sizes,int n,int N,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=4*N*count)return;int row=t%N,k=(t/N)%count,s=t/(N*count);double sum=0.;
 if(row<sizes[s])for(int j=ptr[s*(N+1)+row];j<ptr[s*(N+1)+row+1];j++)sum+=value[j]*rhs[col[j]+k*n];b[t]=sum;}
extern "C" __global__ void combine(const int* index,const double* weight,const double* x,double* out,int n,int N,int count){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n*count)return;int row=t%n,k=t/n;double sum=0.;
 for(int s=0;s<4;s++){int j=index[s*n+row];if(j>=0)sum+=weight[s*n+row]*x[j+k*N+s*N*count];}out[t]=sum;}
'''


class BatchedReflectionFactor:
    def __init__(self,A,xyz,center,nrhs,*,prepared=None):
        import cupy as cp
        from .defect_reflection_mass import ReflectionFactor
        old=prepared or ReflectionFactor(A,xyz,center,nrhs);self.n=old.n;self.nrhs=nrhs;self.closed=False;N=max(p['n'] for p in old.parts);self.N=N
        if 4*N*N*8>128*2**20:raise MemoryError('Bounded four-sector storage, no global dense inverse')
        self.rhs=cp.empty((self.n,nrhs),dtype=cp.float64,order='F');self.result=cp.empty_like(self.rhs);self.inverse=cp.zeros((N,N,4),dtype=cp.float64,order='F');self.b=cp.empty((N,nrhs,4),dtype=cp.float64,order='F');self.x=cp.empty_like(self.b);ptr=[];col=[];value=[];offset=0
        for s,p in enumerate(old.parts):
            self.inverse[:p['n'],:p['n'],s]=p['inverse'];row=cp.asnumpy(p['arrays'][0]);ptr.extend(np.r_[row,np.full(N-p['n'],row[-1])]+offset);col.append(p['arrays'][1]);value.append(p['arrays'][2]);offset+=p['arrays'][1].size
        self.ptr=cp.asarray(ptr,dtype=cp.int32);self.col=cp.concatenate(col);self.value=cp.concatenate(value);self.sizes=cp.asarray([p['n'] for p in old.parts],dtype=cp.int32);self.index=old.index;self.weights=old.weights
        mod=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.project=mod.get_function('project');self.combine=mod.get_function('combine');self.plan=NativeBatchDgemm(self.inverse,self.b,self.x)
        cp.cuda.get_current_stream().synchronize();self.report=dict(old.report,batched_reflection=True,padded_sector_size=N,FP64=True,native=self.plan.identity,padding_fraction=4*N*N/sum(p['n']**2 for p in old.parts)-1)
        if prepared is None:old.close()
    def solve(self):
        self.project(((4*self.N*self.nrhs+255)//256,),(256,),(self.ptr,self.col,self.value,self.rhs,self.b,self.sizes,np.int32(self.n),np.int32(self.N),np.int32(self.nrhs)));self.plan.solve();self.combine(((self.n*self.nrhs+255)//256,),(256,),(self.index,self.weights,self.x,self.result,np.int32(self.n),np.int32(self.N),np.int32(self.nrhs)));return self.result
    def bind_stream(self,s):self.plan.bind_stream(s)
    def close(self):
        if not self.closed:self.plan.close();self.closed=True
    def bytes(self):return sum(a.nbytes for a in (self.rhs,self.result,self.inverse,self.b,self.x,self.ptr,self.col,self.value,self.sizes,self.index,self.weights))


from .defect_reflection_mass import ReflectionFactor

PROJECT=r'''
extern "C" __global__ void project_four(const int* ptr,const int* col,const double* value,const double* rhs,double* a,double* b,double* c,double* d,int n,int n0,int n1,int n2,int n3,int count){
 int row=blockIdx.x*blockDim.x+threadIdx.x;int total=n0+n1+n2+n3;if(row>=total)return;
 int sizes[4]={n0,n1,n2,n3};double* outputs[4]={a,b,c,d};int s=0,r=row;while(r>=sizes[s]){r-=sizes[s];s++;}
 for(int k=0;k<count;k++){double sum=0.;for(int j=ptr[row];j<ptr[row+1];j++)sum+=value[j]*rhs[col[j]+k*n];outputs[s][r+k*sizes[s]]=sum;}}
'''


class ProjectedReflectionFactor(ReflectionFactor):
    """Fuse projections, retain each original native dense plan and inverse."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        import cupy as cp
        ptr=[0];offset=0;cols=[];values=[]
        for p in self.parts:
            rows=cp.asnumpy(p['arrays'][0]);ptr.extend(rows[1:]+offset);offset+=p['arrays'][1].size;cols.append(p['arrays'][1]);values.append(p['arrays'][2])
        self.merged=(cp.asarray(ptr,dtype=cp.int32),cp.concatenate(cols),cp.concatenate(values));self.project_four=cp.RawKernel(PROJECT,'project_four',options=('--std=c++11','--fmad=false'));self.report.update(fused_sector_projection=True,dense_native_plans_unchanged=True)
        cp.cuda.get_current_stream().synchronize()
    def solve(self):
        total=sum(p['n'] for p in self.parts)
        self.project_four(((total+255)//256,),(256,),(*self.merged,self.rhs,*[p['rhs'] for p in self.parts],np.int32(self.n),*[np.int32(p['n']) for p in self.parts],np.int32(self.nrhs)))
        for p in self.parts:p['plan'].solve()
        self.combine(((self.n*self.nrhs+255)//256,),(256,),(self.index,self.weights,*[p['result'] for p in self.parts],self.result,np.int32(self.n),*[np.int32(p['n']) for p in self.parts],np.int32(self.nrhs)));return self.result
    def bytes(self):return super().bytes()+sum(x.nbytes for x in getattr(self,'merged',()))
