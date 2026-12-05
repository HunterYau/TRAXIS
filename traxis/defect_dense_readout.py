"""Persistent FP64 split-K tall/skinny transpose product; no TensorFloat use.

Fixed reduction tree, no atomics and no per-call allocation. Matrix shape is
(interior,port) Fortran, output=A.T*x. Both stages remain graph capturable.
"""
import numpy as np
CODE=r'''
extern "C" __global__ void partial(const double* A,const double* x,double* sums,int ni,int nb,int chunks){
 int part=blockIdx.x,b=blockIdx.y,lane=threadIdx.x%32,warp=threadIdx.x/32;double v[BATCHES];for(int k=0;k<BATCHES;k++)v[k]=0.;
 int end=min(ni,(part+1)*2048);for(int j=part*2048+threadIdx.x;j<end;j+=blockDim.x){double a=A[j+(long long)b*ni];for(int k=0;k<BATCHES;k++)v[k]+=a*x[j+(long long)k*ni];}
 for(int d=16;d;d/=2)for(int k=0;k<BATCHES;k++)v[k]+=__shfl_down_sync(0xffffffff,v[k],d);
 __shared__ double temp[8*BATCHES];if(lane==0)for(int k=0;k<BATCHES;k++)temp[k*8+warp]=v[k];__syncthreads();
 if(warp==0){for(int k=0;k<BATCHES;k++)v[k]=lane<8?temp[k*8+lane]:0.;for(int d=16;d;d/=2)for(int k=0;k<BATCHES;k++)v[k]+=__shfl_down_sync(0xffffffff,v[k],d);if(lane==0)for(int k=0;k<BATCHES;k++)sums[part+(long long)b*chunks+(long long)k*chunks*nb]=v[k];}}
extern "C" __global__ void finish(const double* sums,double* out,int nb,int chunks){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=nb*BATCHES)return;int b=t%nb,k=t/nb;double v=0.;for(int j=0;j<chunks;j++)v+=sums[j+(long long)b*chunks+(long long)k*chunks*nb];out[t]=v;}
'''

class DenseTransposeReadout:
    def __init__(self,A,B,C):
        import cupy as cp
        if any(x.dtype!=np.dtype('float64') or not x.flags.f_contiguous for x in (A,B,C)) or A.shape[0]!=B.shape[0] or C.shape!=(A.shape[1],B.shape[1]):raise ValueError('Fixed FP64 Fortran split-K matrices required')
        self.A=A;self.B=B;self.C=C;self.ni,self.nb=A.shape;self.nrhs=B.shape[1];self.chunks=(self.ni+2047)//2048;self.sums=cp.empty((self.chunks*self.nb,self.nrhs),dtype=cp.float64,order='F');module=cp.RawModule(code=f'#define BATCHES {self.nrhs}\n'+CODE,options=('--std=c++11','--fmad=false'));self.partial=module.get_function('partial');self.finish=module.get_function('finish');self.closed=False
    def solve(self):
        if self.closed:raise RuntimeError('Closed FP64 split-K plan')
        self.partial((self.chunks,self.nb),(256,),(self.A,self.B,self.sums,np.int32(self.ni),np.int32(self.nb),np.int32(self.chunks)));self.finish(((self.nb*self.nrhs+255)//256,),(256,),(self.sums,self.C,np.int32(self.nb),np.int32(self.chunks)))
    def bind_stream(self,s):pass
    def close(self):self.closed=True
