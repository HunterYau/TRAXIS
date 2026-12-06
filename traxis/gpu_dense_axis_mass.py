"""Experimental exact Kronecker inverse by resident dense axis GEMMs.

Trades additional work/buffers for library arithmetic; retained for destination
component qualification, never selected merely because VRAM is available.
"""
import numpy as np

CODE=r'''
extern "C" __global__ void pack_axis(const double* x,double* y,int n,int stride,int total,int count){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)total*count)return;
 int row=t%n,l=t/n,outer=total/(n*stride);
 long long base=(long long)((l/stride)%outer)*n*stride+l%stride+(long long)(l/(stride*outer))*total;y[t]=x[base+(long long)row*stride];}
extern "C" __global__ void scatter_axis(const double* x,double* y,int n,int stride,int total,int count,double scale){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(t>=(long long)total*count)return;
 int row=t%n,l=t/n,outer=total/(n*stride);
 long long base=(long long)((l/stride)%outer)*n*stride+l%stride+(long long)(l/(stride*outer))*total;y[base+(long long)row*stride]=x[t]*scale;}
'''


class DenseAxisMassGPU:
    def __init__(self,reference,nrhs):
        import cupy as cp
        from .defect_native_dgemm import NativeDgemm
        self.cp=cp;self.ref=reference;self.n=reference.n;self.nrhs=nrhs;self.closed=False;self.plans=[]
        if self.n*nrhs*8*6>.45*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Dense axis scratch headroom')
        self.buffers=[cp.empty((self.n,nrhs),dtype=cp.float64,order='F') for _ in range(4)]
        self.inverses=[cp.asarray(a,order='F') for a in reference.inverses]
        try:
            for n,A in zip(reference.shape,self.inverses):
                self.plans.append(NativeDgemm(A,self.buffers[0].reshape((n,self.n*nrhs//n),order='F'),self.buffers[1].reshape((n,self.n*nrhs//n),order='F')))
            module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));self.pack=module.get_function('pack_axis');self.scatter=module.get_function('scatter_axis')
            self.report=dict(shape=reference.shape,nrhs=nrhs,dense_axis_GEMM=True,FP64=True,physical_mass_unchanged=True,device_bytes=self.bytes(),flops_per_apply=2*self.n*nrhs*sum(reference.shape),Tensor_Core_execution_verified=False)
        except BaseException:self.close();raise
    def apply(self,x,y):
        current=x;grid=((self.n*self.nrhs+255)//256,)
        for j,(n,plan) in enumerate(zip(self.ref.shape,self.plans)):
            stride=int(np.prod(self.ref.shape[j+1:]));args=tuple(map(np.int32,(n,stride,self.n,self.nrhs)))
            self.pack(grid,(256,),(current,self.buffers[0],*args));plan.solve()
            out=y if j==2 else self.buffers[j+2]
            self.scatter(grid,(256,),(self.buffers[1],out,*args,np.float64(1/self.ref.density if j==2 else 1.)));current=out
    def bind_stream(self,s):
        for p in self.plans:p.bind_stream(s)
    def bytes(self):return sum(v.nbytes for v in self.buffers+self.inverses)
    def close(self):
        if not self.closed:
            for p in self.plans:p.close()
            self.closed=True
