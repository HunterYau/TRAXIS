"""Optional FP64 separated dielectric inverse cache, not a condensed PZT model.

Only bounded planar inverse blocks are stored; all thickness modes, potential
unknowns, electrode equations and mechanical coupling remain unchanged.
Reference sparse factors remain available. Nothing is allocated during apply.
"""
import time
import numpy as np


def storage_forecast(nx, nz, nrhs):
    if min(nx, nz, nrhs) < 1:
        raise ValueError('Positive dimensions required')
    return int(8 * nx * nx * nz + 16 * nx * nz * nrhs +
               4 * nx * nz + 8 * nz * nz)


def inverse_block(factor, *, block=64, backend='cpu'):
    """Solve blocked identity columns and verify against reconstructed LU A.

    No physical mass or stiffness is approximated. The sparse factor is the
    same already independently checked factor used by the original GPU solve.
    This is a floating-point residual, not an interval arithmetic certificate.
    """
    n=factor.shape[0]
    A=(factor.L@factor.U).tocsr()[factor.perm_r][:,factor.perm_c]
    if backend=='gpu':
        import cupy as cp
        # Setup only; never invoked during graph capture or propagation.
        inv=cp.asnumpy(cp.linalg.inv(cp.asarray(A.toarray())))
    elif backend=='cpu':
        inv=np.empty((n,n),order='F')
        for first in range(0,n,block):
            last=min(n,first+block); rhs=np.zeros((n,last-first))
            rhs[np.arange(first,last),np.arange(last-first)]=1.
            inv[:,first:last]=factor.solve(rhs)
    else:raise ValueError('Explicit CPU or GPU setup backend required')
    asym=float(np.linalg.norm(inv-inv.T)/np.linalg.norm(inv))
    # Do not silently symmetrize; keep the computed FP64 solve result.
    residual=0.
    for first in range(0,n,block):
        last=min(n,first+block); R=A@inv[:,first:last]
        R[np.arange(first,last),np.arange(last-first)]-=1.
        residual=max(residual,float(np.max(np.sum(abs(R),axis=0))))
    if not np.isfinite(residual) or max(asym,residual)>2e-10:
        raise ArithmeticError(('Planar inverse fails original FP64 accuracy',residual,asym))
    return inv,dict(residual_one_norm_upper=residual,symmetry_relative=asym,
                    physical_matrix_unchanged=True,all_electrical_modes=True)


KERNEL=r'''
extern "C" __global__ void pack(const int* ids,const double* V,const double* x,double* b,int nx,int nz,int count){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(t>=(long long)nx*nz*count)return;
 int i=t%nx,c=(t/nx)%count,j=t/(nx*count);double sum=0.;
 for(int z=0;z<nz;z++)sum+=V[z*nz+j]*x[ids[i*nz+z]+c*nx*nz];b[t]=sum;}
extern "C" __global__ void scatter(const int* ids,const double* V,const double* b,double* y,int nx,int nz,int count){
 long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(t>=(long long)nx*nz*count)return;
 int i=t%nx,z=(t/nx)%nz,c=t/(nx*nz);double sum=0.;
 for(int j=0;j<nz;j++)sum+=V[z*nz+j]*b[i+c*nx+j*nx*count];y[ids[i*nz+z]+c*nx*nz]=sum;}
'''


class ResidentSeparatedDielectric:
    def __init__(self,reference,nrhs,*,batched=True,split_rhs=False,budget_bytes=None,inverse_backend='cpu'):
        import cupy as cp,psutil
        from .defect_native_dgemm import NativeDgemm
        from .gpu_batched_reflection import NativeBatchDgemm
        if type(nrhs) is not int or not 1<=nrhs<=32:raise ValueError('Fixed RHS count 1..32 required')
        tick=time.perf_counter();self.cp=cp;self.nrhs=nrhs
        self.nx,self.nz=reference.lookup.shape;self.n=self.nx*self.nz
        self.closed=False;self.plans=[];self.batched=batched
        if len(reference.factors)!=self.nz:raise ValueError('One planar factor per retained thickness mode required')
        estimate=storage_forecast(self.nx,self.nz,nrhs)
        if self.nx>4096 or estimate>min(.45*cp.cuda.runtime.memGetInfo()[0],budget_bytes or float('inf')):
            raise MemoryError('Resident electrical cache exceeds bounded planar/GPU headroom')
        if 8*self.nx**2*4>.3*psutil.virtual_memory().available:
            raise MemoryError('Planar inverse construction exceeds available host scratch')
        self.lookup=cp.asarray(reference.lookup,dtype=cp.int32);self.v=cp.asarray(reference.v,order='C')
        self.inverse=cp.empty((self.nx,self.nx,self.nz),dtype=cp.float64,order='F')
        self.b=cp.empty((self.nx,nrhs,self.nz),dtype=cp.float64,order='F');self.answer=cp.empty_like(self.b)
        certificates=[]
        try:
            for j,factor in enumerate(reference.factors):
                value,report=inverse_block(factor,backend=inverse_backend);self.inverse[:,:,j]=cp.asarray(value,order='F');certificates.append(report)
            if split_rhs:self.plans=[NativeDgemm(self.inverse[:,:,j],self.b[:,r:r+1,j],self.answer[:,r:r+1,j]) for j in range(self.nz) for r in range(nrhs)]
            elif batched:self.plans=[NativeBatchDgemm(self.inverse,self.b,self.answer)]
            else:self.plans=[NativeDgemm(self.inverse[:,:,j],self.b[:,:,j],self.answer[:,:,j]) for j in range(self.nz)]
            module=cp.RawModule(code=KERNEL,options=('--std=c++11','--fmad=false'))
            self.pack=module.get_function('pack');self.scatter=module.get_function('scatter')
            cp.cuda.get_current_stream().synchronize()
            self.report=dict(backend='resident separated planar inverse',batched=batched and not split_rhs,split_rhs=split_rhs,
                nx=self.nx,nz=self.nz,nrhs=nrhs,certificates=certificates,inverse_setup_backend=inverse_backend,
                FP64=True,all_electrical_modes=True,device_bytes=self.bytes(),
                setup_s=time.perf_counter()-tick,implicit_CPU_fallback=False)
        except BaseException:self.close();raise
    def apply(self,x,y):
        if self.closed or any(v.shape!=(self.n,self.nrhs) or v.dtype!=np.float64 or not v.flags.f_contiguous for v in (x,y)):
            raise ValueError('Independent fixed FP64 Fortran electrical buffers required')
        if max(x.data.ptr,y.data.ptr)<min(x.data.ptr+x.nbytes,y.data.ptr+y.nbytes):raise ValueError('Overlapping electrical buffers')
        args=tuple(map(np.int32,(self.nx,self.nz,self.nrhs)));grid=((self.n*self.nrhs+255)//256,)
        self.pack(grid,(256,),(self.lookup,self.v,x,self.b,*args))
        for plan in self.plans:plan.solve()
        self.scatter(grid,(256,),(self.lookup,self.v,self.answer,y,*args))
    def bind_stream(self,s):
        for p in self.plans:p.bind_stream(s)
    def bytes(self):return sum(x.nbytes for x in (self.lookup,self.v,self.inverse,self.b,self.answer))
    def close(self):
        if not self.closed:
            for p in self.plans:p.close()
            self.closed=True
