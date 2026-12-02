"""Genuine shared-state temporal blocking for bounded connected components.

One CUDA block owns the entire connected component. Every time level and
interface force is advanced, with block barriers. There is no halo truncation
or frozen neighbor. Dense M^-1 K is allowed only below the explicit 1536-DOF /
18-MiB ceiling; this implementation is deliberately unavailable to a plate.
The reference graph executor applies the original sparse operator each step.
"""
import time
import numpy as np


CODE=r'''
extern "C" __global__ void temporal(const double* a,const double* loads,const double* source,
 const double* obs,double* old_global,double* u_global,double* traces,int n,int channels,int first,int count,double h2){
 extern __shared__ double work[];double* old=work;double* u=work+n;double* next=work+2*n;double* reduction=work+3*n;
 int t=threadIdx.x,lane=t%32,warp=t/32,warps=blockDim.x/32;
 for(int j=t;j<n;j+=blockDim.x){old[j]=old_global[j];u[j]=u_global[j];}__syncthreads();
 for(int step=first;step<first+count;++step){
  for(int i=warp;i<n;i+=warps){double value=0.;for(int j=lane;j<n;j+=32)value+=a[i*n+j]*u[j];
   for(int d=16;d;d/=2)value+=__shfl_down_sync(0xffffffff,value,d);
   if(lane==0){double drive=0.;for(int c=0;c<channels;++c)drive+=loads[i*channels+c]*source[step*channels+c];
    next[i]=2*u[i]-old[i]-h2*value+h2*drive;}}
  __syncthreads();for(int i=t;i<n;i+=blockDim.x){old[i]=u[i];u[i]=next[i];}__syncthreads();
  double value=0.;for(int i=t;i<n;i+=blockDim.x)value+=obs[i]*u[i];reduction[t]=value;__syncthreads();
  for(int d=blockDim.x/2;d;d/=2){if(t<d)reduction[t]+=reduction[t+d];__syncthreads();}
  if(t==0)traces[step+1]=reduction[0];__syncthreads();
 }
 for(int i=t;i<n;i+=blockDim.x){old_global[i]=old[i];u_global[i]=u[i];}
}
extern "C" __global__ void update(const double* a,const double* loads,const double* source,
 double* old,double* u,const int* step,int n,int channels,double h2){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){double value=0.;for(int c=0;c<channels;++c)value+=loads[i*channels+c]*source[step[0]*channels+c];
 double previous=u[i];u[i]=2*u[i]-old[i]-h2*a[i]+h2*value;old[i]=previous;}}
extern "C" __global__ void observe(const double* obs,const double* u,double* traces,int* step,int n){
 __shared__ double work[256];int t=threadIdx.x;double value=0.;for(int i=t;i<n;i+=256)value+=obs[i]*u[i];
 work[t]=value;__syncthreads();for(int d=128;d;d/=2){if(t<d)work[t]+=work[t+d];__syncthreads();}
 if(t==0){step[0]++;traces[step[0]]=work[0];}}
'''


class ComponentTemporalExecutor:
    def __init__(self,solver,*,blocked=False):
        import cupy as cp
        tick=time.perf_counter();self.cp=cp;self.solver=solver;self.blocked=blocked;self.n=solver.n
        if self.n>1536:raise ValueError('Shared-state temporal blocking is a small-component method, not a plate backend')
        self.module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'))
        self.kernel=self.module.get_function('temporal');self.update=self.module.get_function('update');self.observe=self.module.get_function('observe')
        self.matrix=None;self.owner=None
        if blocked:
            self.matrix=cp.asarray(solver.action(np.eye(self.n)),order='C')
            if self.matrix.nbytes>18*2**20:raise MemoryError('Local propagator storage cap')
        else:self.owner=solver.device_operator()
        self.preprocessing_s=time.perf_counter()-tick

    def run(self,acceleration,source,dt,*,tile=16):
        whole_tick=time.perf_counter();cp=self.cp;n=self.n;acceleration=np.asarray(acceleration);source=np.asarray(source)
        if acceleration.ndim!=2 or acceleration.shape[0]!=n or source.ndim!=2 or source.shape[1]!=acceleration.shape[1]:raise ValueError('Matching force channels required')
        if acceleration.dtype!=np.float64 or source.dtype!=np.float64 or not np.isfinite(source).all():raise ValueError('Finite FP64 inputs required')
        if not np.isfinite(dt) or dt<=0 or not 1<=tile<=128 or len(source)>200000:raise ValueError('Bounded positive component schedule required')
        # Same spectral cutoff for both implementations. No safety bypass.
        certificate=self.solver.component_certificate(dt,np.ones(n,bool),1)
        loads=cp.asarray(acceleration,order='C');samples=cp.asarray(source,order='C');obs=cp.asarray(self.solver.observation)
        old=cp.zeros((n,1),dtype=cp.float64,order='F');u=cp.zeros_like(old);a=cp.empty_like(u);traces=cp.zeros(len(source)+1)
        counter=cp.zeros(1,dtype=cp.int32)
        stream=cp.cuda.Stream.null if self.owner and not self.owner.native else cp.cuda.Stream(non_blocking=True)
        if self.owner and self.owner.native:self.owner.bind_stream(stream)
        def ordinary():
            self.owner.apply(u,a)
            self.update(((n+255)//256,),(256,),(a,loads,samples,old,u,counter,np.int32(n),np.int32(acceleration.shape[1]),np.float64(dt*dt)))
            self.observe((1,),(256,),(obs,u,traces,counter,np.int32(n)))
        def blocked(first,count):
            self.kernel((1,),(256,),(self.matrix,loads,samples,obs,old,u,traces,np.int32(n),np.int32(acceleration.shape[1]),np.int32(first),np.int32(count),np.float64(dt*dt)),shared_mem=(3*n+256)*8)
        with stream:
            if self.blocked:blocked(0,1)
            else:ordinary()
            stream.synchronize();old.fill(0);u.fill(0);traces.fill(0);counter.fill(0);stream.synchronize()
            graphs={};capture_s=0.
            if not self.blocked and self.owner.native:
                for size in sorted({min(tile,len(source)),len(source)%tile}-{0}):
                    tick=time.perf_counter();stream.begin_capture()
                    for _ in range(size):ordinary()
                    graph=stream.end_capture();graphs[size]=graph;capture_s+=time.perf_counter()-tick
            run_setup_s=time.perf_counter()-whole_tick
            start=cp.cuda.Event();end=cp.cuda.Event();start.record();tick=time.perf_counter()
            for first in range(0,len(source),tile):
                count=min(tile,len(source)-first)
                if self.blocked:blocked(first,count)
                elif self.owner.native:graphs[count].launch(stream=stream)
                else:
                    for _ in range(count):ordinary()
            end.record();stream.synchronize();wall=time.perf_counter()-tick;gpu_s=cp.cuda.get_elapsed_time(start,end)/1000
            result=cp.asnumpy(traces)
        if self.owner and self.owner.native:self.owner.bind_stream(cp.cuda.Stream.null)
        if not np.isfinite(result).all():raise ArithmeticError('Nonfinite component voltage')
        return result,dict(blocked=self.blocked,execution_s=wall,gpu_s=gpu_s,steps=len(source),dt_s=dt,tile=tile,run_setup_s=run_setup_s,total_call_s=time.perf_counter()-whole_tick,
            preprocessing_s=self.preprocessing_s,graph_capture_s=capture_s,stability_h2_lambda=certificate['effective_max'],stability=certificate,
            active_device_bytes=cp.get_default_memory_pool().used_bytes(),dense_component_bytes=0 if self.matrix is None else self.matrix.nbytes,
            full_plate_simulation=False,global_state_writes_per_time_tile=2*n if self.blocked else 2*n*tile)
