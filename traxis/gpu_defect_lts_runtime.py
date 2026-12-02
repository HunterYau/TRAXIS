"""Unified modal-region LF2 execution; existing LF2 algebra is the reference.

Only the mass-closed internal modal region is time-blocked. Every host reaction
is retained and all source samples use the original symmetric fine grid.
"""
import time
import numpy as np


CODE=r'''
extern "C" __global__ void take_samples(const double* all,const int* step,double* sample,int p){
 int j=threadIdx.x;if(j<p)sample[j]=all[step[0]*p+j];
}
extern "C" __global__ void first(const double* u,const double* w,const double* local,const double* drive,
 const double* source,double* q0,double* q1,int n,double h2){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){q0[i]=2*u[i];q1[i]=2*u[i]+h2*(w[i]+drive[i]*source[0]-.5*local[i]);}}
extern "C" __global__ void middle(const double* old,const double* q,const double* w,const double* local,
 const double* drive,const double* sample,double* out,int n,int j,double h2){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=2*q[i]-old[i]+h2*(2*w[i]+drive[i]*sample[j]-local[i]);}
extern "C" __global__ void result2(const double* old,const double* u,const double* a,const double* b,
 const double* drive,const double* source,double* out,int n,double H2,double H4){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=2*u[i]-old[i]-H2*a[i]+H4*b[i]/16+H2*drive[i]*(.5*source[0]+.25*source[1]);}
'''


class ReferenceModalLF2:
    """Allocation-free graph form of unchanged local_time.lf2_step."""
    def __init__(self,owner,host_dofs,drive):
        self.owner=owner;self.cp=owner.cp;cp=self.cp;self.n=owner.n;self.nh=host_dofs;self.drive=drive
        self.mask=cp.r_[cp.zeros(host_dofs),cp.ones(self.n-host_dofs)].reshape(-1,1)
        self.coarse=1-self.mask;self.double_fine=2*self.mask
        self.project=cp.ElementwiseKernel('float64 a,float64 drive,float64 sample,float64 mask','float64 out',
            'out=(a-drive*sample)*mask;','defect_modal_lf2_projection64')
        self.work=[cp.empty((self.n,1),dtype=cp.float64,order='F') for _ in range(8)]
        self.module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'))
        self.first=self.module.get_function('first');self.middle=self.module.get_function('middle');self.result2=self.module.get_function('result2')

    def apply(self,old,u,out,H,ratio,samples):
        cp=self.cp;n=self.n;a,b,projected,w,q0,q1,q2,spare=self.work
        if ratio==1:
            self.owner.apply(u,a)
            cp.copyto(b,self.drive);cp.multiply(b,samples[0],out=b);cp.subtract(b,a,out=b)
            cp.multiply(b,H*H,out=b);cp.add(u,u,out=out);cp.subtract(out,old,out=out);cp.add(out,b,out=out)
            return
        if ratio==2:
            self.owner.apply(u,a);self.project(a,self.drive,samples[0],self.mask,projected)
            self.owner.apply_local_modal(projected,b)
            self.result2(((n+255)//256,),(256,),(old,u,a,b,self.drive,samples,out,np.int32(n),np.float64(H*H),np.float64(H**4)))
            return
        cp.multiply(u,self.coarse,out=projected);self.owner.apply(projected,w);cp.negative(w,out=w)
        cp.multiply(u,self.double_fine,out=projected);self.owner.apply_local_modal(projected,b)
        h=H/ratio;self.first(((n+255)//256,),(256,),(u,w,b,self.drive,samples,q0,q1,np.int32(n),np.float64(h*h)))
        for j in range(1,ratio):
            cp.multiply(q1,self.mask,out=projected);self.owner.apply_local_modal(projected,b)
            self.middle(((n+255)//256,),(256,),(q0,q1,w,b,self.drive,samples,q2,np.int32(n),np.int32(j),np.float64(h*h)))
            q0,q1,q2=q1,q2,q0
        cp.subtract(q1,old,out=out)


def component_modal_trace(solver,load,source,H,steps,ratio=2,*,fused=True,tile=16):
    """Small connected model propagation; a plate is intentionally rejected."""
    whole_tick=time.perf_counter()
    if not solver.options.dynamic_condensation:raise ValueError('Select causal dynamic condensation')
    if solver.n>1600 or not 1<=steps<=200000 or not 1<=tile<=64:raise ValueError('Component-only bounded propagation')
    fine=np.ones(solver.n,bool) if ratio==1 else np.arange(solver.n)>=solver.nh
    acceleration=solver.inverse_mass(np.asarray(load,dtype=float));solver.validate_partition(fine,acceleration)
    certificate=solver.component_certificate(H,fine,ratio)
    owner=solver.device_operator();cp=owner.cp;n=solver.n
    old=cp.zeros((n,1),dtype=cp.float64,order='F');u=cp.zeros_like(old);out=cp.empty_like(u);sample=cp.empty(ratio)
    drive=cp.asarray(acceleration[:,None],order='F');dm=drive[solver.nh:]
    all_samples=np.array([[source(j*H) if k==0 else source(j*H+k*H/ratio)+source(j*H-k*H/ratio) for k in range(ratio)] for j in range(steps)])
    data=cp.asarray(all_samples);counter=cp.zeros(1,dtype=cp.int32);traces=cp.zeros(steps+1);obs=cp.asarray(solver.observation)
    module=cp.RawModule(code=CODE,options=('--std=c++11','--fmad=false'));take=module.get_function('take_samples')
    from .gpu_defect_temporal_block import CODE as OBS_CODE
    observe=cp.RawModule(code=OBS_CODE,options=('--std=c++11','--fmad=false')).get_function('observe')
    reference=ReferenceModalLF2(owner,solver.nh,drive)
    stream=cp.cuda.Stream(non_blocking=True) if owner.native else cp.cuda.Stream.null
    if owner.native:owner.bind_stream(stream)
    def one():
        take((1,),(32,),(data,counter,sample,np.int32(ratio)))
        if fused:owner.fused_lf2(old,u,out,H,ratio,dm,sample,drive_host=drive[:solver.nh] if ratio==1 else None)
        else:reference.apply(old,u,out,H,ratio,sample)
        cp.copyto(old,u);cp.copyto(u,out);observe((1,),(256,),(obs,u,traces,counter,np.int32(n)))
    with stream:
        one();stream.synchronize();old.fill(0);u.fill(0);traces.fill(0);counter.fill(0);stream.synchronize()
        graphs={};tick=time.perf_counter()
        if owner.native:
            for count in sorted({min(tile,steps),steps%tile}-{0}):
                stream.begin_capture()
                for _ in range(count):one()
                graphs[count]=stream.end_capture()
        capture_s=time.perf_counter()-tick;run_setup_s=time.perf_counter()-whole_tick
        start=cp.cuda.Event();end=cp.cuda.Event();start.record();tick=time.perf_counter()
        for first in range(0,steps,tile):
            if owner.native:graphs[min(tile,steps-first)].launch(stream=stream)
            else:
                for _ in range(min(tile,steps-first)):one()
        end.record();stream.synchronize();elapsed=time.perf_counter()-tick;gpu_s=cp.cuda.get_elapsed_time(start,end)/1000
        result=cp.asnumpy(traces)
    if owner.native:owner.bind_stream(cp.cuda.Stream.null)
    if not np.isfinite(result).all():raise ArithmeticError('Nonfinite component voltage')
    return result,dict(execution_s=elapsed,gpu_s=gpu_s,graph_capture_s=capture_s,steps=steps,H_s=H,ratio=ratio,run_setup_s=run_setup_s,total_call_s=time.perf_counter()-whole_tick,
        fused_modal_temporal_blocking=fused,host_mass_solves_per_step=1 if fused else (2 if ratio==2 else ratio+1),
        cuda_graphs_used=owner.native,ordinary_gpu_fallback=not owner.native,
        stability=certificate,preprocessing_s=solver.report['preprocessing_s'],active_device_bytes=cp.get_default_memory_pool().used_bytes(),
        full_plate_simulation=False)
