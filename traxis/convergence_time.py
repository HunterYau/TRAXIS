"""Separate full-size FP64 LTS2/ME4/Chebyshev4 impulse propagators.

Existing solvers are not edited. The two-step LTS2 polynomial is exactly the
old coarse-source p=2 recurrence. Fourth-order source lifting follows the
separately verified component derivation, with its centered-source curvature.
"""
import json,hashlib,time,os,zipfile
from pathlib import Path
import numpy as np
from traxis.fourth_lts_research import cheb4_coefficients


class PolynomialAction:
    def __init__(self,xp,actions,fine,n,H,method,stages=3):
        if method not in ('lts2','plain4','cheb4'):raise ValueError('Unknown integration method')
        if not np.isfinite(H) or H<=0:raise ValueError('Positive step required')
        self.xp=xp;self.actions=actions;self.H=H;self.method=method;self.stages=stages
        self.fine=xp.asarray(fine,dtype=bool)
        if self.fine.shape!=(n,):raise ValueError('Partition shape')
        self.au=xp.empty(n,dtype=xp.float64);self.a2=xp.empty_like(self.au);self.poly=xp.empty_like(self.au)
        self.local=xp.empty_like(self.au);self.projected=xp.empty_like(self.au)
        self.coeff=(1/12,) if method=='plain4' else cheb4_coefficients(stages) if method=='cheb4' else ()
        self.full_count=self.local_count=0
        self.gpu=xp.__name__=='cupy'
        if self.gpu:
            self.axpy=xp.ElementwiseKernel('float64 a,float64 b,float64 x,float64 y','float64 z','z=a*x+b*y;','conv_axpy64')
        else:self.axpy=lambda a,b,x,y,z:np.copyto(z,a*x+b*y)

    def full(self,x,out):self.actions.full_into(x,out);self.full_count+=1
    def local_apply(self,x,out):
        self.xp.multiply(x,self.fine,out=self.projected);self.actions.local_into(self.projected,out);self.local_count+=1

    def curvature(self,x,out):
        if self.method=='lts2':raise ValueError('No source curvature in reference LTS2')
        # x may not alias any internal polynomial buffer.
        self.xp.multiply(x,self.coeff[-1],out=out)
        for c in self.coeff[-2::-1]:
            self.local_apply(out,self.local);self.axpy(self.H**2,c,self.local,x,out)
        self.xp.multiply(out,self.H**4,out=out)

    def apply(self,x,out):
        self.full(x,self.au)
        if self.method=='lts2':
            self.local_apply(self.au,self.local);self.axpy(self.H**2,-self.H**4/16,self.au,self.local,out);return
        self.full(self.au,self.a2);self.curvature(self.a2,self.poly)
        self.axpy(self.H**2,-1.,self.au,self.poly,out)

    def source(self,ell):
        xp=self.xp;H=self.H;q=xp.empty_like(ell);d=xp.zeros_like(ell)
        if self.method=='lts2':
            self.local_apply(ell,self.local);self.axpy(H*H,-H**4/16,ell,self.local,q);return q,d
        self.curvature(ell,d);d/=H*H
        al=xp.empty_like(ell);d0=xp.empty_like(ell);bd=xp.empty_like(ell)
        self.full(ell,al);self.curvature(al,d0);self.axpy(H*H,-1.,ell,d0,d0)
        self.apply(d,bd);self.axpy(1.,-1.,d0,bd,q)
        return q,d


def cpu_kernel(A,M,fine,H,method,load,probes,steps,stages=3):
    """Small independent CPU integration oracle, capped at 1000 DOFs."""
    if len(A)>1000:raise ValueError('CPU oracle is component-only')
    class Actions:
        def full_into(self,x,out):out[:]=A@x
        def local_into(self,x,out):out[:]=A@x
    op=PolynomialAction(np,Actions(),fine,len(A),H,method,stages);q,d=op.source(np.linalg.solve(M,load))
    old=np.zeros(len(A));u=q.copy();kernel=np.zeros((steps+1,len(probes)));kernel[1]=probes@u;b=np.empty_like(u)
    for n in range(1,steps):op.apply(u,b);old,u=u,2*u-old-b;kernel[n+1]=probes@u
    return kernel,probes@d


GPU_CODE=r'''
extern "C" __global__ void advance(double* old,double* u,const double* b,long long n){
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;if(i<n){double x=u[i];u[i]=2*x-old[i]-b[i];old[i]=x;}}
extern "C" __global__ void increment(long long* step){step[0]++;}
extern "C" __global__ void sample(const long long* ptr,const long long* ids,const double* w,
 const double* u,double* y,int count,const long long* step){
 int p=blockIdx.x*blockDim.x+threadIdx.x;if(p<count){double v=0.;
 for(long long j=ptr[p];j<ptr[p+1];j++)v+=w[j]*u[ids[j]];y[step[0]*count+p]=v;}}
'''


def checkpoint_write(folder,identity,completed,previous,current,traces,elapsed):
    """Uncompressed atomic generations; keep the previous complete checkpoint."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);tmp=folder/'checkpoint.new.npz';target=folder/'checkpoint.npz'
    with tmp.open('wb') as f:np.savez(f,identity=np.array(identity),completed=np.array(completed),previous=previous,current=current,traces=traces,elapsed=np.array(elapsed))
    if target.exists():os.replace(target,folder/'checkpoint.previous.npz')
    os.replace(tmp,target)


def checkpoint_read(folder,identity,n,count,steps):
    for name in ('checkpoint.npz','checkpoint.previous.npz'):
        path=Path(folder)/name
        if not path.exists():continue
        try:
            with np.load(path,allow_pickle=False) as a:
                if str(a['identity'])!=identity:raise ValueError('Checkpoint configuration/source identity mismatch')
                j=int(a['completed']);old=a['previous'];u=a['current'];y=a['traces']
                if not 1<=j<=steps or old.shape!=(n,) or u.shape!=(n,) or y.shape!=(j+1,count):raise ValueError('Checkpoint dimensions')
                if any(x.dtype!=np.float64 or not np.isfinite(x).all() for x in (old,u,y)):raise ValueError('Checkpoint precision or finite values')
                return j,old.copy(),u.copy(),y.copy(),float(a['elapsed'])
        except (OSError,EOFError,zipfile.BadZipFile):continue
    return None


def run_kernel(system,load,probes,fine,H,steps,method,*,folder,identity,stages=3,progress=lambda **k:None,
               graph_steps=16,checkpoint_seconds=180.,max_device_bytes=64*2**30,use_graphs=True):
    """Full-plate-capable; persistent buffers, native SpSM graphs, no dense plate matrices."""
    import cupy as cp,psutil
    from traxis.gpu_spectral_solver_optimized import FastReusable
    from traxis.gpu_local_aluminum import HybridReusable
    if steps<2 or not isinstance(steps,int) or not 1<=graph_steps<=64:raise ValueError('Steps or graph chunk')
    n=len(load);count=len(probes.indices);forecast=(14*n+(steps+1)*count)*8+fine.nbytes
    free,total=cp.cuda.runtime.memGetInfo();used=total-free
    if used+forecast>max_device_bytes or forecast>.85*free:raise MemoryError('Actual GPU capacity insufficient for states/graphs/checkpoints')
    for p in system.body_patches:
        if not fine[p.indices].all():raise ValueError('Fine projector splits a consistent-mass support')
    actions=(FastReusable if hasattr(system.stiffness.storage,'stiffness_into') else HybridReusable)(system,fine)
    op=PolynomialAction(cp,actions,fine,n,H,method,stages)
    init=time.perf_counter();ell=cp.asarray(load,dtype=cp.float64);system.inverse_mass_inplace(ell);q,d=op.source(ell)
    ptr=cp.asarray(np.r_[0,np.cumsum([len(v) for v in probes.indices])],dtype=cp.int64)
    ids=cp.asarray(np.concatenate(probes.indices),dtype=cp.int64);w=cp.asarray(np.concatenate(probes.weights),dtype=cp.float64)
    direct=np.array([float(cp.dot(cp.asarray(weights),d[cp.asarray(index)]).item()) for index,weights in zip(probes.indices,probes.weights)])
    previous=cp.zeros(n,dtype=cp.float64);current=q.copy();b=cp.empty_like(current)
    traces=cp.zeros((steps+1,count),dtype=cp.float64);index=cp.array([1],dtype=cp.int64)
    module=cp.RawModule(code=GPU_CODE,options=('--std=c++11',));advance=module.get_function('advance');sample=module.get_function('sample');increment=module.get_function('increment')
    sample(((count+63)//64,),(64,),(ptr,ids,w,current,traces,np.int32(count),index))
    cp.cuda.get_current_stream().synchronize();stream=cp.cuda.Stream(non_blocking=True)
    for factor in system.native_factors:factor.bind_stream(stream)
    def one():
        op.apply(current,b);advance(((n+255)//256,),(256,),(previous,current,b,np.int64(n)))
        increment((1,),(1,),(index,));sample(((count+63)//64,),(64,),(ptr,ids,w,current,traces,np.int32(count),index))
    completed=1;elapsed_before=0.;graphs={};capture_seconds=0.;checkpoint_wall=0.;peak_gpu=used;peak_rss=psutil.Process().memory_info().rss;pending=0
    try:
        with stream:
            one();stream.synchronize()  # JIT/native plans outside capture; erase warmup.
            previous.fill(0.);current[:]=q;traces.fill(0.);index.fill(1)
            sample(((count+63)//64,),(64,),(ptr,ids,w,current,traces,np.int32(count),index));stream.synchronize()
            resumed=checkpoint_read(folder,identity,n,count,steps)
            if resumed:
                completed,a,u,y,elapsed_before=resumed;previous[:]=cp.asarray(a);current[:]=cp.asarray(u);traces[:completed+1]=cp.asarray(y);index.fill(completed)
            setup_seconds=time.perf_counter()-init;tick=time.perf_counter();last_checkpoint=tick;last_report=tick
            while completed<steps:
                chunk=min(graph_steps,steps-completed,32-completed%32)
                if use_graphs:
                    if chunk not in graphs:
                        t=time.perf_counter();stream.begin_capture()
                        try:
                            for _ in range(chunk):one()
                        finally:graph=stream.end_capture()
                        graphs[chunk]=graph;capture_seconds+=time.perf_counter()-t
                    graphs[chunk].launch(stream=stream)
                else:
                    for _ in range(chunk):one()
                completed+=chunk;pending+=1
                if pending>=2:stream.synchronize();pending=0
                # Host synchronization is at reporting/checkpoint boundaries, not every step.
                if time.perf_counter()-last_report>=1. or completed%32==0 or completed==steps:
                    stream.synchronize();now=time.perf_counter();elapsed=elapsed_before+now-tick
                    if not bool(cp.isfinite(current).all().item()):raise ArithmeticError('Nonfinite full-plate state')
                    free,total=cp.cuda.runtime.memGetInfo();peak_gpu=max(peak_gpu,total-free);peak_rss=max(peak_rss,psutil.Process().memory_info().rss)
                    speed=(completed-(resumed[0] if resumed else 1))/max(now-tick,1e-12)
                    progress(phase='propagating',completed_steps=completed,total_steps=steps,percent=100*completed/steps,
                        simulation_seconds=elapsed,eta_seconds=(steps-completed)/speed if speed>0 else None,gpu_used_bytes=total-free,host_rss_bytes=peak_rss)
                    last_report=now
                if time.perf_counter()-last_checkpoint>=checkpoint_seconds:
                    stream.synchronize();t=time.perf_counter()
                    checkpoint_write(folder,identity,completed,cp.asnumpy(previous),cp.asnumpy(current),cp.asnumpy(traces[:completed+1]),elapsed_before+t-tick)
                    checkpoint_wall+=time.perf_counter()-t;last_checkpoint=time.perf_counter()
            stream.synchronize();answer=cp.asnumpy(traces);seconds=elapsed_before+time.perf_counter()-tick
            if int(index.item())!=steps or not np.isfinite(answer).all():raise ArithmeticError('Graph step count/trace mismatch')
        return np.arange(steps+1)*H,answer,direct,dict(method=method,stages=stages,H_s=H,steps=steps,total_dofs=n,
            initialization_seconds=setup_seconds,simulation_seconds=seconds,checkpoint_io_seconds=checkpoint_wall,graph_capture_seconds=capture_seconds,
            full_actions_per_step=1 if method=='lts2' else 2,local_actions_per_step=1 if method=='lts2' else 0 if method=='plain4' else stages-2,
            peak_gpu_used_bytes=peak_gpu,peak_process_rss_bytes=peak_rss,workspace_forecast_bytes=forecast,precision='float64',graphs=use_graphs,
            kernel_convention='unit-source-at-node-zero; G0=0; source lifting direct term retained',resumed_step=resumed[0] if resumed else None)
    except BaseException:
        with stream:
            stream.synchronize()
            if bool(cp.isfinite(current).all().item()):
                checkpoint_write(folder,identity,completed,cp.asnumpy(previous),cp.asnumpy(current),cp.asnumpy(traces[:completed+1]),elapsed_before+(time.perf_counter()-tick if 'tick' in locals() else 0.))
        raise
    finally:
        for factor in system.native_factors:factor.bind_stream()


def reconstruct(kernel,direct,source):
    from scipy.signal import fftconvolve
    if kernel.dtype!=np.float64 or source.dtype!=np.float64 or source[0]!=0.:raise ValueError('FP64, zero-start excitation required')
    return fftconvolve(kernel,source[:,None],axes=0)[:len(source)]+source[:,None]*np.asarray(direct)[None,:]
