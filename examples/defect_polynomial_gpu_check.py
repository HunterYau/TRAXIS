"""Bounded current-geometry component qualification, NEVER a full plate.

Reuses the saved LF2 component reference. New runs are independent
150x50-mm <=15k-DOF components; no production geometry or cloud operations.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,time,gc,json
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--short-only',action='store_true');args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.cuda_root,args.output)
    import cupy as cp,psutil
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_launch_stability import bound
    from traxis.defect_accelerated_time import PolynomialScientificExecution,burst_sources,coefficients
    from traxis.defect_accelerated_recording import AcceleratedScientificExecution
    from traxis.local_time import polyphase_reconstruct
    from scipy.interpolate import CubicSpline
    rows=[];bank={}
    for defective in (False,True):
        p,cfg,_=component(1,defective)
        if p.n>15000 or np.ptp(p.host_mesh.points_m[:,:2],axis=0).max()>.15000001:raise MemoryError('Independent component guard')
        solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));cert=bound(p,args.output/'stability-cache');amp=np.array([1.,0.]);cfg['recording_s']=350e-6
        tag='defective' if defective else 'intact'
        for method,stages,request in ([('lf2',2,2e-9),('fourth',2,6e-9),('cheb4',3,8e-9)] if defective else [('fourth',2,6e-9)]):
            N=int(np.ceil(350e-6/request/840))*840;H=350e-6/N;steps=512;source=np.zeros((steps if args.short_only else N)+1);source[1]=1.
            if method!='fourth':steps=512
            full=(not args.short_only and method=='fourth');folder=args.output/(tag+'-'+method);folder.mkdir(exist_ok=True)
            kw=dict(ratio=1,recording=cfg,record_directory=folder/'science',features=dict(compact=True,tensor=False,mass_backend='local_inverse',mass_halo=4,mass_target=16,mass_cache=args.output/'mass-cache'))
            tick=time.perf_counter()
            engine=AcceleratedScientificExecution(p,part,H,source,amp,cert,**kw) if method=='lf2' else PolynomialScientificExecution(p,part,H,source,amp,cert,method=method,stages=stages,temporal_receipt=dict(qualified=True,method=method,H_s=H),**kw)
            init=time.perf_counter()-tick
            # Independently verify the complete polynomial update and forcing.
            rng=np.random.default_rng(49);u=rng.normal(size=(p.n,1))*1e-11;old=u*.97;sample=np.array([.123]);F=p.grouped_mass.solve(p.drive_force(amp))[:,None]
            a=p.action(u);expected=2*u-old-H*H*a
            if method!='lf2':
                c=coefficients(method,stages);second=p.action(a);v=c[-1]*second
                for ci in c[-2::-1]:v=H*H*p.action(v)+ci*second
                expected+=H**4*v;second=p.action(F);v=c[-1]*second
                for ci in c[-2::-1]:v=H*H*p.action(v)+ci*second
                F=F-H*H*v
            expected+=H*H*F*sample[0]
            with engine.stream:
                du=cp.asarray(u);do=cp.asarray(old);out=cp.empty_like(du);engine.operator.apply(do,du,out,H,1,cp.asarray(sample));engine.stream.synchronize();update_error=relative(cp.asnumpy(out),expected)
            if update_error>1e-11:raise ArithmeticError(('Polynomial GPU/CPU update mismatch',update_error))
            with engine.stream:
                engine._one();engine.stream.synchronize();engine.u.fill(0.);engine.old.fill(0.);engine.counter.fill(0);engine.trace.fill(0.)
                engine.stream.begin_capture()
                for _ in range(16):engine._one()
                graph=engine.stream.end_capture();engine.stream.synchronize();tick=time.perf_counter();count=0;last=tick
                target=N if full else steps
                while count<target:
                    if target-count>=16:graph.launch(stream=engine.stream);count+=16
                    else:engine._one();count+=1
                    if count%1024==0:engine.stream.synchronize()
                    now=time.perf_counter()
                    if now-last>15:print('COMPONENT',tag,method,count,'/',target,'ETA',round((target-count)*(now-tick)/count,1),'s',flush=True);last=now
                engine.stream.synchronize();elapsed=time.perf_counter()-tick;raw=cp.asnumpy(engine.trace)
            if not np.isfinite(raw).all():raise ArithmeticError('Nonfinite component')
            row=dict(case=tag,method=method,stages=stages,H_s=H,steps=target,propagation_s=elapsed,cost_per_simulated_us_s=elapsed/(target*H*1e6),initialization_s=init,update_relative_error=update_error,allocated_gpu_bytes=cp.get_default_memory_pool().used_bytes(),host_rss_bytes=psutil.Process().memory_info().rss,backend=engine.operator.owner.report,full_duration_component=full)
            rows.append(row);save(args.output/'timings.json',dict(rows=rows,full_plate_simulations=0,runpod_operations=0));print(tag,method,row['cost_per_simulated_us_s'],'s/us',flush=True)
            if full:
                actual,corrected=burst_sources(cfg,N,H);signals={}
                for f in actual:
                    q=polyphase_reconstruct(raw[None]*p.cap[None,None,:],corrected[f]);voltage=q/p.cap;voltage[:,0]=actual[f];charge=p.cap[0]*actual[f]-q[:,0];signals[f]=(voltage,charge)
                    dest=folder/f'{f//1000}khz';dest.mkdir(exist_ok=True);np.savez_compressed(dest/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=voltage,driven_charge_c=charge,motional_charge_c=q)
                bank[tag]=signals
            engine.close();del engine;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        p.close();solver.close();del p,solver,part;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    if args.short_only:return
    metrics=[]
    for f in range(50000,300001,50000):
        references={}
        for tag in ('intact','defective'):
            with np.load(args.reference/(tag+'-reference')/f'{f//1000}khz'/'waveforms.npz') as z:references[tag]=(z['time_s'].copy(),z['voltage_v'].copy(),z['driven_charge_c'].copy())
        for observable in ('intact','defective','defect-induced'):
            t=references['intact'][0]
            if observable=='defect-induced':ref=references['defective'][1]-references['intact'][1];qref=references['defective'][2]-references['intact'][2];v=bank['defective'][f][0]-bank['intact'][f][0];q=bank['defective'][f][1]-bank['intact'][f][1]
            else:ref=references[observable][1];qref=references[observable][2];v,q=bank[observable][f]
            times=np.arange(len(q))*350e-6/(len(q)-1);vi=CubicSpline(times,v[:,1])(t);qi=CubicSpline(times,q)(t)
            metrics.append(dict(frequency_hz=f,observable=observable,receiver_voltage_error_percent=relative(vi,ref[:,1])*100,driven_charge_error_percent=relative(qi,qref)*100))
    worst=max(max(m['receiver_voltage_error_percent'],m['driven_charge_error_percent']) for m in metrics)
    save(args.output/'summary.json',dict(rows=metrics,worst_percent=worst,passed=worst<.1,reference='Saved original LF2 1.9936-ns same component, not continuum/full plate',comparison_transform='Cubic spline onto reference time grid; no amplitude or phase fitting',full_plate_simulations=0,runpod_operations=0))
    if worst>=.1:raise ArithmeticError(('Fourth-order component accuracy gate failed',worst))

if __name__=='__main__':main()
