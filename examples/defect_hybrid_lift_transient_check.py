"""Full-duration independent component voltage qualification, not a plate.

Reuses immutable saved component reference arrays by read-only file access.
All new files remain in this worktree. No changes to another session/process.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,save
from examples.defect_targeted_transient_check import metrics

def phase_metrics(a,b,H):
    from scipy.signal import hilbert
    x=np.fft.rfft(a);y=np.fft.rfft(b);valid=abs(y)>np.max(abs(y))*1e-5;valid[0]=False;phase=np.angle(x[valid]*np.conj(y[valid]))*180/np.pi;weight=abs(y[valid])**2
    return dict(weighted_spectral_phase_RMS_deg=float(np.sqrt(np.sum(weight*phase**2)/np.sum(weight))),maximum_significant_spectral_phase_deg=float(np.max(abs(phase))),spectrum_mask_relative=1e-5,envelope_peak_time_difference_s=float((np.argmax(abs(hilbert(a)))-np.argmax(abs(hilbert(b))))*H),phase_fitting=False)

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_launch_stability import bound
    from traxis.defect_throughput_gpu import ThroughputScientificExecution as StructuredScientificExecution
    from traxis.defect_accelerated_time import burst_sources
    from traxis.local_time import polyphase_reconstruct
    from examples.defect_complete_study import verify_device
    bank={};rows=[];H=350e-6/58800;N=58800
    for defective in (False,True):
        if psutil.virtual_memory().available<1.5*2**30:raise MemoryError('Actual component headroom insufficient')
        p,cfg,_=component(1,defective);p.throughput_options=dict(layout=True,projection=True,force_layout=True,sparse_lift=True,sparse_min_dofs=400)
        if p.n>15000 or np.ptp(p.host_mesh.points_m[:,:2],axis=0).max()>.15000001:raise ValueError('Independent component guard')
        tag='defective' if defective else 'intact';folder=a.output/tag;folder.mkdir(exist_ok=True);solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));amp=np.array([1.,0.]);source=np.zeros(N+1);source[1]=1.;certificate=bound(p,a.output/'stability-cache');tick=time.perf_counter();engine=StructuredScientificExecution(p,part,H,source,amp,certificate,configuration=cfg,resolution=cfg['meshes'][0],local_backend='regional-reflection',temporal_receipt=dict(qualified=True,method='fourth',H_s=H),cache=a.output/'local-mass-cache',ratio=1,recording=cfg,record_directory=folder/'science');init=time.perf_counter()-tick
        with engine.stream:static=verify_device(p,part,engine.operator,1e-10);engine._one();engine.stream.synchronize();engine.u.fill(0.);engine.old.fill(0.);engine.counter.fill(0);engine.trace.fill(0.);engine.stream.begin_capture()
        with engine.stream:
            for _ in range(16):engine._one()
            graph=engine.stream.end_capture();engine.stream.synchronize();tick=time.perf_counter();count=0;last=tick
            while count<N:
                if N-count>=16:graph.launch(stream=engine.stream);count+=16
                else:engine._one();count+=1
                if count%1024==0:engine.stream.synchronize()
                now=time.perf_counter()
                if now-last>15:print('INDEPENDENT COMPONENT',tag,count,'/',N,'ETA s',round((N-count)*(now-tick)/count,1),flush=True);last=now
            engine.stream.synchronize();elapsed=time.perf_counter()-tick;raw=cp.asnumpy(engine.trace)
        if not np.isfinite(raw).all():raise ArithmeticError('Nonfinite bounded component')
        actual,corrected=burst_sources(cfg,N,H);signals={}
        for f in actual:
            q=polyphase_reconstruct(raw[None]*p.cap[None,None,:],corrected[f]);v=q/p.cap;v[:,0]=actual[f];charge=p.cap[0]*actual[f]-q[:,0];signals[f]=(v,charge);dest=folder/f'{f//1000}khz';dest.mkdir(exist_ok=True);np.savez_compressed(dest/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=v,driven_charge_c=charge)
        bank[tag]=signals;rows.append(dict(case=tag,n=p.n,steps=N,H_s=H,initialization_s=init,propagation_s=elapsed,static=static,backend=engine.operator.owner.report,device_live_bytes=cp.get_default_memory_pool().used_bytes(),host_rss_bytes=psutil.Process().memory_info().rss));save(a.output/'timings.json',dict(rows=rows,scope='Independent 150x50-mm component at n=1, physical 7x0.2-mm PZT, not production spatial discretization',full_plate_steps=0,runpod_operations=0));engine.close();solver.close();p.close();del engine,p,solver,part;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    results=[]
    for f in range(50000,300001,50000):
        refs={}
        for tag in ('intact','defective'):
            with np.load(a.reference/tag/f'{f//1000}khz'/'waveforms.npz',allow_pickle=False) as z:
                if not np.array_equal(z['time_s'],np.arange(N+1)*H):raise ValueError('Identical reference time grid required')
                refs[tag]=(z['voltage_v'].copy(),z['driven_charge_c'].copy())
        for tag in ('intact','defective','defect-induced'):
            if tag=='defect-induced':v=bank['defective'][f][0]-bank['intact'][f][0];q=bank['defective'][f][1]-bank['intact'][f][1];ref=refs['defective'][0]-refs['intact'][0];qr=refs['defective'][1]-refs['intact'][1]
            else:v,q=bank[tag][f];ref,qr=refs[tag]
            results.append(dict(frequency_hz=f,observable=tag,voltage=metrics(v[:,1],ref[:,1]),driven_charge=metrics(q,qr),phase=phase_metrics(v[:,1],ref[:,1],H)))
    worst=max(max(r['voltage']['raw_percent'],r['voltage']['envelope_percent'],r['voltage']['wiggle_percent'],r['driven_charge']['raw_percent']) for r in results);save(a.output/'qualification.json',dict(rows=results,worst_percent=worst,passed=worst<.1,recording_s=350e-6,no_fitting_or_time_interpolation=True,full_plate_steps=0,runpod_operations=0))
    if worst>=.1:raise ArithmeticError('Preferred component waveform gate failed')

if __name__=='__main__':main()
