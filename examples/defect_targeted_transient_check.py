"""350-us independent <=15k-DOF component; never a production plate.

Compares to already saved same-step fourth-order signals, not rerun references.
Optional exact symmetry comparison uses full-body charge=2*half-body charge.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save

def metrics(a,b):
    from scipy.signal import hilbert
    norm=lambda x,y:100*relative(x,y)
    ea=np.abs(hilbert(a));eb=np.abs(hilbert(b));sa=max(float(np.max(ea)),1e-100);sb=max(float(np.max(eb)),1e-100)
    # Wiggle is normalized raw carrier with no phase/delay fitting.
    return dict(raw_percent=norm(a,b),envelope_percent=norm(ea,eb),wiggle_percent=norm(a/sa,b/sb),pearson=float(np.corrcoef(a,b)[0,1]),amplitude_norm_ratio=float(np.linalg.norm(a)/np.linalg.norm(b)))

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--reference',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--half',action='store_true');ap.add_argument('--tolerance',type=float,default=1e-8);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_targeted_gpu import TargetedScientificExecution
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_launch_stability import bound
    from traxis.defect_accelerated_recording import AcceleratedScientificExecution
    from traxis.defect_accelerated_time import burst_sources
    from traxis.local_time import polyphase_reconstruct
    from traxis.defect_symmetric_component import symmetric_plate
    from traxis.config import Material
    from traxis.piezoelectric import PiezoMaterial,read_profile
    root=Path(__file__).resolve().parents[1];bank={};rows=[];H=350e-6/58800;N=58800
    for defective in (False,True):
        p,cfg,_=component(1,defective);R=None
        if a.half:
            full=p;p,R=symmetric_plate(full.host_mesh,full.body_mesh,Material(**cfg['host_material']),PiezoMaterial.from_profile(read_profile(root/cfg['material_profile'])),cfg['ports'],plane=.025);full.close();del full;gc.collect()
        if p.n>15000 or np.ptp(p.host_mesh.points_m[:,:2],axis=0).max()>.15000001:raise MemoryError('Independent component domain/DOF guard')
        tag='defective' if defective else 'intact';folder=a.output/tag;folder.mkdir(exist_ok=True);solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));amp=np.array([1.,0.]);source=np.zeros(N+1);source[1]=1.;certificate=bound(p,a.output/'stability-cache');tick=time.perf_counter()
        engine=TargetedScientificExecution(p,part,H,source,amp,certificate,tolerance=a.tolerance,cache=a.output/'mass-cache',temporal_receipt=dict(qualified=True,method='fourth',H_s=H),ratio=1,recording=cfg,record_directory=folder/'science');op=engine.operator;accepted=engine.stability['integrator_decision'];init=time.perf_counter()-tick
        with engine.stream:
            engine._one();engine.stream.synchronize();engine.u.fill(0.);engine.old.fill(0.);engine.counter.fill(0);engine.trace.fill(0.)
            engine.stream.begin_capture()
            for _ in range(16):engine._one()
            graph=engine.stream.end_capture();engine.stream.synchronize();tick=time.perf_counter();count=0;last=tick
            while count<N:
                if N-count>=16:graph.launch(stream=engine.stream);count+=16
                else:engine._one();count+=1
                if count%1024==0:engine.stream.synchronize()
                now=time.perf_counter()
                if now-last>15:print('BOUNDED COMPONENT',tag,'half',a.half,count,'/',N,'ETA s',round((N-count)*(now-tick)/count,1),flush=True);last=now
            engine.stream.synchronize();elapsed=time.perf_counter()-tick;raw=cp.asnumpy(engine.trace)
        if not np.isfinite(raw).all():raise ArithmeticError('Nonfinite component waveform')
        actual,corrected=burst_sources(cfg,N,H);signals={};scale=2. if a.half else 1.
        for f in actual:
            q=polyphase_reconstruct(raw[None]*p.cap[None,None,:],corrected[f]);v=q/p.cap;v[:,0]=actual[f];charge=scale*(p.cap[0]*actual[f]-q[:,0]);signals[f]=(v,charge);dest=folder/f'{f//1000}khz';dest.mkdir(exist_ok=True);np.savez_compressed(dest/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=v,driven_charge_c=charge,motional_charge_c=scale*q)
        bank[tag]=signals;rows.append(dict(case=tag,n=p.n,half=a.half,tolerance=a.tolerance,steps=N,H_s=H,propagation_s=elapsed,initialization_s=init,backend=op.owner.report,stability=accepted,live_gpu_bytes=cp.get_default_memory_pool().used_bytes(),host_rss_bytes=psutil.Process().memory_info().rss));save(a.output/'timings.json',dict(rows=rows,full_plate_simulations=0,runpod_operations=0))
        print('COMPLETED COMPONENT',tag,elapsed,'seconds',flush=True);engine.close();solver.close();p.close();del engine,solver,p,part,op,R;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    out=[]
    for f in range(50000,300001,50000):
        refs={}
        for tag in ('intact','defective'):
            with np.load(a.reference/(tag+'-fourth')/f'{f//1000}khz'/'waveforms.npz') as z:
                if not np.array_equal(z['time_s'],np.arange(N+1)*H):raise ValueError('Exact same time grid required, no interpolation')
                refs[tag]=(z['voltage_v'].copy(),z['driven_charge_c'].copy())
        for tag in ('intact','defective','defect-induced'):
            if tag=='defect-induced':v=bank['defective'][f][0]-bank['intact'][f][0];q=bank['defective'][f][1]-bank['intact'][f][1];ref=refs['defective'][0]-refs['intact'][0];qr=refs['defective'][1]-refs['intact'][1]
            else:v,q=bank[tag][f];ref,qr=refs[tag]
            out.append(dict(frequency_hz=f,observable=tag,voltage=metrics(v[:,1],ref[:,1]),driven_charge=metrics(q,qr)))
    worst=max(max(r['voltage']['raw_percent'],r['voltage']['envelope_percent'],r['voltage']['wiggle_percent'],r['driven_charge']['raw_percent']) for r in out);save(a.output/'summary.json',dict(rows=out,worst_percent=worst,passed=worst<.1,scope='Independent 150x50-mm component, 7mm physical PZT but n=1 discretization, not finalized production mesh',same_time_grid=True,no_phase_or_amplitude_fitting=True,full_plate_simulations=0,runpod_operations=0))
    if worst>=.1:raise ArithmeticError('Component waveform accuracy gate failed')

if __name__=='__main__':main()
