"""Full-duration LOCAL component electrode qualification; NEVER a plate run.

Hard independent 150x50-mm, <=15k-DOF, <=350-us guard. Four component kernels
(intact/defective, exact/accelerated) reconstruct six real Hann excitations.
Each completed component is saved/reused. No cloud or production launcher.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,time,gc,hashlib
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.cuda_root,args.output)
    import cupy as cp
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_scientific_recording import ScientificExecution
    from traxis.defect_accelerated_recording import AcceleratedScientificExecution
    from traxis.defect_launch_stability import bound
    from traxis.local_time import polyphase_reconstruct
    from traxis.signal_comparison import waveform_metrics
    from examples.defect_h100_study import grid,sources
    all_results={};schedule=[]
    for defective in (False,True):
        p,cfg,assembly=component(1,defective);cfg['recording_s']=350e-6;cfg['requested_dt_s']=2e-9;cfg['recording']['buffer_steps']=4096
        if p.n>15000 or np.max(np.ptp(p.host_mesh.points_m[:,:2],axis=0))>.15000001:raise MemoryError('Component-only size guard')
        N,H=grid(cfg);source=np.zeros(N+1);source[1]=1.;amp=np.array([1.,0.]);src=sources(cfg,N,H);s=CompleteDefectSolver.from_plate(p);part=s.spatial_partition(fine=np.ones(p.n,bool));cert=bound(p,args.output/'stability-cache')
        for accelerated in (False,True):
            name=('defective' if defective else 'intact')+('-accelerated' if accelerated else '-reference');folder=args.output/name;folder.mkdir(parents=True,exist_ok=True)
            fingerprint=hashlib.sha256(p.k.data.tobytes()+p.m.data.tobytes()+str((N,H,accelerated)).encode()+Path(__file__).read_bytes()+Path('traxis/defect_accelerated_gpu.py').read_bytes()+Path('traxis/defect_local_inverse_mass.py').read_bytes()).hexdigest()
            archive=folder/'complete.npz';metadata=folder/'complete.json'
            if archive.exists() and metadata.exists() and json.loads(metadata.read_bytes())['fingerprint']==fingerprint:
                with np.load(archive) as z:raw=z['raw_mechanical_voltage_v'].copy()
                elapsed=json.loads(metadata.read_bytes())['propagation_s'];print('Reused completed component',name,flush=True)
            else:
                kw=dict(ratio=1,recording=cfg,record_directory=folder/'science')
                tick=time.perf_counter()
                engine=AcceleratedScientificExecution(p,part,H,source,amp,cert,features=dict(compact=True,tensor=False,mass_backend='local_inverse',mass_halo=4,mass_target=16),**kw) if accelerated else ScientificExecution(p,part,H,source,amp,cert,**kw)
                initialization=time.perf_counter()-tick
                with engine.stream:
                    # Compile/warm library kernels using a zero state, then
                    # reset; physical qualification begins with zero ICs.
                    engine._one();engine.stream.synchronize();engine.u.fill(0.);engine.old.fill(0.);engine.trace.fill(0.);engine.counter.fill(0)
                    engine.stream.begin_capture()
                    for _ in range(16):engine._one()
                    graph=engine.stream.end_capture();engine.stream.synchronize();start=time.perf_counter();last=start;completed=0
                    while completed<N:
                        if N-completed>=16:graph.launch(stream=engine.stream);completed+=16
                        else:engine._one();completed+=1
                        if completed%1024==0:engine.stream.synchronize()
                        now=time.perf_counter()
                        if now-last>15:
                            engine.stream.synchronize();dt=now-start;eta=(N-completed)*dt/completed;print('LOCAL COMPONENT',name,f'{completed}/{N} {100*completed/N:.1f}% stopwatch {dt:.1f}s ETA {eta:.1f}s',flush=True);last=now
                    engine.stream.synchronize();elapsed=time.perf_counter()-start;raw=cp.asnumpy(engine.trace)
                    if not np.isfinite(raw).all():raise ArithmeticError('Nonfinite component trace')
                np.savez_compressed(archive,raw_mechanical_voltage_v=raw,time_s=np.arange(N+1)*H,caps_f=p.cap)
                save(metadata,dict(fingerprint=fingerprint,propagation_s=elapsed,initialization_s=initialization,steps=N,H_s=H,mechanical_dofs=p.n,pzt_nodes=len(p.body_mesh.points_m),backend=engine.operator.owner.report,full_plate_simulation=False))
                engine.close();del engine;gc.collect();cp.get_default_memory_pool().free_all_blocks()
            signals={}
            for f,burst in src.items():
                motional=polyphase_reconstruct(raw[None]*p.cap[None,None,:],burst)
                voltage=motional/p.cap;voltage[:,0]=burst
                charge=np.zeros_like(voltage);charge[:,0]=p.cap[0]*burst-motional[:,0]
                signals[f]=(voltage,charge);dest=folder/f'{f//1000}khz';dest.mkdir(exist_ok=True);np.savez_compressed(dest/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=voltage,driven_charge_c=charge[:,0],motional_charge_c=motional)
            all_results[name]=signals;schedule.append(dict(case=name,propagation_s=elapsed))
            save(args.output/'schedule.json',dict(scope='350-us independent current-geometry coarse component, not a full plate',completed=schedule,full_plate_simulations=0,runpod_operations=0))
        s.close();p.close();del s,p,part;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    rows=[]
    for f in range(50000,300001,50000):
        for observable in ('intact','defective','defect-induced'):
            values=[]
            for tag in ('reference','accelerated'):
                if observable=='defect-induced':a=all_results['defective-'+tag][f];b=all_results['intact-'+tag][f];values.append((a[0]-b[0],a[1]-b[1]))
                else:values.append(all_results[observable+'-'+tag][f])
            voltage_error=relative(values[1][0][:,1],values[0][0][:,1])*100;charge_error=relative(values[1][1][:,0],values[0][1][:,0])*100
            rows.append(dict(frequency_hz=f,observable=observable,receiver_voltage_error_percent=voltage_error,driven_charge_error_percent=charge_error))
    worst=max(max(r['receiver_voltage_error_percent'],r['driven_charge_error_percent']) for r in rows)
    save(args.output/'summary.json',dict(rows=rows,worst_percent=worst,passed=worst<.1,schedule=schedule,recording_s=350e-6,scope='Independent 150x50-mm component; PZT physical geometry retained, n=1 PZT discretization; not plate or fine spatial qualification',full_plate_simulations=0,runpod_operations=0))
    print('Full-duration COMPONENT qualification',worst,'%',flush=True)
    if worst>=.1:raise ArithmeticError('Component waveform accuracy gate failed')


if __name__=='__main__':main()
