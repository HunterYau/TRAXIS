"""Tiny independent recorder/restart fixture, plus isolated output-cost test."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import save,relative

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,h5py
    from traxis.defect_launch_geometry import build
    from traxis.defect_launch_stability import bound
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_targeted_gpu import TargetedScientificExecution
    from traxis.defect_scientific_recording import validate_journal
    from traxis.defect_accelerated_time import burst_sources,reconstructed_fields
    from traxis.local_time import polyphase_reconstruct
    cfg=json.loads(Path('configs/research/defect-h100-targeted-two-mesh.json').read_bytes());cfg['geometry'].update(dimensions_m=[.006,.006],pzt_radius_m=.0001,patch_halfwidth_m=.0005,bulk_parent_spacing_m=.006,defect_diameter_m=.0004,defect_center_xy_m=[.003,.003]);cfg['ports'][0]['center_xy_m']=[.0015,.003];cfg['ports'][1]['center_xy_m']=[.0045,.003]
    p=build(cfg,dict(subdivisions=1,host_z_m=[0.,.0015,.003175],pzt_z_m=[0.,.0002]));s=CompleteDefectSolver.from_plate(p);part=s.spatial_partition(fine=np.ones(p.n,bool));certificate=bound(p,a.output/'cache');H=min(1e-9,.25*certificate['uniform_dt_cutoff_s']);N=512;source=np.zeros(N+1);source[1]=1.;amp=np.array([1.,0.]);cfg['recording_s']=N*H;cfg['recording'].update(buffer_steps=64,roi_halfwidth_m=.002,roi_grid=5,line_nodes=5,full_state_interval_s=40*H,field_interval_s=H,animations=False);saved=None;errors={};timings=[]
    for resume in (False,True):
        folder=a.output/('resumed' if resume else 'continuous');science=folder/'phase-0/science';path=folder/'phase-0'
        def make():return TargetedScientificExecution(p,part,H,source,amp,certificate,tolerance=1e-10,cache=a.output/'mass-cache',temporal_receipt=dict(qualified=True,method='fourth',H_s=H),ratio=1,recording=cfg,record_directory=science)
        engine=make()
        if resume:engine.run(path,component_only=True,max_chunks=3);engine.close();del engine;gc.collect();engine=make()
        v,cost=engine.run(path,component_only=True);x=cp.asnumpy(engine.u);engine.close();validate_journal(science/'linear-kernels.h5')
        with h5py.File(science/'linear-kernels.h5') as z:probes=z['linear_kernels'][:]
        if not resume:saved=(v.copy(),x.copy(),probes.copy())
        else:errors.update(restart_voltage=relative(v,saved[0]),restart_state=relative(x,saved[1]),restart_probes=relative(probes,saved[2]))
        actual,corrected=burst_sources(cfg,N,H);dest=reconstructed_fields(folder,actual,corrected,amp,p.cap,[0],H);offset=json.loads((science/'probe-metadata.json').read_bytes())['charge_coupling_columns'][0]
        with h5py.File(dest) as z:
            for f in actual:
                motional=polyphase_reconstruct(probes[:,offset:offset+2][None],corrected[f]);q=motional.copy();q[:,0]=p.cap[0]*actual[f]-motional[:,0];q[:,1]=0.;errors[f'charge_{resume}_{f}']=relative(z[str(f)]['electrode_charge_c'][:],q)
        timings.append(dict(resumed=resume,cost=cost))
    if max(errors.values())>2e-10:raise ArithmeticError(('Recorder/restart/source failure',errors))
    # Isolated output costs, NOT a physical wavefield. Never used for figures.
    costs=[]
    for byte_count in (2**20,8*2**20,80*2**20):
        data=cp.zeros(byte_count//8,dtype=cp.float64);cp.cuda.Stream.null.synchronize();samples=[]
        for _ in range(5):
            tick=time.perf_counter();host=cp.asnumpy(data);samples.append(time.perf_counter()-tick)
        costs.append(dict(payload_bytes=byte_count,median_D2H_s=float(np.median(samples)),GB_s=byte_count/np.median(samples)/1e9,scope='Synthetic zero array transport only; no scientific data'))
        del data,host;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    save(a.output/'qualification.json',dict(errors=errors,timings=timings,transfer_costs=costs,steps=N,scope='6-mm plumbing-only fixture, not physical plate qualification',full_plate_simulations=0,runpod_operations=0));print('RECORD/RESTART',errors,flush=True);s.close();p.close()

if __name__=='__main__':main()
