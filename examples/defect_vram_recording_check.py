"""512-step <=6-mm recording/restart test, not plate propagation."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,copy,gc
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--fine-sectors',action='store_true');ap.add_argument('--fft-library-dir',type=Path);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    if a.fft_library_dir is not None:
        import ctypes
        fft_directory=os.add_dll_directory(str(a.fft_library_dir.resolve()));fft_dll=ctypes.WinDLL(str((a.fft_library_dir/'cufft64_11.dll').resolve()))
    import cupy as cp,h5py
    from traxis.defect_launch_geometry import build
    from traxis.defect_launch_stability import bound
    from examples.defect_acceleration_check import relative,save
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_scientific_recording import ScientificExecution,validate_journal
    from traxis.defect_accelerated_recording import AcceleratedScientificExecution
    from traxis.defect_vram_gpu import ResidentScientificExecution as StructuredScientificExecution
    from traxis.defect_accelerated_time import PolynomialScientificExecution,reconstructed_fields,burst_sources
    from traxis.local_time import polyphase_reconstruct
    cfg=json.loads(Path('configs/research/defect-h100-regional-two-mesh.json').read_bytes());cfg['geometry'].update(dimensions_m=[.006,.006],pzt_radius_m=.0001,patch_halfwidth_m=.0005,bulk_parent_spacing_m=.006,defect_diameter_m=.0004,defect_center_xy_m=[.003,.003]);cfg['ports'][0]['center_xy_m']=[.0015,.003];cfg['ports'][1]['center_xy_m']=[.0045,.003]
    resolution=dict(subdivisions=1,host_z_m=[0.,.0015,.003175],pzt_z_m=[0.,.0002])
    if a.fine_sectors:resolution['id']='fine'  # select factor algorithm only; still a 6-mm plumbing fixture
    cfg['throughput']=dict(layout=True,projection=True,sparse_lift=True,sparse_min_dofs=25000,async_snapshots=False);p=build(cfg,resolution);p.throughput_options=dict(layout=True,projection=True,force_layout=True);s=CompleteDefectSolver.from_plate(p);part=s.spatial_partition(fine=np.ones(p.n,bool));cert=bound(p,a.output/'stability-cache');H=min(1e-9,.25*cert['uniform_dt_cutoff_s']);N=512;source=np.zeros(N+1);source[1]=1.;amp=np.array([1.,0.])
    cfg['recording_s']=N*H;cfg['recording'].update(buffer_steps=64,roi_halfwidth_m=.002,roi_grid=5,line_nodes=5,full_state_interval_s=40*H,field_interval_s=H,animations=False)
    cfg['requested_dt_s']=H;save(a.output/'component-recording-config.json',dict(config=cfg,N=N,H_s=H,scope='6-mm plumbing fixture only'))
    features=dict(compact=True,tensor=False,mass_backend='local_inverse',mass_halo=4,mass_target=16,mass_cache=str(a.output/'mass-cache'));bank={};errors={}
    for method in ('structured',):
        for resume in ((False,) if method=='reference' else (False,True)):
            folder=a.output/(method+('-resumed' if resume else ''));science=folder/'phase-0/science';path=folder/'phase-0';kw=dict(ratio=1,recording=cfg,record_directory=science)
            def make():
                if method=='structured':return StructuredScientificExecution(p,part,H,source,amp,cert,configuration=cfg,resolution=resolution,cache=a.output/'structured-cache',temporal_receipt=dict(qualified=True,method='fourth',H_s=H),**kw)
                if method=='reference':return ScientificExecution(p,part,H,source,amp,cert,**kw)
                if method=='accelerated':return AcceleratedScientificExecution(p,part,H,source,amp,cert,features=features,**kw)
                return PolynomialScientificExecution(p,part,H,source,amp,cert,features=features,temporal_receipt=dict(qualified=True,method='fourth',H_s=H),**kw)
            engine=make()
            if resume:
                engine.run(path,component_only=True,max_chunks=3);engine.close();del engine;gc.collect();engine=make()
            v,cost=engine.run(path,component_only=True);x=cp.asnumpy(engine.u);engine.close();validate_journal(science/'linear-kernels.h5')
            with h5py.File(science/'linear-kernels.h5') as f:probes=f['linear_kernels'][:]
            if not resume:bank[method]=(v.copy(),x.copy(),probes.copy())
            else:
                ref=bank[method];errors[method+'_restart_voltage']=relative(v,ref[0]);errors[method+'_restart_state']=relative(x,ref[1]);errors[method+'_restart_fields']=relative(probes,ref[2])
            if method=='accelerated' and not resume:
                errors['exact_voltage']=relative(v,bank['reference'][0]);errors['exact_state']=relative(x,bank['reference'][1]);errors['exact_fields']=relative(probes,bank['reference'][2])
            if method=='structured' and not resume:
                actual,corrected=burst_sources(cfg,N,H);dest=reconstructed_fields(folder,actual,corrected,amp,p.cap,[0],H)
                original=dest.with_name('cpu-fields.h5');dest.rename(original)
                from traxis.defect_gpu_fft_post import reconstructed_fields as gpu_reconstructed
                dest=gpu_reconstructed(folder,actual,corrected,amp,p.cap,[0],H)
                with h5py.File(original) as old,h5py.File(dest) as new:
                    for freq in actual:
                        for key in ('displacement_m','velocity_m_s','electrode_charge_c'):
                            errors[f'gpu_{freq}_{key}']=relative(new[str(freq)][key][:],old[str(freq)][key][:])
                offset=json.loads((science/'probe-metadata.json').read_bytes())['charge_coupling_columns'][0]
                with h5py.File(dest) as f:
                    if not f.attrs['fourth_direct_charge_corrected']:raise AssertionError('Missing source correction marker')
                    for freq in actual:
                        motional=polyphase_reconstruct(probes[:,offset:offset+2][None],corrected[freq]);q=motional.copy();q[:,0]=p.cap[0]*actual[freq]-motional[:,0];q[:,1]=0.  # ideal open electrode has zero net free charge
                        # Original recorder's electrode-charge sign convention.
                        errors[f'charge_{freq}']=relative(f[str(freq)]['electrode_charge_c'][:],q)
    if max(errors.values())>2e-10:raise ArithmeticError(errors)
    save(a.output/'qualification.json',dict(errors=errors,steps=N,scope='6-mm component recording, graph replay, interruption/resume, all-six-frequency charge-source correction; not plate qualification',full_plate_simulations=0,runpod_operations=0));print(errors,flush=True);s.close();p.close()

if __name__=='__main__':main()
