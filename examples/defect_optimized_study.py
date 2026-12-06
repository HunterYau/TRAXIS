"""Inactive optimized two-mesh workflow; no network or pod controls.

Plan is algebra only. Prepare assembles/screens, with ZERO time steps.
Only the explicit --execute-full-plate option initiates propagation.
The original defect_h100_study and all original integrators remain intact.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,time,gc,shutil,traceback,signal,hashlib
from pathlib import Path
import numpy as np
from examples import defect_h100_study as reference
from examples.defect_h100_study import ROOT,save,sha,manifest,grid,intact_key,Telemetry
from traxis.defect_fullplate_runtime import atomic_npz,reconstruct_study

def validate(cfg):
    reference.validate(cfg)
    if cfg['lts_ratio']!=1:raise ValueError('Optimized uniform profile only; retained original supports LTS')
    method=cfg['integration']['method']
    if method not in ('lf2','fourth','cheb4'):raise ValueError('Explicit qualified integration method required')
    if cfg['optimization']['mass_storage']!='float64':raise ValueError('Selected profile requires FP64 storage and accumulation')
    cfg['enabled']['optimized_configuration_sha256']=hashlib.sha256(json.dumps(dict(integration=cfg['integration'],optimization=cfg['optimization']),sort_keys=True).encode()).hexdigest()

def decision(cfg,H,certificate):
    receipt=json.loads((ROOT/cfg['temporal_receipt']).read_bytes())
    if cfg['integration']['method']=='lf2':
        from traxis.defect_launch_stability import accept
        return accept(H,certificate,receipt)
    from traxis.defect_accelerated_time import accepted_step
    return accepted_step(H,certificate,receipt,**cfg['integration'])

def source_pair(cfg,N,H):
    if cfg['integration']['method']=='lf2':
        s=reference.sources(cfg,N,H);return s,s
    from traxis.defect_accelerated_time import burst_sources
    return burst_sources(cfg,N,H)

def archive_sources(cfg,N,H,out):
    actual,forcing=source_pair(cfg,N,H);path=out/'source-signals.npz'
    atomic_npz(path,time_s=np.arange(N+1)*H,**{f'actual_{f}_v':v for f,v in actual.items()},**{f'forcing_{f}_v':v for f,v in forcing.items()})
    return sha(path)

def archived_sources(state,out):
    path=out/'source-signals.npz'
    if sha(path)!=state['source_sha256']:raise ValueError('Archived actual/numerical source arrays corrupted')
    with np.load(path,allow_pickle=False) as z:
        expected=np.arange(state['N']+1)*state['H_s']
        if not np.array_equal(z['time_s'],expected):raise ValueError('Archived source time grid differs')
        actual={f:z[f'actual_{f}_v'].copy() for f in state['config']['frequencies_hz']};forcing={f:z[f'forcing_{f}_v'].copy() for f in actual}
    return actual,forcing

def plan(cfg):
    from traxis.defect_launch_geometry import topology_counts
    validate(cfg);N,H=grid(cfg);rows=[]
    for mesh in cfg['meshes']:
        c=topology_counts(cfg,mesh);d=c['mechanical_dofs'];scale=d/143937
        # Actual local complete n=4, 143937-DOF accelerated action 10.49 ms.
        # H100 factors are explicitly conditional, not measured plate rates.
        actions=1 if cfg['integration']['method']=='lf2' else (2 if cfg['integration']['method']=='fourth' else cfg['integration']['stages'])
        local_linear_s=.01049197*scale*actions*N
        rows.append(dict(mesh=mesh['id'],counts=c,H_s=H,steps=N,operator_actions_per_step=actions,
            conditional_propagation_h=dict(optimistic=local_linear_s/4.5/3600,realistic=local_linear_s/3/3600,conservative=local_linear_s/1.5/3600),
            projected_device_gb_range=[d*2000/1e9,d*6500/1e9],projected_host_gb_range=[d*18000/1e9,d*45000/1e9],
            raw_probe_gb=(N+1)*(3*(cfg['recording']['roi_grid']**2+cfg['recording']['line_nodes'])+len(cfg['ports']))*8/1e9,
            full_state_gb=(cfg['recording_s']/cfg['recording']['full_state_interval_s']+1)*d*16/1e9))
    return dict(schedule=rows,launch_inactive=True,exactly_two_meshes=True,automatic_extra_runs=False,full_plate_accuracy_verified=False,
        prediction_basis='Measured RTX3060Ti n=4 component action, linear DOF extrapolation, conditional H100 speed ratios 4.5/3/1.5. H100 PCIe bandwidth is approximately 4.46 times the RTX3060Ti; the selected mass solve is bandwidth-sensitive. These are scenarios, not measured plate rates; CPU initialization/recording/postprocessing are additional. Destination preparation verifies memory.',
        source_configuration=cfg)

def mass_preflight(p,cache,options):
    """CPU-only replacement-factor certification/cache; no device or steps."""
    from traxis.defect_local_inverse_mass import local_inverse
    from traxis.defect_substructured_mass import scalar_coordinates
    from traxis.defect_accelerated_gpu import leaf_identity
    ids=[leaf_identity(a) for a in p.mass]
    if len(set(ids))!=1:raise ValueError('Mass factors differ by Cartesian component')
    leaf=p.mass[0];xy=scalar_coordinates(p);rows=[];total=0
    factors=[('core',leaf.matrix,xy[leaf.reference.retained[leaf.core]],3)]
    factors.extend((f'plane-{j}',a.a,xy[a.ids[:,0]],3*(a.ids.shape[1]+int(leaf.by_part.get(j) is not None))) for j,a in enumerate(leaf.reference.parts))
    for name,A,x,nrhs in factors:
        if name!='core' and A.shape[0]<=2048:
            size=A.shape[0]**2*8+A.shape[0]*nrhs*8*4;report=dict(bounded_dense_inverse=True,n=A.shape[0],FP64=True)
        else:
            a,b,scale,report=local_inverse(A,x,halo=options['mass_halo'],target=options['mass_target'],storage=options['mass_storage'],cache=cache)
            size=12*(a.nnz+b.nnz)+8*(a.shape[0]+1)*2+A.shape[0]*nrhs*8*8;del a,b,scale
        total+=size;rows.append(dict(name=name,device_bytes=size,nrhs=nrhs,report=report))
    return dict(rows=rows,factor_device_bytes=total,Cartesian_identity_sha256=ids[0],actual_mass_matrices_certified=True)

def prepare(cfg,out):
    from traxis.defect_launch_geometry import build
    from traxis.defect_launch_stability import bound
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_scientific_recording import probe_plan
    from traxis.defect_extruded_optimization import sparse_bytes
    import psutil
    validate(cfg);N,H=grid(cfg);state=dict(config=cfg,manifest=manifest(),profile_sha256=sha(ROOT/cfg['material_profile']),temporal_sha256=sha(ROOT/cfg['temporal_receipt']),N=N,H_s=H,cases=[],full_plate_transients=0)
    if (out/'prepared.json').exists():
        old=json.loads((out/'prepared.json').read_bytes())
        if old['config']!=cfg or old['manifest']!=state['manifest']:raise ValueError('Preparation differs; preserve it and choose another output folder')
        return old
    if shutil.disk_usage(out).free<(50e9 if max(cfg['geometry']['dimensions_m'])>.1 else 100e6):raise OSError('Insufficient archive/cache disk headroom before assembly')
    state['source_sha256']=archive_sources(cfg,N,H,out)
    for mesh in cfg['meshes']:
        print('ASSEMBLY / MASS CERTIFICATE / STABILITY ONLY',mesh['id'],'zero time steps',flush=True);tick=time.perf_counter();p=build(cfg,mesh);assembly=time.perf_counter()-tick
        solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));stage=time.perf_counter();certificate=bound(p,ROOT/'docs/evidence/defect-launch-preparation/stability-cache');accepted=decision(cfg,H,certificate);screen=time.perf_counter()-stage
        print('STABILITY ACCEPTED',mesh['id'],cfg['integration']['method'],'H ns',H*1e9,'score',accepted['score'],'cutoff',accepted['threshold'],'unchanged step',flush=True)
        mass=mass_preflight(p,out/'mass-cache',cfg['optimization']);R,metadata=probe_plan(p,cfg)
        electric=64*sum(f.nnz for f in p.electrical.factors)
        device=int(1.35*(mass['factor_device_bytes']+electric+2*sum(sparse_bytes(a) for a in (p.k,p.bi,p.g))+p.n*8*40+(N+1)*len(p.maps)*8+R.shape[0]*cfg['recording']['buffer_steps']*8))
        reconstruction=int(2**np.ceil(np.log2(2*N+1))*32*16*8+R.shape[0]*cfg['recording']['buffer_steps']*24)
        memory=dict(device_forecast_bytes=device,host_resident_bytes=psutil.Process().memory_info().rss,reconstruction_host_forecast_bytes=reconstruction,qualification='Actual replacement-factor sizes plus 35% device allowance; native-library workspace checked on device')
        if device>cfg['device_budget_bytes'] or memory['host_resident_bytes']+reconstruction>cfg['host_budget_bytes']:raise MemoryError('Prepared exact configuration exceeds target budget; no resolution or precision reduction')
        folder=out/'meshes'/mesh['id'];folder.mkdir(parents=True,exist_ok=True);atomic_npz(folder/'mesh.npz',host_points_m=p.host_mesh.points_m,host_cells=p.host_mesh.hexahedra,body_points_m=p.body_mesh.points_m,body_cells=p.body_mesh.hexahedra)
        row=dict(mesh=mesh['id'],n=p.n,mesh_sha256=sha(folder/'mesh.npz'),stability=certificate,decision=accepted,memory=memory,mass=mass,assembly_s=assembly,stability_screening_s=screen,physical_volume_m3=p.host_tensor.volume_m3,probe_metadata=metadata,partition=part.report,total_preparation_s=time.perf_counter()-tick)
        state['cases'].append(row);save(out/'preparation-checkpoint.json',state);solver.close();p.close();del solver,p,part,R;gc.collect()
    if abs(state['cases'][1]['physical_volume_m3']/state['cases'][0]['physical_volume_m3']-1)>1e-8:raise ArithmeticError('Meshes change physical geometry')
    save(out/'prepared.json',state);return state

def reconstruct(state,out,p=None,*,field_reconstructor=None):
    """Recover derived data only, using the ACTUAL integrator forcing."""
    import h5py
    from traxis.defect_scientific_recording import validate_journal
    cfg=state['config'];N=state['N'];H=state['H_s'];physical,forcing=archived_sources(state,out);amp=np.zeros(len(cfg['ports']));amp[0]=cfg['drive_peak_parameter_v']
    for mesh in cfg['meshes']:
        folder=out/'runs'/mesh['id']
        if not (folder/'operator-metadata.json').exists():continue
        meta=json.loads((folder/'operator-metadata.json').read_bytes());phase=folder/'phase-0';status=json.loads((phase/'status.json').read_bytes())
        if not status['complete'] or status['completed_steps']!=N or status['H_s']!=H or meta['N']!=N or meta['H_s']!=H or meta['integration']!=cfg['integration']:raise ValueError('Incomplete or mismatched propagation cannot be postprocessed')
        done_path=folder/'complete.json';done=json.loads(done_path.read_bytes()) if done_path.exists() else None
        derived={f'{f//1000}khz/waveforms.npz' for f in physical}|{'reconstructed-fields.h5'};invalid=set()
        if done:
            for rel,h in done['file_sha256'].items():
                if not (folder/rel).exists() or sha(folder/rel)!=h:
                    if rel not in derived:raise ValueError('Committed physical kernel/checkpoint corrupted; preserve it for investigation: '+rel)
                    invalid.add(rel)
            for rel in invalid:
                path=folder/rel
                if path.exists():path.rename(path.with_name(path.stem+f'.invalid-preserved-{time.time_ns()}'+path.suffix))
        validate_journal(phase/'science/linear-kernels.h5')
        with np.load(phase/'waveforms.npz') as z:kernel=z['waveform_v'].copy()
        if any(not (folder/f'{f//1000}khz/waveforms.npz').exists() or f'{f//1000}khz/waveforms.npz' in invalid for f in physical):
            waves=reconstruct_study(kernel[None],forcing,amp,[0])
            for f,v in waves.items():
                v[:,0]=physical[f]*amp[0];dest=folder/f'{f//1000}khz';dest.mkdir(exist_ok=True);atomic_npz(dest/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=v)
        fields=folder/'reconstructed-fields.h5';complete=False
        if fields.exists() and 'reconstructed-fields.h5' not in invalid:
            with h5py.File(fields) as f:complete=bool(f.attrs.get('complete',False)) and (cfg['integration']['method']=='lf2' or bool(f.attrs.get('fourth_direct_charge_corrected',False)))
        if not complete:
            if cfg['integration']['method']=='lf2':
                from traxis.defect_scientific_post import reconstruct_probes
                reconstruct_probes(folder,forcing,1,amp,meta['caps_f'],[0],cfg['recording']['field_interval_s'])
            else:
                from traxis.defect_accelerated_time import reconstructed_fields
                (field_reconstructor or reconstructed_fields)(folder,physical,forcing,amp,meta['caps_f'],[0],cfg['recording']['field_interval_s'])
        if done and invalid:
            for rel in derived:done['file_sha256'][rel]=sha(folder/rel)
            done['derived_data_recovery_without_propagation']=True;save(done_path,done)

def execute(state,out):
    import cupy as cp,psutil
    from traxis.defect_launch_geometry import build
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_accelerated_recording import AcceleratedScientificExecution
    from traxis.defect_accelerated_time import PolynomialScientificExecution
    from examples.defect_complete_study import verify_device
    cfg=state['config'];N=state['N'];H=state['H_s'];amp=np.zeros(len(cfg['ports']));amp[0]=cfg['drive_peak_parameter_v'];receipt=json.loads((ROOT/cfg['temporal_receipt']).read_bytes())
    archived_sources(state,out)
    for mesh,row in zip(cfg['meshes'],state['cases']):
        folder=out/'runs'/mesh['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            done=json.loads((folder/'complete.json').read_bytes())
            if done['manifest']!=state['manifest'] or any(not (folder/k).exists() or sha(folder/k)!=v for k,v in done['file_sha256'].items()):raise ValueError('Completed archive mismatch')
            print('Reusing completed mesh; no repeated propagation',mesh['id'],flush=True);continue
        if sha(out/'meshes'/mesh['id']/'mesh.npz')!=row['mesh_sha256']:raise ValueError('Mesh archive corrupted')
        accepted=decision(cfg,H,row['stability']);print('STABILITY ACCEPTED',mesh['id'],cfg['integration']['method'],'H ns',H*1e9,'score',accepted['score'],'cutoff',accepted['threshold'],'unchanged step',flush=True);tick=time.perf_counter();p=build(cfg,mesh);solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));free,total=cp.cuda.runtime.memGetInfo()
        if row['memory']['device_forecast_bytes']>min(.85*free,cfg['device_budget_bytes']):raise MemoryError('Actual GPU headroom insufficient')
        if row['memory']['reconstruction_host_forecast_bytes']>.8*psutil.virtual_memory().available:raise MemoryError('Actual host headroom insufficient')
        impulse=np.zeros(N+1);impulse[1]=1.;features=dict(cfg['optimization'],mass_cache=str(out/'mass-cache'))
        kw=dict(features=features,ratio=1,recording=cfg,record_directory=folder/'phase-0/science',budget_bytes=cfg['device_budget_bytes'])
        engine=AcceleratedScientificExecution(p,part,H,impulse,amp,row['stability'],**kw) if cfg['integration']['method']=='lf2' else PolynomialScientificExecution(p,part,H,impulse,amp,row['stability'],temporal_receipt=receipt,**cfg['integration'],**kw)
        try:
            with engine.stream:check=verify_device(p,part,engine.operator,1e-10);engine.stream.synchronize()
            save(folder/'static-gpu.json',check);initialized=time.perf_counter()-tick
            save(folder/'operator-metadata.json',dict(caps_f=p.cap.tolist(),initialization_s=initialized,ports=cfg['ports'],H_s=H,N=N,actual_backend=engine.operator.owner.report,integration=cfg['integration'],stability_decision=accepted))
            with Telemetry(folder/'resource-telemetry.csv'):v,cost=engine.run(folder/'phase-0',execute_full_plate=True,checkpoint_seconds=cfg['checkpoint_seconds'],label=mesh['id'])
            if not cost['complete']:raise ArithmeticError('Incomplete propagation retained; no acceptance')
        finally:engine.close()
        tick=time.perf_counter();reconstruct(state,out)
        checksums={q.relative_to(folder).as_posix():sha(q) for q in folder.rglob('*') if q.is_file() and q.name not in ('complete.json','resource-telemetry.csv')}
        save(folder/'complete.json',dict(complete=True,manifest=state['manifest'],file_sha256=checksums,initialization_s=initialized,phase_costs=[cost],memory=row['memory'],stability=row['stability'],stability_decision=accepted,actual_backend=engine.operator.owner.report,caps_f=p.cap.tolist(),solver_configuration=cfg['enabled'],compatible_intact_key=intact_key(cfg,mesh),reconstruction_and_record_processing_s=time.perf_counter()-tick,full_plate_accuracy_not_yet_validated=True))
        solver.close();p.close();del engine,solver,p,part,v;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    reconstruct(state,out);reference.postprocess(state,out)

def main():
    def interrupted(signum,frame):raise KeyboardInterrupt('Committing completed state and scientific recording')
    signal.signal(signal.SIGTERM,interrupted)
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--config',type=Path,default=ROOT/'configs/research/defect-h100-optimized-two-mesh.json');ap.add_argument('--output',type=Path,required=True);g=ap.add_mutually_exclusive_group(required=True)
    for k in ('plan','prepare','execute-full-plate','postprocess'):g.add_argument('--'+k,action='store_true')
    a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);cfg=json.loads(a.config.read_bytes());validate(cfg)
    try:
        if a.plan:save(out/'offline-plan.json',plan(cfg));print(json.dumps(plan(cfg),indent=2));return
        if a.prepare:prepare(cfg,out);return
        state=json.loads((out/'prepared.json').read_bytes())
        if state['config']!=cfg or (not a.postprocess and state['manifest']!=manifest()) or state['profile_sha256']!=sha(ROOT/cfg['material_profile']) or state['temporal_sha256']!=sha(ROOT/cfg['temporal_receipt']):raise ValueError('Prepared sources/configuration/material/temporal receipt differ')
        if a.postprocess:reconstruct(state,out);reference.postprocess(state,out)
        else:execute(state,out)
    except BaseException as e:save(out/f'failure-{time.time_ns()}.json',dict(error=str(e),traceback=traceback.format_exc(),completed_data_preserved=True,automatic_pod_actions=False));raise

if __name__=='__main__':main()
