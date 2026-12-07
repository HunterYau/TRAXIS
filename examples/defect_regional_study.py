"""Inactive manual two-mesh study with regional exact operator backend.

Reuses finalized source reconstruction, reporting, journaling and checkpoints.
Never connects to infrastructure. Only --execute-full-plate advances a plate.
"""
import argparse,json,time,gc,signal,traceback,hashlib,shutil
from pathlib import Path
import numpy as np
from traxis.defect_regional_gpu import selected_local_backend
from examples import defect_optimized_study as previous
from examples.defect_h100_study import ROOT,save,sha,manifest,grid,intact_key,Telemetry
from traxis.defect_fullplate_runtime import atomic_npz

def validate(cfg):
    previous.validate(cfg)
    if cfg['integration']['method']!='fourth' or cfg['structured_mass']['local_backend'] not in ('regional','regional-hybrid'):raise ValueError('Only qualified plain-fourth structured-mass profiles')
    if cfg['regional_operator']['stiffness']!='sumfactor' or not cfg['regional_operator']['blocked_tensor'] or cfg['regional_operator']['experimental_time_methods_enabled']:raise ValueError('Qualified exact regional profile only')
    if any(v not in ('regional-hybrid','regional-reflection') for v in cfg['regional_operator']['local_mass'].values()):raise ValueError('Explicit qualified local factors required')
    cfg['enabled']['regional_operator_sha256']=hashlib.sha256(json.dumps(cfg['regional_operator'],sort_keys=True).encode()).hexdigest()
    cfg['enabled']['structured_mass_sha256']=hashlib.sha256(json.dumps(cfg['structured_mass'],sort_keys=True).encode()).hexdigest()

def mass_preflight(ref,backend,cache):
    from traxis.defect_compact_inverse import prepare as compact
    # Independent global sparse residual verifies the auxiliary rectangle
    # and every exterior/patch connection on the actual assembled mesh.
    b=np.random.default_rng(106).normal(size=(ref.n,2));u=ref.solve(b)
    residual=float(np.linalg.norm(ref.A@u-b)/np.linalg.norm(b))
    if residual>2e-10:raise ArithmeticError('Actual assembled global mass does not match tensor/patch decomposition')
    rows=[];mass_bytes=ref.H.nbytes+sum(p.T.nbytes for p in ref.parts)+ref.background.n*3*8*10+ref.n*3*8*8;error=max(ref.report['roundoff_region_merge_bounds'])
    for j,p in enumerate(ref.parts):
        leaf=p.regional;coords=p.coordinates;factors=[('core',leaf.matrix,coords[leaf.reference.retained[leaf.core]],3)]
        factors.extend((f'plane-{k}',a.a,coords[a.ids[:,0]],3*(a.ids.shape[1]+int(leaf.by_part.get(k) is not None))) for k,a in enumerate(leaf.reference.parts))
        local=[]
        for name,A,xy,nrhs in factors:
            if backend=='regional-reflection':
                from traxis.defect_reflection_mass import reflection_blocks
                Q,inverses,r=reflection_blocks(A,xy,p.center);size=sum(a.nbytes for a in inverses)+A.shape[0]*nrhs*8*8+A.shape[0]*4*24;error=max(error,r['inverse_energy_error_bound']);del Q,inverses
            elif backend=='regional-hybrid' and A.shape[0]>2048:
                S,B,d,r=compact(A,xy,drop=1e-5,tolerance=1e-10,method='chebyshev',source_cache=cache,cache=cache);size=12*(S.nnz+B.nnz)+A.shape[0]*nrhs*8*12;error=max(error,r['analytic_relative_energy_error_upper']);del S,B,d
            else:
                if A.shape[0]>4096 or A.shape[0]**2*8>128*2**20:raise MemoryError('Local planar factor exceeds qualified explicit dense bound')
                size=A.shape[0]**2*8+A.shape[0]*nrhs*8*4;r=dict(n=A.shape[0],bounded_dense=True,FP64=True)
            mass_bytes+=size;local.append(dict(name=name,nrhs=nrhs,device_forecast_bytes=size,configuration=r))
        mass_bytes+=leaf.n*3*8*14;rows.append(dict(patch=j,interior_dofs=len(p.inside),factors=local))
    return dict(rows=rows,device_forecast_bytes=mass_bytes,inverse_energy_error_bound=error+max(ref.report['roundoff_region_merge_bounds']),global_sparse_mass_residual=residual,reference=ref.report,global_inverse_preconditioner_constructed=False)

def plan(cfg):
    from traxis.defect_launch_geometry import topology_counts
    validate(cfg);N,H=grid(cfg);path=ROOT/'docs/evidence/defect-regional-performance/forecast.json'
    return dict(config=cfg,schedule=[dict(mesh=m['id'],counts=topology_counts(cfg,m),steps=N,H_s=H,operator_actions=2*N) for m in cfg['meshes']],forecast=json.loads(path.read_bytes()) if path.exists() else None,launch_inactive=True,automatic_additional_runs=False,RunPod_operations=0,full_plate_accuracy_verified=False)

def prepare(cfg,out,*,builder=None,resume_preparation=False):
    from traxis.defect_launch_geometry import build
    from traxis.defect_launch_stability import bound
    from traxis.defect_capacitance_mass import from_plate
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_scientific_recording import probe_plan
    from traxis.defect_extruded_optimization import sparse_bytes
    from traxis.defect_targeted_gpu import stability_decision
    from traxis.defect_run_integrity import stamp_cases,validate_cases
    import psutil
    if builder is not None:build=builder
    validate(cfg);N,H=grid(cfg);state=dict(config=cfg,manifest=manifest(),profile_sha256=sha(ROOT/cfg['material_profile']),temporal_sha256=sha(ROOT/cfg['temporal_receipt']),N=N,H_s=H,cases=[],full_plate_transients=0,structured_preflight_verified=True)
    if (out/'prepared.json').exists():
        existing=json.loads((out/'prepared.json').read_bytes())
        if any(existing.get(key)!=state[key] for key in ('config','manifest','profile_sha256','temporal_sha256','N','H_s')):raise ValueError('Preserve previous preparation; use matching configuration, code, material, temporal receipt and grid')
        if resume_preparation:validate_cases(cfg,existing)
        return existing
    if shutil.disk_usage(out).free<(50e9 if max(cfg['geometry']['dimensions_m'])>.1 else 100e6):raise OSError('Insufficient scientific archive space')
    checkpoint=out/'preparation-checkpoint.json'
    if resume_preparation and checkpoint.exists():
        existing=json.loads(checkpoint.read_bytes())
        for key in ('config','manifest','profile_sha256','temporal_sha256','N','H_s'):
            if existing[key]!=state[key]:raise ValueError('Preparation checkpoint identity differs; preserve it and use a new output folder')
        validate_cases(cfg,existing,complete=False)
        for row in existing['cases']:
            if sha(out/'meshes'/row['mesh']/'mesh.npz')!=row['mesh_sha256']:raise ValueError('Cached preparation mesh archive corrupted')
        previous.archived_sources(existing,out);state=existing
    else:state['source_sha256']=previous.archive_sources(cfg,N,H,out)
    receipt=json.loads((ROOT/cfg['temporal_receipt']).read_bytes())
    for mesh in cfg['meshes']:
        if any(r['mesh']==mesh['id'] for r in state['cases']):
            print('Reusing verified preparation',mesh['id'],'zero repeated assembly or stability screening',flush=True);continue
        print('ASSEMBLY / EXACT STRUCTURED MASS / STABILITY ONLY',mesh['id'],'zero time steps',flush=True);tick=time.perf_counter();p=build(cfg,mesh);assembly=time.perf_counter()-tick;solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));stage=time.perf_counter();certificate=bound(p,ROOT/'docs/evidence/defect-launch-preparation/stability-cache');screen=time.perf_counter()-stage;stage=time.perf_counter();ref=from_plate(p,cfg,mesh,max_setup_bytes=cfg['host_budget_bytes']);mass=mass_preflight(ref,selected_local_backend(cfg,mesh),out/'local-mass-cache');mass_time=time.perf_counter()-stage;stage=time.perf_counter();from traxis.defect_regular_stencil import RectangularElastic,patch_corrections,verify_cpu_split
        rectangle=RectangularElastic(ref.background.axes,p.host_material,p.host_tensor.quadrature);patches,mechanical=patch_corrections(p,ref,rectangle);mechanical.update(verify_cpu_split(p,ref,rectangle,patches));mechanical['preflight_s']=time.perf_counter()-stage;mechanical['device_forecast_bytes']=mechanical['patch_stiffness_bytes']+ref.background.n*8*32+sum(len(q['ids'])*24 for q in patches);del patches;decision=stability_decision(H,certificate,receipt,inverse_error=mass['inverse_energy_error_bound']);R,meta=probe_plan(p,cfg)
        if any(a.nnz>np.iinfo(np.int32).max for a in (p.k,p.bi,p.g)):raise MemoryError('Unqualified CSR index range')
        electrical=64*sum(f.nnz for f in p.electrical.factors);device=int(1.35*(mass['device_forecast_bytes']+electrical+mechanical['device_forecast_bytes']+2*sum(sparse_bytes(a) for a in (p.bi,p.g))+p.n*8*50+(N+1)*len(p.maps)*8+R.shape[0]*cfg['recording']['buffer_steps']*8));reconstruction=int(2**np.ceil(np.log2(2*N+1))*32*16*8+R.shape[0]*cfg['recording']['buffer_steps']*24);memory=dict(device_forecast_bytes=device,host_resident_bytes=psutil.Process().memory_info().rss,reconstruction_host_forecast_bytes=reconstruction,qualification='Actual factor dimensions/local inverse nonzeros + 35% allowance, native workspaces checked on destination')
        if device>cfg['device_budget_bytes'] or memory['host_resident_bytes']+reconstruction>cfg['host_budget_bytes']:raise MemoryError('No qualified fit; no resolution or precision reduction')
        folder=out/'meshes'/mesh['id'];folder.mkdir(parents=True,exist_ok=True);atomic_npz(folder/'mesh.npz',host_points_m=p.host_mesh.points_m,host_cells=p.host_mesh.hexahedra,body_points_m=p.body_mesh.points_m,body_cells=p.body_mesh.hexahedra);state['cases'].append(dict(mesh=mesh['id'],n=p.n,mesh_sha256=sha(folder/'mesh.npz'),stability=certificate,decision=decision,memory=memory,mass=mass,mechanical=mechanical,assembly_s=assembly,initialization_profile=p.report,stability_screening_s=screen,structured_mass_preprocessing_s=mass_time,physical_volume_m3=p.host_tensor.volume_m3,probe_metadata=meta,partition=part.report,total_preparation_s=time.perf_counter()-tick));stamp_cases(state);save(out/'preparation-checkpoint.json',state);solver.close();p.close();del p,solver,part,ref,R;gc.collect()
    if abs(state['cases'][1]['physical_volume_m3']/state['cases'][0]['physical_volume_m3']-1)>1e-8:raise ArithmeticError('Spatial meshes change physical volume')
    # JSON normalization makes fresh and reused receipts identical (some
    # analytical topology metadata contain tuples before serialization).
    state=json.loads(json.dumps(state));save(out/'prepared.json',state);return state

def execute(state,out,*,builder=None,reconstructor=None,postprocessor=None,execution_factory=None):
    import cupy as cp,psutil
    from traxis.defect_launch_geometry import build
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_regional_gpu import RegionalScientificExecution as StructuredScientificExecution
    from examples.defect_complete_study import verify_device
    if execution_factory is not None:StructuredScientificExecution=execution_factory
    if not state.get('structured_preflight_verified'):raise ValueError('Structured two-mesh preflight missing')
    if builder is not None:build=builder
    reconstruct=reconstructor or previous.reconstruct
    postprocess=postprocessor or previous.reference.postprocess
    cfg=state['config'];N=state['N'];H=state['H_s'];amp=np.zeros(len(cfg['ports']));amp[0]=cfg['drive_peak_parameter_v'];receipt=json.loads((ROOT/cfg['temporal_receipt']).read_bytes());previous.archived_sources(state,out)
    for mesh,row in zip(cfg['meshes'],state['cases']):
        folder=out/'runs'/mesh['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            done=json.loads((folder/'complete.json').read_bytes())
            if done['manifest']!=state['manifest'] or any(not (folder/k).exists() or sha(folder/k)!=v for k,v in done['file_sha256'].items()):raise ValueError('Completed archive mismatch')
            print('Reusing completed mesh; no repeated propagation',mesh['id'],flush=True);continue
        if sha(out/'meshes'/mesh['id']/'mesh.npz')!=row['mesh_sha256']:raise ValueError('Mesh archive corrupted')
        if row['memory']['device_forecast_bytes']>min(.85*cp.cuda.runtime.memGetInfo()[0],cfg['device_budget_bytes']) or row['memory']['reconstruction_host_forecast_bytes']>.8*psutil.virtual_memory().available:raise MemoryError('Actual destination memory headroom insufficient')
        tick=time.perf_counter();p=build(cfg,mesh);solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));impulse=np.zeros(N+1);impulse[1]=1.;engine=StructuredScientificExecution(p,part,H,impulse,amp,row['stability'],configuration=cfg,resolution=mesh,temporal_receipt=receipt,local_backend=selected_local_backend(cfg,mesh),cache=out/'local-mass-cache',ratio=1,recording=cfg,record_directory=folder/'phase-0/science',budget_bytes=cfg['device_budget_bytes']);accepted=engine.stability['integrator_decision'];print('STABILITY ACCEPTED',mesh['id'],'H ns',H*1e9,'score',accepted['score'],'cutoff',accepted['threshold'],'unchanged step',flush=True)
        try:
            with engine.stream:check=verify_device(p,part,engine.operator,1e-10);engine.stream.synchronize()
            save(folder/'static-gpu.json',check);initialized=time.perf_counter()-tick;backend=engine.operator.owner.report;save(folder/'operator-metadata.json',dict(caps_f=p.cap.tolist(),initialization_s=initialized,initialization_profile=p.report,ports=cfg['ports'],H_s=H,N=N,actual_backend=backend,integration=cfg['integration'],stability_decision=accepted))
            with Telemetry(folder/'resource-telemetry.csv'):v,cost=engine.run(folder/'phase-0',execute_full_plate=True,checkpoint_seconds=cfg['checkpoint_seconds'],label=mesh['id'])
            if not cost['complete']:raise ArithmeticError('Incomplete propagation preserved; no acceptance')
        finally:engine.close()
        stage=time.perf_counter();reconstruct(state,out);checksums={q.relative_to(folder).as_posix():sha(q) for q in folder.rglob('*') if q.is_file() and q.name not in ('complete.json','resource-telemetry.csv')};save(folder/'complete.json',dict(complete=True,manifest=state['manifest'],file_sha256=checksums,initialization_s=initialized,phase_costs=[cost],memory=row['memory'],stability=row['stability'],stability_decision=accepted,actual_backend=backend,caps_f=p.cap.tolist(),solver_configuration=cfg['enabled'],compatible_intact_key=intact_key(cfg,mesh),reconstruction_and_record_processing_s=time.perf_counter()-stage,full_plate_accuracy_not_yet_validated=True));solver.close();p.close();del engine,p,solver,part,v;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    reconstruct(state,out);postprocess(state,out)

def main():
    def interrupted(signum,frame):raise KeyboardInterrupt('Preserving committed states and scientific recording')
    signal.signal(signal.SIGTERM,interrupted);ap=argparse.ArgumentParser(__doc__);ap.add_argument('--config',type=Path,default=ROOT/'configs/research/defect-h100-regional-two-mesh.json');ap.add_argument('--output',type=Path,required=True);g=ap.add_mutually_exclusive_group(required=True)
    for k in ('plan','prepare','execute-full-plate','postprocess'):g.add_argument('--'+k,action='store_true')
    a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);cfg=json.loads(a.config.read_bytes());validate(cfg)
    try:
        if a.plan:save(out/'offline-plan.json',plan(cfg));return
        if a.prepare:prepare(cfg,out);return
        state=json.loads((out/'prepared.json').read_bytes())
        if state['config']!=cfg or (not a.postprocess and state['manifest']!=manifest()) or state['profile_sha256']!=sha(ROOT/cfg['material_profile']) or state['temporal_sha256']!=sha(ROOT/cfg['temporal_receipt']):raise ValueError('Prepared code/configuration/material/receipt differ')
        if a.postprocess:previous.reconstruct(state,out);previous.reference.postprocess(state,out)
        else:execute(state,out)
    except BaseException as e:save(out/f'failure-{time.time_ns()}.json',dict(error=str(e),traceback=traceback.format_exc(),completed_data_preserved=True,automatic_pod_actions=False));raise

if __name__=='__main__':main()
