"""Inactive two-mesh targeted profile, retaining the finalized workflow.

Only --execute-full-plate advances the production model, on a later manual
launch. No networking or remote controls. Old optimized study is a fallback.
"""
import argparse,json,time,gc,signal,traceback,hashlib
from pathlib import Path
import numpy as np
from examples import defect_optimized_study as old
from examples.defect_h100_study import ROOT,save,sha,manifest,grid,intact_key,Telemetry

def validate(cfg):
    old.validate(cfg);target=cfg['targeted_mass']
    if target['tolerance'] not in (1e-10,1e-8) or target['fused']:raise ValueError('Only independently qualified inverse profiles; fused path is not selected')
    if cfg['integration']['method']!='fourth':raise ValueError('Targeted launch profile qualified with plain fourth-order only')
    cfg['enabled']['targeted_mass_sha256']=hashlib.sha256(json.dumps(target,sort_keys=True).encode()).hexdigest()

def prepare(cfg,out):
    """Reuse unchanged assembly, caches, memory estimates and certificates."""
    from traxis.defect_targeted_gpu import stability_decision
    state=old.prepare(cfg,out);receipt=json.loads((ROOT/cfg['temporal_receipt']).read_bytes())
    for row in state['cases']:
        # Every actual factor is also checked before GPU propagation. Here
        # use the conservative REQUESTED maximum, not the smaller old bound.
        row['targeted_preflight_decision']=stability_decision(state['H_s'],row['stability'],receipt,inverse_error=cfg['targeted_mass']['tolerance'],**cfg['integration'])
    state['targeted_mass_preflight_verified']=True;save(out/'prepared.json',state);return state

def execute(state,out):
    import cupy as cp,psutil
    from traxis.defect_launch_geometry import build
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_targeted_gpu import TargetedScientificExecution
    from examples.defect_complete_study import verify_device
    if not state.get('targeted_mass_preflight_verified'):raise ValueError('Targeted two-mesh stability preflight missing; manually prepare first')
    cfg=state['config'];N=state['N'];H=state['H_s'];amp=np.zeros(len(cfg['ports']));amp[0]=cfg['drive_peak_parameter_v'];receipt=json.loads((ROOT/cfg['temporal_receipt']).read_bytes());old.archived_sources(state,out)
    for mesh,row in zip(cfg['meshes'],state['cases']):
        folder=out/'runs'/mesh['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            done=json.loads((folder/'complete.json').read_bytes())
            if done['manifest']!=state['manifest'] or any(not (folder/k).exists() or sha(folder/k)!=v for k,v in done['file_sha256'].items()):raise ValueError('Completed archive mismatch')
            print('Reusing completed mesh; no repeated propagation',mesh['id'],flush=True);continue
        if sha(out/'meshes'/mesh['id']/'mesh.npz')!=row['mesh_sha256']:raise ValueError('Mesh archive corrupted')
        old.decision(cfg,H,row['stability']);tick=time.perf_counter();p=build(cfg,mesh);solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));free,total=cp.cuda.runtime.memGetInfo()
        if row['memory']['device_forecast_bytes']>min(.85*free,cfg['device_budget_bytes']):raise MemoryError('Actual GPU headroom insufficient')
        if row['memory']['reconstruction_host_forecast_bytes']>.8*psutil.virtual_memory().available:raise MemoryError('Actual host headroom insufficient')
        impulse=np.zeros(N+1);impulse[1]=1.;engine=TargetedScientificExecution(p,part,H,impulse,amp,row['stability'],temporal_receipt=receipt,cache=out/'mass-cache',**cfg['targeted_mass'],**cfg['integration'],ratio=1,recording=cfg,record_directory=folder/'phase-0/science',budget_bytes=cfg['device_budget_bytes'])
        accepted=engine.stability['integrator_decision'];print('STABILITY ACCEPTED',mesh['id'],'H ns',H*1e9,'actual inverse allowance',accepted['mass_solve_allowance_relative'],'score',accepted['score'],'cutoff',accepted['threshold'],'no automatic halving',flush=True)
        try:
            with engine.stream:check=verify_device(p,part,engine.operator,1e-10);engine.stream.synchronize()
            save(folder/'static-gpu.json',check);initialized=time.perf_counter()-tick;backend=engine.operator.owner.report
            save(folder/'operator-metadata.json',dict(caps_f=p.cap.tolist(),initialization_s=initialized,ports=cfg['ports'],H_s=H,N=N,actual_backend=backend,integration=cfg['integration'],stability_decision=accepted))
            with Telemetry(folder/'resource-telemetry.csv'):v,cost=engine.run(folder/'phase-0',execute_full_plate=True,checkpoint_seconds=cfg['checkpoint_seconds'],label=mesh['id'])
            if not cost['complete']:raise ArithmeticError('Incomplete propagation retained; no acceptance')
        finally:engine.close()
        tick=time.perf_counter();old.reconstruct(state,out);checksums={q.relative_to(folder).as_posix():sha(q) for q in folder.rglob('*') if q.is_file() and q.name not in ('complete.json','resource-telemetry.csv')}
        save(folder/'complete.json',dict(complete=True,manifest=state['manifest'],file_sha256=checksums,initialization_s=initialized,phase_costs=[cost],memory=row['memory'],stability=row['stability'],stability_decision=accepted,actual_backend=backend,caps_f=p.cap.tolist(),solver_configuration=cfg['enabled'],compatible_intact_key=intact_key(cfg,mesh),reconstruction_and_record_processing_s=time.perf_counter()-tick,full_plate_accuracy_not_yet_validated=True))
        solver.close();p.close();del engine,solver,p,part,v;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    old.reconstruct(state,out);old.reference.postprocess(state,out)

def main():
    def interrupted(signum,frame):raise KeyboardInterrupt('Preserving completed state and scientific output')
    signal.signal(signal.SIGTERM,interrupted);ap=argparse.ArgumentParser(__doc__);ap.add_argument('--config',type=Path,default=ROOT/'configs/research/defect-h100-targeted-two-mesh.json');ap.add_argument('--output',type=Path,required=True);g=ap.add_mutually_exclusive_group(required=True)
    for k in ('plan','prepare','execute-full-plate','postprocess'):g.add_argument('--'+k,action='store_true')
    a=ap.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);cfg=json.loads(a.config.read_bytes());validate(cfg)
    try:
        if a.plan:
            # Old timing estimates deliberately remain identified as fallback;
            # the targeted report contains measured multi-size work modelling.
            result=old.plan(cfg);result['timing_profile']='Fallback estimates; see docs/defect-targeted-performance.md for targeted forecasts';save(out/'offline-plan.json',result);return
        if a.prepare:prepare(cfg,out);return
        state=json.loads((out/'prepared.json').read_bytes())
        if state['config']!=cfg or (not a.postprocess and state['manifest']!=manifest()) or state['profile_sha256']!=sha(ROOT/cfg['material_profile']) or state['temporal_sha256']!=sha(ROOT/cfg['temporal_receipt']):raise ValueError('Prepared sources/configuration/material/receipt differ; preserve old output')
        if a.postprocess:old.reconstruct(state,out);old.reference.postprocess(state,out)
        else:execute(state,out)
    except BaseException as e:save(out/f'failure-{time.time_ns()}.json',dict(error=str(e),traceback=traceback.format_exc(),completed_data_preserved=True,automatic_pod_actions=False));raise

if __name__=='__main__':main()
