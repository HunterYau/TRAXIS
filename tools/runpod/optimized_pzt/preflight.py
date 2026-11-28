"""Validate an unstarted full-plate plan; optional hardware query only."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))


def validate(root,gpu=False):
    from examples.optimized_pzt_convergence import load,sources,fixed_step_policy,screening_enabled
    p=load(Path(root)/'plan.json');s=p['settings']
    fixed=fixed_step_policy(s,p['profiles'])
    if p['sources']!=sources():raise ValueError('Source/configuration hashes differ from the prepared plan')
    if s['device_budget_bytes']>=80_000_000_000 or s['host_budget_bytes']>=251_000_000_000:raise ValueError('H100 PCIe/251 GB budgets exceeded')
    if s['temporal_target_percent']>=min(s['spatial_thresholds_percent'])/10:raise ValueError('Temporal error budget is too large')
    if p['automatic_pod_actions'] or s['auto_start'] or s['automatic_pod_actions']:raise ValueError('Automatic cloud operations are forbidden')
    if s['frequencies_hz']!=list(range(50000,300001,50000)):raise ValueError('Six frequencies required')
    result=dict(plan_valid=True,profiles=p['profiles'],meshes=[r['id'] for r in p['meshes']],full_simulations_started=0,
        projected_gpu_gib=[r['estimate']['estimated_gpu_peak_bytes']/2**30 for r in p['meshes']],
        full_system_accuracy_validated=False,full_system_stability_already_verified=False,
        stability_screening_enabled=screening_enabled(s),temporal_verification_enabled=not fixed)
    if gpu:
        from tools.runpod.fourth_order.preflight import check_gpu,plan
        import cupy as cp
        from examples.pzt_mesh_study import available_host_bytes
        result['hardware']=check_gpu(plan())
        free,_=cp.cuda.runtime.memGetInfo();host=available_host_bytes()
        for r in p['meshes']:
            if r['estimate']['estimated_gpu_peak_bytes']>.85*free:raise MemoryError('Actual H100 free VRAM below forecast with headroom')
            if r['estimate']['estimated_host_peak_bytes']>.85*host:raise MemoryError('Actual host allocation below forecast with headroom')
    return result


if __name__=='__main__':
    a=argparse.ArgumentParser(__doc__);a.add_argument('--root',type=Path,required=True);a.add_argument('--gpu',action='store_true');args=a.parse_args();print(json.dumps(validate(args.root,args.gpu),indent=2))
