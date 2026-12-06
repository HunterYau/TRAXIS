"""Inactive manual regional study with opt-in exact setup/postprocessing reuse.

No networking, pod operations, automatic launching, extra simulations, or
changed time integration. Original regional entry point remains the fallback.
"""
import argparse,functools,json,signal,time,traceback
from pathlib import Path
from examples import defect_regional_study as regional
from examples import defect_optimized_study as previous
from examples.defect_h100_study import ROOT,save,manifest,sha
from traxis.defect_setup_reuse import build
from traxis.defect_shared_fft_post import reconstructed_fields
from traxis.defect_parallel_figures import figures
from traxis.defect_throughput_gpu import ThroughputScientificExecution


def postprocess(state,out,*,workers):
    previous.reference.postprocess(state,out,figures_runner=functools.partial(figures,workers=workers))
    from examples.defect_overhead_costs import collect
    collect(out)


def main():
    def interrupted(*args):raise KeyboardInterrupt('Preserving checkpoints, caches and scientific journals')
    signal.signal(signal.SIGTERM,interrupted);ap=argparse.ArgumentParser(__doc__);ap.add_argument('--config',type=Path,default=ROOT/'configs/research/defect-h100-throughput-two-mesh.json');ap.add_argument('--output',type=Path,required=True);g=ap.add_mutually_exclusive_group(required=True)
    for k in ('plan','prepare','execute-full-plate','postprocess'):g.add_argument('--'+k,action='store_true')
    ap.add_argument('--postprocess-workers',type=int,default=2)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True);cfg=json.loads(args.config.read_bytes());regional.validate(cfg)
    if cfg.get('throughput')!=dict(enabled=True,layout=True,projection=True,sparse_lift=True,sparse_min_dofs=25000,async_snapshots=False):raise ValueError('Qualified exact candidate profile required; asynchronous snapshots remain optional component research')
    builder=functools.partial(build,cache_directory=out/'setup-cache');reconstructor=functools.partial(previous.reconstruct,field_reconstructor=reconstructed_fields);postprocessor=functools.partial(postprocess,workers=args.postprocess_workers)
    try:
        if args.plan:
            p=regional.plan(cfg);p['forecast']=json.loads((ROOT/'docs/evidence/defect-throughput-qualification/forecast.json').read_bytes());p['throughput_profile']=dict(exact_GPU_layout=True,fused_four_sector_projection=True,sparse_lifts_for_large_patches=True,async_snapshots=False,full_plate_temporal_qualified=False);p['overhead_profile']=dict(preprocessing='exact batched forms, shared Cartesian factors, checked persistent arrays',reconstruction='shared real FFT + blocked HDF5',propagation_unchanged=True,stability_unchanged=True);save(out/'offline-plan.json',p);return
        if args.prepare:regional.prepare(cfg,out,builder=builder);return
        state=json.loads((out/'prepared.json').read_bytes())
        if state['config']!=cfg or (not args.postprocess and state['manifest']!=manifest()) or state['profile_sha256']!=sha(ROOT/cfg['material_profile']) or state['temporal_sha256']!=sha(ROOT/cfg['temporal_receipt']):raise ValueError('Prepared code/config/material/temporal receipt mismatch')
        if args.postprocess:reconstructor(state,out);postprocessor(state,out)
        else:regional.execute(state,out,builder=builder,reconstructor=reconstructor,postprocessor=postprocessor,execution_factory=ThroughputScientificExecution)
    except BaseException as e:save(out/f'failure-{time.time_ns()}.json',dict(error=str(e),traceback=traceback.format_exc(),completed_data_preserved=True,automatic_pod_actions=False));raise

if __name__=='__main__':main()
