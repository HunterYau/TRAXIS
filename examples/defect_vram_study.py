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
from traxis.defect_gpu_fft_post import reconstructed_fields
from traxis.defect_parallel_figures import figures
from traxis.defect_vram_gpu import ResidentScientificExecution


def postprocess(state,out,*,workers):
    previous.reference.postprocess(state,out,figures_runner=functools.partial(figures,workers=workers))
    from examples.defect_overhead_costs import collect
    collect(out)



def prepare(cfg,out,*,builder):
    # Reuse the unchanged mass/stability/geometry checks. Add actual dimensions
    # of the resident electrical cache to the destination memory gate.
    from traxis.gpu_resident_dielectric import storage_forecast
    from traxis.defect_launch_geometry import topology_counts
    from traxis.defect_run_integrity import stamp_cases
    state=regional.prepare(cfg,out,builder=builder,resume_preparation=True)
    for mesh,row in zip(cfg['meshes'],state['cases']):
        if row.get('vram_cache_preflight'):continue
        nz=2*(len(mesh['pzt_z_m'])-1)+1
        nodes=topology_counts(cfg,mesh)['pzt_nodes_each'];nx=nodes//nz
        extra=storage_forecast(nx,nz-2,len(cfg['ports']))
        row['memory']['reference_device_forecast_bytes']=row['memory']['device_forecast_bytes']
        row['memory']['device_forecast_bytes']+=int(1.35*extra)
        row['memory']['resident_electrical_additional_upper_bytes']=extra
        if row['memory']['device_forecast_bytes']>cfg['device_budget_bytes']:raise MemoryError('Resident cache exceeds unchanged destination budget')
        row['vram_cache_preflight']=True
    stamp_cases(state);save(out/'prepared.json',state);return state


def main():
    def interrupted(*args):raise KeyboardInterrupt('Preserving checkpoints, caches and scientific journals')
    signal.signal(signal.SIGTERM,interrupted);ap=argparse.ArgumentParser(__doc__);ap.add_argument('--config',type=Path,default=ROOT/'configs/research/defect-h100-vram-two-mesh.json');ap.add_argument('--output',type=Path,required=True);g=ap.add_mutually_exclusive_group(required=True)
    for k in ('plan','prepare','execute-full-plate','postprocess'):g.add_argument('--'+k,action='store_true')
    ap.add_argument('--postprocess-workers',type=int,default=2)
    args=ap.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True);cfg=json.loads(args.config.read_bytes());regional.validate(cfg)
    if cfg.get('throughput')!=dict(enabled=True,layout=True,projection=True,sparse_lift=True,sparse_min_dofs=25000,async_snapshots=False):raise ValueError('Qualified exact candidate profile required; asynchronous snapshots remain optional component research')
    if cfg.get('vram_profile')!=dict(enabled=True,resident_dielectric=True,electrical_variant='planes-fine_columns-coarse',inverse_setup='cpu',gpu_reconstruction=True,reconstruction_block_columns=64,reconstruction_budget_bytes=4*2**30):raise ValueError('Explicit qualified memory tradeoff profile required')
    builder=functools.partial(build,cache_directory=out/'setup-cache');field_reconstructor=functools.partial(reconstructed_fields,block_columns=cfg['vram_profile']['reconstruction_block_columns'],budget_bytes=cfg['vram_profile']['reconstruction_budget_bytes']);reconstructor=functools.partial(previous.reconstruct,field_reconstructor=field_reconstructor);postprocessor=functools.partial(postprocess,workers=args.postprocess_workers)
    try:
        if args.plan:
            p=regional.plan(cfg);p['forecast']=json.loads((ROOT/'docs/evidence/defect-vram-tradeoffs/forecast.json').read_bytes());p['vram_profile']=cfg['vram_profile'];p['throughput_profile']=dict(exact_GPU_layout=True,fused_four_sector_projection=True,sparse_lifts_for_large_patches=True,async_snapshots=False,full_plate_temporal_qualified=False);p['overhead_profile']=dict(preprocessing='exact batched forms, shared Cartesian factors, checked persistent arrays',reconstruction='shared real FFT + blocked HDF5',propagation_unchanged=True,stability_unchanged=True);save(out/'offline-plan.json',p);return
        if args.prepare:prepare(cfg,out,builder=builder);return
        state=json.loads((out/'prepared.json').read_bytes())
        from traxis.defect_run_integrity import validate_cases
        validate_cases(cfg,state)
        N,H=regional.grid(cfg)
        if state.get('N')!=N or state.get('H_s')!=H:raise ValueError('Prepared time grid differs from unchanged simulation configuration')
        if not all(r.get('vram_cache_preflight') for r in state['cases']):raise ValueError('Resident-cache memory preflight missing')
        if state['config']!=cfg or (not args.postprocess and state['manifest']!=manifest()) or state['profile_sha256']!=sha(ROOT/cfg['material_profile']) or state['temporal_sha256']!=sha(ROOT/cfg['temporal_receipt']):raise ValueError('Prepared code/config/material/temporal receipt mismatch')
        if args.postprocess:reconstructor(state,out);postprocessor(state,out)
        else:regional.execute(state,out,builder=builder,reconstructor=reconstructor,postprocessor=postprocessor,execution_factory=ResidentScientificExecution)
    except BaseException as e:save(out/f'failure-{time.time_ns()}.json',dict(error=str(e),traceback=traceback.format_exc(),completed_data_preserved=True,automatic_pod_actions=False));raise

if __name__=='__main__':main()
