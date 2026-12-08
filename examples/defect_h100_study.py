"""Inactive two-mesh manual workflow. No network/cloud/lifecycle operations.

--plan writes estimates only. --prepare performs actual destination assembly
and stability screening (zero steps). --execute-full-plate is the ONLY run.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,gc,json,hashlib,time,traceback,csv,subprocess,threading,signal,shutil
from pathlib import Path
import numpy as np
from traxis.defect_fullplate_runtime import atomic_npz,reconstruct_study
ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
def json_scalar(value):
    """Preserve numeric JSON types; do not stringify metrics or accept NaN."""
    if isinstance(value,np.bool_):return bool(value)
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.floating) and value.dtype.itemsize<=8:return float(value)
    raise TypeError(f'Unsupported JSON value: {type(value).__name__}')

def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(d,indent=2,allow_nan=False,default=json_scalar)+'\n',encoding='utf-8');os.replace(temp,p)
def manifest():
    # Complete code closure avoids a forgotten dependency invalidating reuse.
    return {p.relative_to(ROOT).as_posix():sha(p) for folder in ('traxis','examples') for p in sorted((ROOT/folder).glob('*.py'))}
def grid(cfg):
    N=int(np.ceil(cfg['recording_s']/cfg['requested_dt_s']/840))*840
    return N,cfg['recording_s']/N
def intact_key(cfg,mesh):
    physical=dict(geometry={k:v for k,v in cfg['geometry'].items() if not k.startswith('defect_')},
        host_material=cfg['host_material'],profile_sha256=sha(ROOT/cfg['material_profile']),ports=cfg['ports'],mesh=mesh,
        recording_s=cfg['recording_s'],requested_dt_s=cfg['requested_dt_s'],ratio=cfg['lts_ratio'],amplitude=cfg['drive_peak_parameter_v'],enabled=cfg['enabled'])
    return hashlib.sha256(json.dumps(physical,sort_keys=True).encode()).hexdigest()
def validate(cfg):
    if len(cfg['meshes'])!=2 or len({m['id'] for m in cfg['meshes']})!=2:raise ValueError('Exactly two spatial meshes required')
    if cfg['frequencies_hz']!=list(range(50000,300001,50000)):raise ValueError('All six frequencies required')
    if cfg['lts_ratio'] not in (1,2) or cfg['auto_start'] or cfg['automatic_additional_runs'] or cfg['automatic_pod_actions']:raise ValueError('Inactive LF2(1/2), no extra runs or pod actions')
    if len(cfg['ports'])<2 or sum(bool(p['driven']) for p in cfg['ports'])!=1:raise ValueError('One driven physical port plus receiver required')
    if any(cfg['enabled'][k] for k in ('pzt_reduction','thickness_reduction','causal_condensation','modal_fusion')):
        raise ValueError('This large body/layout lacks a <0.1% reduced-basis certificate; retained component alternatives cannot silently replace it')
    for m in cfg['meshes']:
        if Path(m['id']).name!=m['id'] or m['id'] in ('.','..'):raise ValueError('Safe unique mesh IDs required')
        if m['host_z_m'][0]!=0 or m['host_z_m'][-1]!=cfg['geometry']['thickness_m']:raise ValueError('Mesh changes thickness')
    if cfg['requested_dt_s']<=0 or cfg['recording_s']<=0:raise ValueError('Positive timing required')
    if cfg['mechanical_boundary']['type']!='free':raise ValueError('This plate convergence configuration uses physical free boundaries')


def plan(cfg):
    from traxis.defect_launch_geometry import topology_counts
    validate(cfg);N,H=grid(cfg);rows=[]
    for mesh in cfg['meshes']:
        counts=topology_counts(cfg,mesh);nodes=counts['host_nodes'];dofs=counts['mechanical_dofs']
        # Transparent scenario accounting, not an actual assembled allocation.
        scenario_scale=1. if mesh==cfg['meshes'][0] else 3.
        rows.append(dict(mesh=mesh['id'],topology=counts,
            counts_are_estimates=False,requested_dt_s=cfg['requested_dt_s'],actual_dt_s=H,steps=N,phase_propagations=cfg['lts_ratio'],
            host_range_gb=[nodes*20000/1e9,nodes*85000/1e9],device_range_gb=[dofs*4500/1e9,dofs*14000/1e9],
            probe_kernel_max_gb=(N+1)*(3*(cfg['recording']['roi_grid']**2+cfg['recording']['line_nodes'])+len(cfg['ports']))*8*cfg['lts_ratio']/1e9,
            full_state_max_gb=(cfg['recording_s']/cfg['recording']['full_state_interval_s']+1)*dofs*16*cfg['lts_ratio']/1e9,
            time_optimistic_h=N*cfg['lts_ratio']*.01*scenario_scale/3600,time_realistic_h=N*cfg['lts_ratio']*.035*scenario_scale/3600,time_conservative_h=N*cfg['lts_ratio']*.12*scenario_scale/3600))
    return dict(config=cfg,schedule=rows,spatial_resolutions=2,automatic_temporal_runs=0,automatic_intact_runs=0,
        hardware_fit_verified=False,estimates='Explicit coarse 10/35/120-ms and fine 30/105/360-ms whole-step H100 PCIe scenarios; not measured plate throughput or FP64 peak scaling',
        launch_inactive=True,production_defaults_changed=False,recording_s=cfg['recording_s'])


def prepare(cfg,out):
    from traxis.defect_launch_geometry import build
    from traxis.defect_launch_stability import bound,accept
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_scientific_recording import probe_plan
    from examples.defect_complete_study import memory_estimate
    import psutil
    validate(cfg);N,H=grid(cfg);receipt=json.loads((ROOT/cfg['temporal_receipt']).read_bytes())
    required_disk=50_000_000_000 if max(cfg['geometry']['dimensions_m'])>.1 else 100_000_000
    if shutil.disk_usage(out).free<required_disk:raise OSError(f'At least {required_disk/1e9:g} GB free disk required for this scientific archive')
    if receipt.get('ratio',1)!=cfg['lts_ratio']:raise ValueError('Temporal receipt does not cover this LTS ratio; preserve the original qualified reference workflow')
    if abs(receipt['H_s']-H)>H*1e-12:raise ValueError('Temporal receipt does not cover requested step')
    state=dict(config=cfg,manifest=manifest(),profile_sha256=sha(ROOT/cfg['material_profile']),temporal_sha256=sha(ROOT/cfg['temporal_receipt']),N=N,H_s=H,cases=[],full_plate_transients=0)
    if (out/'prepared.json').exists():
        old=json.loads((out/'prepared.json').read_bytes())
        if old['config']!=cfg or old['manifest']!=state['manifest']:raise ValueError('Existing preparation differs; choose new output folder')
        return old
    for mesh in cfg['meshes']:
        print('ASSEMBLY / STABILITY ONLY',mesh['id'],'zero time steps',flush=True);tick=time.perf_counter();p=build(cfg,mesh);assembly=time.perf_counter()-tick
        stage=time.perf_counter();solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool)) if cfg['lts_ratio']==1 else solver.spatial_partition();partition_s=time.perf_counter()-stage
        stage=time.perf_counter();certificate=bound(p,ROOT/'docs/evidence/defect-launch-preparation/stability-cache');decision=accept(H,certificate,receipt);screen_s=time.perf_counter()-stage
        R,metadata=probe_plan(p,cfg);memory=memory_estimate(p,part,N)
        memory['device_forecast_bytes']+=R.shape[0]*cfg['recording']['buffer_steps']*8+p.n*8*2
        memory['reconstruction_host_forecast_bytes']+=R.shape[0]*cfg['recording']['buffer_steps']*8*3
        memory['reconstruction_host_forecast_bytes']+=int(2**np.ceil(np.log2(2*N+1)))*32*16*8
        if memory['device_forecast_bytes']>cfg['device_budget_bytes']:raise MemoryError('Exact unchanged model exceeds declared H100 allocation forecast')
        if memory['host_resident_bytes']+memory['reconstruction_host_forecast_bytes']>cfg['host_budget_bytes']:raise MemoryError('Host RAM forecast exceeds target allocation')
        folder=out/'meshes'/mesh['id'];folder.mkdir(parents=True,exist_ok=True)
        atomic_npz(folder/'mesh.npz',host_points_m=p.host_mesh.points_m,host_cells=p.host_mesh.hexahedra,body_points_m=p.body_mesh.points_m,body_cells=p.body_mesh.hexahedra)
        row=dict(mesh=mesh['id'],n=p.n,mesh_sha256=sha(folder/'mesh.npz'),stability=certificate,decision=decision,memory=memory,assembly_s=assembly,partition=part.report,
            physical_volume_m3=p.host_tensor.volume_m3,report=p.report,probe_width=R.shape[0],probe_metadata=metadata,
            solver_partition_s=partition_s,stability_screening_s=screen_s,total_preparation_s=time.perf_counter()-tick)
        state['cases'].append(row);save(out/'preparation-checkpoint.json',state);solver.close();del solver,part,p,R;gc.collect()
    volume=[r['physical_volume_m3'] for r in state['cases']]
    if abs(volume[1]/volume[0]-1)>1e-8:raise ValueError('Two resolutions change physical geometry volume')
    save(out/'prepared.json',state);return state


class Telemetry:
    def __init__(self,path):self.path=Path(path);self.stop=threading.Event();self.thread=threading.Thread(target=self.worker,daemon=True)
    def worker(self):
        import psutil
        with self.path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['wall_unix_s','host_rss_bytes','gpu_telemetry_csv','error'])
            while not self.stop.is_set():
                try:
                    r=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    w.writerow([time.time(),psutil.Process().memory_info().rss,r.stdout.strip(),r.stderr.strip()]);f.flush()
                except Exception as e:w.writerow([time.time(),psutil.Process().memory_info().rss,'',str(e)]);f.flush()
                self.stop.wait(5)
    def __enter__(self):self.thread.start();return self
    def __exit__(self,*args):self.stop.set();self.thread.join(timeout=5)


def sources(cfg,N,H):
    t=np.arange(N*cfg['lts_ratio']+1)*H/cfg['lts_ratio'];return {f:np.where(t<=5/f,.5*(1-np.cos(2*np.pi*t/(5/f)))*np.sin(2*np.pi*f*t),0.) for f in cfg['frequencies_hz']}


def execute(state,out,ordinary=False):
    from traxis.defect_launch_geometry import build
    from traxis.defect_launch_stability import accept
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_scientific_recording import ScientificExecution
    from examples.defect_complete_study import verify_device
    import cupy as cp,psutil
    cfg=state['config'];N=state['N'];H=state['H_s'];src=sources(cfg,N,H);amp=np.zeros(len(cfg['ports']));amp[0]=cfg['drive_peak_parameter_v'];driven=[0]
    for mesh,row in zip(cfg['meshes'],state['cases']):
        folder=out/'runs'/mesh['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'complete.json').exists():
            done=json.loads((folder/'complete.json').read_bytes())
            if done['manifest']!=state['manifest']:raise ValueError('Completed result source differs')
            if all(sha(folder/p)==h for p,h in done['file_sha256'].items()):print('Completed mesh retained; zero repeated steps',mesh['id'],flush=True);continue
            raise ValueError('Completed result checksum failed')
        print('INITIALIZING',mesh['id'],'geometry, exact assembly and cached mass/electrical factors; zero steps yet',flush=True)
        if sha(out/'meshes'/mesh['id']/'mesh.npz')!=row['mesh_sha256']:raise ValueError('Prepared mesh corrupted')
        tick=time.perf_counter();p=build(cfg,mesh);solver=CompleteDefectSolver.from_plate(p,native_gpu=not ordinary)
        part=solver.spatial_partition(fine=np.ones(p.n,bool)) if cfg['lts_ratio']==1 else solver.spatial_partition()
        accept(H,row['stability'],json.loads((ROOT/cfg['temporal_receipt']).read_bytes()))
        free,total=cp.cuda.runtime.memGetInfo();estimate=row['memory']
        if estimate['device_forecast_bytes']>min(cfg['device_budget_bytes'],.85*free):raise MemoryError('Actual free GPU memory does not cover conservative workspace forecast')
        if estimate['reconstruction_host_forecast_bytes']>.8*psutil.virtual_memory().available:raise MemoryError('Insufficient actual host reconstruction memory')
        initialized=time.perf_counter()-tick;kernels=[];costs=[]
        save(folder/'operator-metadata.json',dict(caps_f=p.cap.tolist(),initialization_s=initialized,ports=cfg['ports'],H_s=H,N=N))
        with Telemetry(folder/'resource-telemetry.csv'):
            for phase in range(cfg['lts_ratio']):
                print('PROPAGATION',mesh['id'],'broadband kernel',phase+1,'of',cfg['lts_ratio'],flush=True)
                impulse=np.zeros(N*cfg['lts_ratio']+1);impulse[phase+1]=1.
                engine=ScientificExecution(p,part,H,impulse,amp,row['stability'],ratio=cfg['lts_ratio'],native=not ordinary,
                    budget_bytes=cfg['device_budget_bytes'],recording=cfg,record_directory=folder/f'phase-{phase}'/'science')
                try:
                    check=verify_device(p,part,engine.operator,1e-10);save(folder/f'static-gpu-{phase}.json',check)
                    v,cost=engine.run(folder/f'phase-{phase}',execute_full_plate=True,checkpoint_seconds=cfg['checkpoint_seconds'],label=f'{mesh["id"]} phase {phase+1}/{cfg["lts_ratio"]}')
                    if not cost['complete']:raise ArithmeticError('Incomplete phase; no reconstruction or acceptance')
                    kernels.append(v);costs.append(cost)
                finally:
                    engine.close();del engine;gc.collect()
        tick=time.perf_counter();waves=reconstruct_study(np.asarray(kernels),src,amp,driven)
        checksums={}
        for f,v in waves.items():
            path=folder/f'{f//1000}khz'/'waveforms.npz';path.parent.mkdir(exist_ok=True)
            atomic_npz(path,time_s=np.arange(N+1)*H,voltage_v=v);checksums[path.relative_to(folder).as_posix()]=sha(path)
            print(mesh['id'],f,'Hz saved; propagation stopwatch',sum(c['elapsed_execution_s'] for c in costs),'s',flush=True)
        from traxis.defect_scientific_post import reconstruct_probes
        reconstructed=reconstruct_probes(folder,src,cfg['lts_ratio'],amp,p.cap,driven,cfg['recording']['field_interval_s'])
        checksums[reconstructed.relative_to(folder).as_posix()]=sha(reconstructed)
        for phase in range(cfg['lts_ratio']):
            science=folder/f'phase-{phase}'/'science'
            for path in [*science.rglob('*.h5'),science/'linear-kernel-blocks/index.json']:
                if path.exists():checksums[path.relative_to(folder).as_posix()]=sha(path)
        save(folder/'complete.json',dict(complete=True,manifest=state['manifest'],file_sha256=checksums,initialization_s=initialized,
            reconstruction_and_record_processing_s=time.perf_counter()-tick,phase_costs=costs,memory=estimate,stability=row['stability'],caps_f=p.cap.tolist(),
            solver_configuration=cfg['enabled'],compatible_intact_key=intact_key(cfg,mesh),full_plate_accuracy_not_yet_validated=True))
        solver.close();del p,part,solver,kernels,waves;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    postprocess(state,out)


def postprocess(state,out,*,figures_runner=None):
    from examples.defect_complete_study import compare_all
    from traxis.defect_scientific_post import figures,geometry_and_snapshots,convergence_figures
    cfg=state['config'];H=state['H_s'];rows=[];accepted=True;tick=time.perf_counter();arrival_complete=True;arrival_pass=True;intact={};intact_note='No compatible intact archives supplied; no additional runs'
    recover_postprocessing(state,out)
    for mesh in cfg['meshes']:
        ref=cfg.get('compatible_intact_references',{}).get(mesh['id'])
        if ref:
            meta=json.loads((ROOT/ref['metadata']).read_bytes())
            if meta.get('compatible_intact_key')!=intact_key(cfg,mesh):intact_note='Supplied intact archive incompatible: geometry/material/ports/mesh/time/source/solver fingerprint';continue
            intact[mesh['id']]=ROOT/ref['directory']
    for f in cfg['frequencies_hz']:
        values=[]
        for mesh in cfg['meshes']:
            with np.load(out/'runs'/mesh['id']/f'{f//1000}khz'/'waveforms.npz') as z:values.append(z['voltage_v'].copy())
        # Fine mesh is the numerical comparison reference; no claim of truth.
        r=compare_all(values[1],values[0],cfg,H,H,f,out/'comparisons'/str(f));rows.append(r)
        for p in r['ports'].values():
            if p['included_in_acceptance']:
                ok=all(p[k] is not None and p[k]<1. for k in ('raw_voltage_difference_percent','normalized_wiggle_difference_percent','envelope_l2_percent'))
                accepted &= ok
                for a in p['arrivals'].values():
                    if not a.get('reliable'):arrival_complete=False
                    elif a.get('error_percent') is None or a['error_percent']>=1.:arrival_pass=False
                print(f,'Hz waveform',p['raw_voltage_difference_percent'],'% envelope',p['envelope_l2_percent'],'% wiggle',p['normalized_wiggle_difference_percent'],'%',flush=True)
                print('Pearson raw',p['correlation'],'envelope',p['envelope_pearson'],flush=True)
                for mode,a in p['arrivals'].items():print(mode,'arrival difference us',a.get('difference_us'),'error %',a.get('error_percent'),'reliable',a.get('reliable'),flush=True)
        if len(intact)==2:
            defect=[]
            for mesh,v in zip(cfg['meshes'],values):
                path=intact[mesh['id']]/f'{f//1000}khz'/'waveforms.npz'
                with np.load(path) as z:
                    if not np.array_equal(z['time_s'],np.arange(len(v))*H):raise ValueError('Intact reference time grid differs')
                    defect.append(v-z['voltage_v'])
            compare_all(defect[1],defect[0],cfg,H,H,f,out/'defect-induced-comparisons'/str(f));intact_note='Compatible saved intact data reused, no new propagation'
    summary=dict(spatial_waveform_agreement_below_1_percent=bool(accepted),arrival_checks_complete=arrival_complete,arrival_agreement_below_1_percent=bool(arrival_pass) if arrival_complete else None,
        fully_resolved_convergence=bool(accepted and arrival_complete and arrival_pass),comparisons=rows,additional_runs_scheduled=False,
        temporal_scope='All-mode small-component receipt plus band dispersion; whole-layout temporal error is not established by spatial agreement',
        defect_induced_comparison=intact_note,
        postprocessing_s=time.perf_counter()-tick,reference_label='Fine numerical mesh, not experimental ground truth')
    save(out/'all-results.json',summary)
    lines=[f'Spatial agreement below 1%: {accepted}',f'Exactly two mesh resolutions; no extra runs.', 'Frequency Hz | port | raw L2 % | envelope L2 % | wiggle L2 % | Pearson']
    for r in rows:
        for name,p in r['ports'].items():
            lines.append(' | '.join(map(str,[r['frequency_hz'],name,p['raw_voltage_difference_percent'],p['envelope_l2_percent'],p['normalized_wiggle_difference_percent'],p['correlation']])))
            for mode,a in p['arrivals'].items():lines.append(f"{r['frequency_hz']} Hz {name} {mode}: arrival difference {a.get('difference_us')} us; error {a.get('error_percent')}%; reliable={a.get('reliable')}")
    (out/'all-results.txt').write_text('\n'.join(lines)+'\n');(figures_runner or figures)(out,cfg);geometry_and_snapshots(out,cfg);convergence_figures(out,summary)
    summary['postprocessing_including_figures_s']=time.perf_counter()-tick;save(out/'all-results.json',summary)
    entries={p.relative_to(out).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in out.rglob('*') if p.is_file() and p.name!='results-manifest.json'}
    save(out/'results-manifest.json',dict(complete=True,files=entries,automatic_pod_actions=False))


def recover_postprocessing(state,out):
    """Rebuild derived signals/fields from completed kernels, never propagate."""
    import h5py
    from traxis.defect_scientific_post import reconstruct_probes
    from traxis.defect_scientific_recording import validate_journal
    cfg=state['config'];N=state['N'];H=state['H_s'];src=sources(cfg,N,H);amp=np.zeros(len(cfg['ports']));amp[0]=cfg['drive_peak_parameter_v']
    for mesh in cfg['meshes']:
        folder=out/'runs'/mesh['id'];metadata=json.loads((folder/'operator-metadata.json').read_bytes());kernels=[]
        for phase in range(cfg['lts_ratio']):
            path=folder/f'phase-{phase}';status=json.loads((path/'status.json').read_bytes())
            if not status['complete'] or status['completed_steps']!=N or abs(status['H_s']-H)>H*1e-12:raise ValueError('Cannot postprocess an unfinished or mismatched propagation')
            validate_journal(path/'science'/'linear-kernels.h5')
            with np.load(path/'waveforms.npz') as z:kernels.append(z['waveform_v'].copy())
        if any(not (folder/f'{f//1000}khz'/'waveforms.npz').exists() for f in src):
            waves=reconstruct_study(np.asarray(kernels),src,amp,[0])
            for f,v in waves.items():
                dest=folder/f'{f//1000}khz';dest.mkdir(exist_ok=True);atomic_npz(dest/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=v)
        fields=folder/'reconstructed-fields.h5';complete=False
        if fields.exists():
            try:
                with h5py.File(fields) as f:complete=bool(f.attrs.get('complete',False))
            except OSError:pass
        if not complete:reconstruct_probes(folder,src,cfg['lts_ratio'],amp,metadata['caps_f'],[0],cfg['recording']['field_interval_s'])


def main():
    def interrupted(signum,frame):raise KeyboardInterrupt('Termination requested; committing completed GPU state and recording blocks')
    signal.signal(signal.SIGTERM,interrupted)
    p=argparse.ArgumentParser(__doc__);p.add_argument('--config',type=Path,default=ROOT/'configs/research/defect-h100-two-mesh.json');p.add_argument('--output',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True)
    for name in ('plan','prepare','execute-full-plate','postprocess'):group.add_argument('--'+name,action='store_true')
    p.add_argument('--ordinary-gpu',action='store_true');a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);cfg=json.loads(a.config.read_bytes());validate(cfg)
    try:
        if a.plan:save(out/'offline-plan.json',plan(cfg));print(json.dumps(plan(cfg),indent=2))
        elif a.prepare:prepare(cfg,out)
        else:
            state=json.loads((out/'prepared.json').read_bytes())
            if state['config']!=cfg or (not a.postprocess and state['manifest']!=manifest()) or state['profile_sha256']!=sha(ROOT/cfg['material_profile']) or state['temporal_sha256']!=sha(ROOT/cfg['temporal_receipt']):raise ValueError('Source/configuration/profile/temporal receipt changed; preserve old results and use new output folder')
            if a.postprocess:postprocess(state,out)
            else:execute(state,out,a.ordinary_gpu)
    except BaseException as exc:
        save(out/f'failure-{time.time_ns()}.json',dict(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc),traceback=traceback.format_exc(),completed_data_preserved=True,automatic_pod_actions=False));raise


if __name__=='__main__':main()
