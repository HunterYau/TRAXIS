"""Full-plate PZT mesh convergence with exact optimized and reference paths.

--prepare is metadata-only. Full GPU work occurs ONLY under explicit --run.
Old workflows/solvers are not edited or imported as auto-starting programs.
"""
import argparse,copy,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PHYSICS_FILES=['traxis/local_aluminum.py','traxis/spectral_partial.py','traxis/spectral_piezoelectric.py',
 'traxis/piezoelectric.py','traxis/quadratic_pzt_sparse.py','traxis/tensor_hex.py','configs/pzt/nce51-noliac-ver1404.json',
 'examples/pzt_local_time_study.py']


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');tmp.replace(path)


def load(path):return json.loads(Path(path).read_text())


def fixed_step_policy(settings,profiles):
    """Explicit user-selected comparison mode; never assert stability/accuracy."""
    policy=settings.get('execution_policy',{})
    if policy.get('mode','verified-convergence')!='fixed-step':
        if policy.get('stability_screening') is False or policy.get('temporal_verification') is False:
            raise ValueError('Disabled verification requires the explicit fixed-step mode')
        return False
    if not isinstance(policy.get('stability_screening'),bool) or policy.get('temporal_verification') is not False:
        raise ValueError('Fixed-step policy must declare screening and disable temporal reruns')
    if policy['stability_screening'] and (settings['stability'].get('checker')!='theoretical-cutoff' or settings['stability']['threshold']!=4.):
        raise ValueError('Screened fixed steps require the theoretical 4.0 cutoff')
    if settings['maximum_temporal_level']!=0:raise ValueError('Fixed-step mode has one pass per mesh')
    if settings['base_coarse_dt_s']!=policy['coarse_dt_s'] or policy['fine_dt_s']!=policy['coarse_dt_s']/2:
        raise ValueError('The requested fixed LTS pair must match the configured steps')
    if any(settings['profiles'][p]['method']!='lts2' or settings['profiles'][p]['step_multiplier']!=1 or settings['profiles'][p]['experimental'] for p in profiles):
        raise ValueError('Fixed-step mode is limited to the existing LTS2 pair')
    return True


def screening_enabled(settings):
    return settings.get('execution_policy',{}).get('stability_screening',True)


def selection_path(case,settings):
    return Path(case)/('fixed-step.json' if settings.get('execution_policy',{}).get('mode')=='fixed-step' else 'converged.json')


def sources():
    return {p.relative_to(ROOT).as_posix():sha(p) for folder in ('traxis','examples','configs') for p in (ROOT/folder).rglob('*') if p.suffix in ('.py','.json')}


def physical_key(c,row):
    fields=['plate_m','host_material','actuator_center_xy_m','receiver_center_xy_m','disk_radius_m','disk_thickness_m','material_profile','mesh','local_aluminum_refinement']
    values={k:c[k] for k in fields};values['mesh']={k:c['mesh'][k] for k in ('cells','order')}
    return digest(dict(configuration=values,pzt={k:row[k] for k in ('radial','angular','thickness')},physics={p:sha(ROOT/p) for p in PHYSICS_FILES}))


def layout_mesh(c):
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout
    from traxis.local_aluminum import LocalMesh
    layout=make_layout(Plate(*c['plate_m']),tuple(c['mesh']['cells']),c['mesh']['order'],max_dofs=32_000_000,max_device_mib=6144,max_host_mib=4096)
    q=c['local_aluminum_refinement'];mesh=LocalMesh(layout,Material(**c['host_material']),[c['actuator_center_xy_m'],c['receiver_center_xy_m']],
        patch_width_m=q['patch_width_m'],cells_per_patch_axis=q['cells_per_patch_axis'])
    return layout,mesh


def forecast(c,row,mesh,layout,settings):
    from traxis.spectral_piezoelectric import disk_mesh
    from traxis.pzt_receiver import DiskGeometry
    data=disk_mesh(DiskGeometry(tuple(c['actuator_center_xy_m']),c['disk_radius_m'],c['disk_thickness_m'],'top',1),
        radial_cells=row['radial'],side_cells=row['angular']//4,layers=row['thickness'])
    free=int(np.count_nonzero(abs(data.points_m[:,2])>1e-14));n=3*mesh.n+9*free;vector=n*8
    # Includes retained reference/fallback, not just final optimized buffers.
    base=layout.screen['device_storage_screen_mib']*2**20
    setup=(18*3*mesh.n+6*3*mesh.old_n)*8
    state=16*vector;stability=(3*settings['stability']['ncv']+(16 if settings['stability'].get('checker')=='theoretical-cutoff' else 12))*vector
    gpu=int(1.2*(base+setup+max(state,stability)+4*2**30))
    return dict(total_mechanical_dofs=n,pzt_nodes_each=len(data.points_m),pzt_elements_each=len(data.hexahedra),host_scalar_dofs=mesh.n,
        estimated_gpu_peak_bytes=gpu,estimated_host_peak_bytes=int(max(32*2**30,12*vector+3*2**30)),
        state_workspace_bytes=state,stability_workspace_bytes=stability,checkpoint_bytes_per_generation=2*vector,
        estimated_not_measured=True)


def prepare(root,settings_path,profiles):
    import psutil
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB metadata preparation headroom')
    root=Path(root);s=load(settings_path)
    if root.exists():raise FileExistsError('Use a new run folder; existing studies are preserved')
    if any(p not in s['profiles'] for p in profiles):raise ValueError('Unknown integration profile')
    fixed=fixed_step_policy(s,profiles)
    c=load(ROOT/s['physical_configuration']);c['local_aluminum_refinement']=load(ROOT/s['local_aluminum_configuration'])
    layout,mesh=layout_mesh(c);H=s['base_coarse_dt_s'];steps=2*int(np.floor(s['duration_s']/(2*H)))
    rows=[]
    for row in s['meshes']:
        row=copy.deepcopy(row);row['physical_identity']=physical_key(c,row);row['estimate']=forecast(c,row,mesh,layout,s)
        if row['estimate']['estimated_gpu_peak_bytes']>s['device_budget_bytes']:raise MemoryError('Forecast exceeds H100 PCIe budget; no resolution is reduced')
        if row['estimate']['estimated_host_peak_bytes']>s['host_budget_bytes']:raise MemoryError('Forecast exceeds 251 GB host budget')
        row['runtime_scenarios']=[]
        for cost in s['illustrative_step_seconds']:
            row['runtime_scenarios'].append(dict(assumed_seconds_per_step=cost,primary_seconds=cost*steps,
                scheduled_minimum_seconds=cost*steps*(1 if fixed else 7),qualification='illustrative throughput only; not measured H100 speed; excludes initialization'))
            if not fixed:row['runtime_scenarios'][-1]['minimum_three_level_seconds']=cost*steps*7
        rows.append(row)
    schedule=[]
    for name in profiles:
        profile=s['profiles'][name]
        for row in rows:
            for level in range(s['maximum_temporal_level']+1):
                dt=H*profile['step_multiplier']/2**level
                schedule.append(dict(order=len(schedule)+1,profile=name,mesh=row['id'],temporal_level=level,
                    coarse_dt_s=dt,fine_dt_s=dt/2 if profile['method']=='lts2' else None,
                    steps=steps*2**level//profile['step_multiplier'],conditional_on_previous_temporal_checks=not fixed and level>s['temporal_confirmations'],
                    required_for_temporal_acceptance=not fixed and level<=s['temporal_confirmations'],frequencies_hz=s['frequencies_hz'],channels=s['channels']))
    plan=dict(schema=1,settings=s,configuration=c,profiles=profiles,meshes=rows,schedule=schedule,base_steps=steps,recording_s=steps*H,
        sources=sources(),simulation_started=False,scope='Fixed-step mesh comparison; temporal accuracy unverified' if fixed else 'Full-plate numerical mesh convergence; no experimental ground truth',automatic_pod_actions=False)
    root.mkdir(parents=True);save(root/'plan.json',plan);save(root/'status.json',dict(status='prepared',full_simulations_started=0))
    lines=['PZT convergence run: six rings, then eight rings.',f'Profiles: {profiles}',
        'Per profile/mesh: primary, half step, quarter step minimum; continue only as required by measured temporal error.',
        f'Temporal target {s["temporal_target_percent"]}% in raw/envelope/wiggles for all six frequencies and four channels.',
        'Production reference settings/files are unchanged. Experimental methods need same-mesh converged LTS reference.',
        'Runtime values in plan.json are conditional throughput scenarios, not H100 measurements.',
        'All rows reconstruct all six frequencies and retain top, bottom, S0-related and A0-related channels.',
        'Level 2 is required for the second temporal comparison; levels 3 and 4 only run if still necessary.',
        'order | profile | mesh | level | coarse ns | fine ns (LTS2 only) | steps']
    if fixed:
        lines=['Fixed-step PZT comparison: six rings, then eight rings.',
            'ONE propagation per mesh; all six frequencies reconstructed from that propagation.',
            'Stability screening: '+('theoretical cutoff 4.0; failure/unresolved HALTS with no step changes.' if screening_enabled(s) else 'DISABLED by user request.'),
            'No step reductions or temporal verification passes.',
            'Results are fixed-step comparisons, not certified spatial convergence.',
            'order | profile | mesh | level | coarse ns | fine ns | steps']
    for r in schedule:
        fine='n/a' if r['fine_dt_s'] is None else f"{r['fine_dt_s']*1e9:g}"
        lines.append(f"{r['order']} | {r['profile']} | {r['mesh']} | {r['temporal_level']} | {r['coarse_dt_s']*1e9:g} | {fine} | {r['steps']}")
    (root/'SCHEDULE.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(prepared=True,root=str(root),meshes=rows,base_steps=steps,full_simulations_started=0),indent=2))
    return plan


def build(plan,row,profile,event,bound_cache=None):
    import cupy as cp,psutil
    from traxis.config import Material
    from traxis.gpu_tensor import build_gpu_tensor
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.local_aluminum import LocalAttachment
    from traxis.spectral_partial import component
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis.gpu_enriched_verlet import sparse_probe_set
    from traxis.convergence_exact import build_system,assembled_upper
    from examples.pzt_mesh_study import available_host_bytes
    c=plan['configuration'];s=plan['settings'];e=row['estimate'];free,total=cp.cuda.runtime.memGetInfo()
    if e['estimated_gpu_peak_bytes']>min(s['device_budget_bytes'],.85*free):raise MemoryError('Actual free VRAM below full-plate planning envelope')
    if e['estimated_host_peak_bytes']>min(s['host_budget_bytes'],.85*available_host_bytes()):raise MemoryError('Actual available host allocation is insufficient')
    layout,mesh=layout_mesh(c);layout.screen['max_device_mib']=s['device_budget_bytes']/2**20
    event(phase='assembling_pzt',radial=row['radial']);material=PiezoMaterial.from_profile(read_profile(ROOT/c['material_profile']))
    def geo(center,surface):return DiskGeometry(tuple(center),c['disk_radius_m'],c['disk_thickness_m'],surface,1)
    data=component(geo(c['actuator_center_xy_m'],'top'),material,rings=row['radial'],sectors=row['angular'],layers=row['thickness'],max_workspace_mib=2048,max_factor_mib=2048)
    unchecked=not screening_enabled(s)
    if unchecked:
        # Retained component builders still calculate descriptive element metadata;
        # no assembled-bound construction or full-system screening is performed.
        bound=dict(verification='disabled_by_user',checked=False,upper_s2=None)
    elif bound_cache is not None and Path(bound_cache).exists() and load(bound_cache).get('physical_identity')==row['physical_identity']:
        bound=load(bound_cache)['bound'];bound['body_upper_s2']=data.body_eigenvalue_bound
        bound['upper_s2']=max(bound['host_upper_s2'],data.body_eigenvalue_bound)*(1+1e-10);bound['ordinary_dt_s']=2/np.sqrt(bound['upper_s2'])
    else:bound=assembled_upper(layout,mesh,data.body_eigenvalue_bound,progress=event)
    if bound_cache is not None and not unchecked:save(bound_cache,dict(physical_identity=row['physical_identity'],bound=bound))
    masses=[];ports=[];n=3*mesh.n;host=np.tile(mesh.diagonal,3)
    for center,surface,kind in ((c['actuator_center_xy_m'],'top','voltage'),(c['receiver_center_xy_m'],'top','open'),(c['receiver_center_xy_m'],'bottom','open')):
        a=LocalAttachment(data,mesh,geo(center,surface),first_dof=n,electrical=kind);ports.append(a)
        masses.append(ConsistentMass(a,host,max_factor_mib=8192));n=a.next_dof
    event(phase='uploading_exact_operators');system=build_system(build_gpu_tensor(layout,Material(**c['host_material'])),mesh,ports,masses,backend=profile['backend'])
    force=np.zeros(n);force[ports[0].indices]=-ports[0].coupling
    probes=sparse_probe_set([(a.indices,a.coupling/a.total_capacitance_f) for a in ports[1:]],n)
    return system,force,probes,bound


def equivalence(system,fine,tolerance):
    import cupy as cp
    from traxis.gpu_spectral_solver_optimized import FastReusable
    if not hasattr(system,'reference_stiffness'):return dict(reference=True)
    n=len(fine);x=cp.asarray(np.random.default_rng(843).standard_normal(n));a=cp.empty_like(x);b=cp.empty_like(x)
    system.reference_stiffness.storage._launch(x,a,1.,0.);system.reference_inverse_mass_inplace(a)
    actions=FastReusable(system,fine);actions.full_into(x,b)
    acceleration=float((cp.linalg.norm(a-b)/cp.linalg.norm(a)).item())
    a[:]=x;b[:]=x;system.reference_inverse_mass_inplace(a);system.inverse_mass_inplace(b)
    mass=float((cp.linalg.norm(a-b)/cp.linalg.norm(a)).item())
    projected=cp.where(cp.asarray(fine),x,0.);reference=system.reference_stiffness.storage;a.fill(0.)
    reference.base.launch(projected[:reference.host_dofs],a[:reference.host_dofs],local=True)
    for patch in reference.device_patches:a[patch.ids]+=patch.stiffness(projected[patch.ids])
    system.reference_inverse_mass_inplace(a);actions.local_into(projected,b)
    local=float((cp.linalg.norm(a-b)/cp.linalg.norm(a)).item())
    if max(acceleration,mass,local)>tolerance:raise ArithmeticError('Exact optimization equivalence failed; use retained reference')
    return dict(acceleration_relative=acceleration,inverse_mass_relative=mass,local_acceleration_relative=local,limit=tolerance,full_trajectory_equivalence_not_claimed=True)


def waveform(folder,t,k,d,plan):
    from examples.pzt_local_time_study import excitation
    from traxis.convergence_time import reconstruct
    values={}
    for f in plan['settings']['frequencies_hz']:
        path=Path(folder)/f'{f//1000}khz';path.mkdir(exist_ok=True)
        source=excitation(f,len(t)-1)[0](t).astype(np.float64);y=reconstruct(k,d,source)
        np.savez(path/'waveforms.npz',time_s=t,voltage_v=y);values[f]=(t,y)
    return values


def read_waves(folder,plan):
    result={}
    for f in plan['settings']['frequencies_hz']:
        with np.load(Path(folder)/f'{f//1000}khz/waveforms.npz',allow_pickle=False) as a:result[f]=(a['time_s'],a['voltage_v'])
    return result


def compare_waves(a,b,plan,folder):
    from examples.pzt_mesh_metrics import compare,plots
    rows=[];folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    for f in plan['settings']['frequencies_hz']:
        ta,ya=a[f];tb,yb=b[f];rows.append(compare(ta,ya,tb,yb,f,plan['configuration']))
        for channel,m in rows[-1]['channels'].items():
            print(json.dumps(dict(comparison=str(folder),frequency_hz=f,channel=channel,
                raw_l2_percent=m['raw_l2_percent'],envelope_l2_percent=m['envelope_l2_percent'],wiggle_l2_percent=m['wiggle_l2_percent'],
                raw_pearson=m['raw_pearson'],envelope_pearson=m['envelope_pearson'],arrivals=m['arrivals'])),flush=True)
        target=folder/f'{f//1000}khz'
        if not (target/'waveforms.png').exists():plots(target,ta,ya,tb,yb,f'{f//1000} kHz')
    save(folder/'metrics.json',rows);return rows


def valid_stage(folder,identity):
    path=Path(folder)/'result.json'
    if not path.exists():return False
    try:
        r=load(path)
        return r.get('completed') and r.get('identity')==identity and all((Path(folder)/n).is_file() and sha(Path(folder)/n)==h for n,h in r.get('files',{}).items()) and bool(r.get('files'))
    except (OSError,ValueError,KeyError):return False


def verified_mesh(case,plan,row):
    path=selection_path(case,plan['settings'])
    if not path.exists():return False
    try:
        r=load(path)
        if r.get('physical_identity')!=row['physical_identity'] or r.get('source_identity')!=digest(plan['sources']):return False
        stage=Path(case)/r['selected_stage'];receipt=load(stage/'result.json');evidence=r.get('evidence',{})
        if path.name=='fixed-step.json':return valid_stage(stage,receipt['identity']) and r.get('stability_checked') is screening_enabled(plan['settings']) and r.get('temporal_accuracy_verified') is False
        return valid_stage(stage,receipt['identity']) and bool(evidence) and all(sha(Path(case)/name)==h for name,h in evidence.items()) and load(stage/'temporal.json')['consecutive']>=plan['settings']['temporal_confirmations']
    except (OSError,ValueError,KeyError):return False


def legacy_kernel(root,row,H,steps,plan):
    """Strictly import compatible old local-mesh LTS kernels; no interpolation.

    Interior impulse at n=1 -> node-zero Green shifted by one. Its missing final
    sample multiplies source[0]=0 and is immaterial to these zero-start bursts.
    Incompatible timing/physics stays a historical reference, never a result.
    """
    root=Path(root)
    if not (root/'plan.json').exists():return None
    old=load(root/'plan.json')
    if not old.get('local_aluminum_refinement_study') or old.get('substeps')!=2 or old.get('source_sampling')!='coarse':return None
    width=max(plan['configuration']['plate_m'][:2])/plan['configuration']['mesh']['cells'][0]
    if old.get('boxes') or old.get('edge_width_m')!=width:return None
    for p in ('traxis/local_time.py','traxis/gpu_lts_optimized.py','traxis/gpu_tensor.py','traxis/gpu_spectral_partial.py','traxis/gpu_local_aluminum.py'):
        if old.get('local_source_hashes',{}).get(p)!=sha(ROOT/p):return None
    if any(old.get('local_source_hashes',{}).get(p)!=sha(ROOT/p) for p in PHYSICS_FILES):return None
    for r in old['cases']:
        if any(r[k]!=row[k] for k in ('radial','angular','thickness')):continue
        if physical_key(old['configuration'],r)!=row['physical_identity']:continue
        stage=root/'cases'/r['id']/'primary';record=stage/'result.json';trace=stage/'trace.npz'
        if not record.exists() or not trace.exists():continue
        receipt=load(record)
        if not receipt.get('completed') or sha(trace)!=receipt.get('sha256'):continue
        with np.load(trace,allow_pickle=False) as a:t=a['time_s'];k=a['voltage_v']
        if t.shape!=(steps+1,) or k.shape!=(steps+1,2) or not np.allclose(t,np.arange(steps+1)*H,atol=1e-15,rtol=0):continue
        if k.dtype!=np.float64 or not np.isfinite(k).all() or np.any(k[:2]!=0):continue
        new=np.zeros_like(k);new[:-1]=k[1:]
        return t,new,np.zeros(2),dict(reused_from=str(trace),original_sha256=sha(trace),source_convention_conversion='one-node shift; final unavailable sample is inactive for source[0]=0',original_statistics=receipt.get('statistics'))
    return None


def reusable_stage(roots,row,identity):
    for root in roots:
        for stage in Path(root).glob('*/'+row['id']+'/time-level-*'):
            if valid_stage(stage,identity):return stage
    return None


def collect(root):
    import csv
    root=Path(root);runs=[];rows=[];failures=[];all_metrics=[];resources=[]
    for path in root.glob('*/*/time-level-*/result.json'):
        r=load(path);stats=r.get('stats',{});runs.append(dict(stage=path.parent.relative_to(root).as_posix(),
            mesh_initialization_seconds_shared=r.get('mesh_initialization_seconds_shared'),stage_wall_seconds=r.get('stage_wall_seconds'),
            **{k:v for k,v in stats.items() if not isinstance(v,(dict,list))}))
    for path in root.glob('*/*/resources.json'):resources.append(dict(case=path.parent.relative_to(root).as_posix(),**load(path)))
    def flatten(row,prefix=''):
        result={}
        for key,value in row.items():
            name=prefix+key
            if isinstance(value,dict):result.update(flatten(value,name+'.'))
            elif isinstance(value,list):result[name]=json.dumps(value)
            else:result[name]=value
        return result
    for path in root.rglob('metrics.json'):
        for frequency in load(path):
            for channel,m in frequency['channels'].items():all_metrics.append(dict(comparison=path.parent.relative_to(root).as_posix(),frequency_hz=frequency['frequency_hz'],channel=channel,**flatten(m)))
    for path in root.glob('*/spatial-results.json'):
        result=load(path)
        for frequency in result['metrics']:
            for channel,m in frequency['channels'].items():rows.append(dict(profile=path.parent.name,frequency_hz=frequency['frequency_hz'],channel=channel,**m))
    for path in root.rglob('failure.json'):failures.append(dict(file=str(path.relative_to(root)),**load(path)))
    for name,values in (('runtimes-and-memory.csv',runs),('spatial-results.csv',[flatten(r) for r in rows]),('all-comparisons.csv',all_metrics),('mesh-resource-peaks.csv',resources)):
        if values:
            with (root/name).open('w',newline='',encoding='utf-8') as f:
                fields=list(dict.fromkeys(k for r in values for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(values)
    save(root/'all-results.json',dict(runs=runs,spatial=rows,resources=resources,failures=failures,optimal_mesh_selected=False))
    text=['Optimized full-plate PZT convergence results','No optimal mesh is selected. Arrival candidates retain reliability labels.']
    if (root/'plan.json').exists() and load(root/'plan.json')['settings'].get('execution_policy',{}).get('mode')=='fixed-step':
        settings=load(root/'plan.json')['settings']
        text.append('Fixed 9.4 ns coarse / 4.7 ns fine. Temporal accuracy was not verified. Stability screening '+('enabled at theoretical cutoff 4.0.' if screening_enabled(settings) else 'disabled.'))
    for r in runs:text.append(f"{r['stage']}: simulation {r.get('simulation_seconds','reused')} s; setup {r.get('initialization_seconds','see build receipt')} s; GPU sampled peak {r.get('peak_gpu_used_bytes','see original')} bytes")
    for r in rows:text.append(f"{r['profile']} | {r['frequency_hz']//1000} kHz | {r['channel']} | raw {r['raw_l2_percent']}% | envelope {r['envelope_l2_percent']}% | wiggles {r['wiggle_l2_percent']}% | Pearson {r['raw_pearson']}")
    for r in failures:text.append('UNSUCCESSFUL '+r['file']+': '+r['error'])
    (root/'COLLECTIVE-RESULTS.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')


def run(root,allow_numerical=False,reuse_roots=()):
    import cupy as cp,gc
    from traxis.gpu_local_aluminum import fine_partition
    from traxis.gpu_spectral_solver_optimized import FastReusable
    from traxis.gpu_local_aluminum import HybridReusable
    from traxis.convergence_time import PolynomialAction,run_kernel
    from traxis.convergence_stability import verify
    from examples.pzt_mesh_metrics import temporal_pass
    root=Path(root);plan=load(root/'plan.json');s=plan['settings']
    fixed=fixed_step_policy(s,plan['profiles']);screening=screening_enabled(s);theoretical=s['stability'].get('checker')=='theoretical-cutoff'
    if sources()!=plan['sources']:raise ValueError('Prepared source snapshot changed; prepare a new isolated study')
    options=dict(allow_numerical_positivity=allow_numerical,execution_policy=s.get('execution_policy',{'mode':'verified-convergence'}),screening_policy=s['stability'] if screening else None)
    if (root/'execution-options.json').exists() and load(root/'execution-options.json')!=options:raise ValueError('Do not change verification policy during resume; use an isolated plan and reuse verified stages')
    save(root/'execution-options.json',options)
    started=time.perf_counter();before=load(root/'status.json').get('total_elapsed_seconds',0.) if (root/'status.json').exists() else 0.
    state=dict(status='running',full_plate=True,automatic_pod_actions=False,stability_screening_enabled=screening,temporal_verification_enabled=not fixed)
    def event(**extra):
        state.update(extra,total_elapsed_seconds=before+time.perf_counter()-started)
        from examples.local_aluminum_study import stopwatch
        state['total_stopwatch']=stopwatch(state['total_elapsed_seconds']);state['simulation_stopwatch']=stopwatch(state.get('simulation_seconds',0.));save(root/'status.json',state)
        line=json.dumps(state);print(line,flush=True)
        with (root/'console.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
    try:
        for name in plan['profiles']:
            profile=s['profiles'][name]
            for row in plan['meshes']:
                case=root/name/row['id'];case.mkdir(parents=True,exist_ok=True)
                if verified_mesh(case,plan,row):event(profile=name,mesh=row['id'],phase='reusing_completed_mesh');continue
                event(profile=name,mesh=row['id'],phase='building',percent=0.);tick=time.perf_counter();system=None
                from traxis.convergence_resources import HostPeak
                host_peak=HostPeak().start()
                try:
                    system,force,probes,bound=build(plan,row,profile,event,root/'bounds'/f"{row['id']}.json");initialization=time.perf_counter()-tick
                    fine=fine_partition(system,force,edge_width_m=max(plan['configuration']['plate_m'][:2])/plan['configuration']['mesh']['cells'][0])
                    proof=equivalence(system,fine,s['optimization_relative_tolerance']);save(case/'build.json',dict(bound=bound,equivalence=proof,screen=system.screen,initialization_seconds=initialization))
                    previous=None;confirm=0
                    for level in range(s['maximum_temporal_level']+1):
                        stage_started=time.perf_counter()
                        H=s['base_coarse_dt_s']*profile['step_multiplier']/2**level;steps=plan['base_steps']*2**level//profile['step_multiplier']
                        stage=case/f'time-level-{level}';stage.mkdir(exist_ok=True)
                        event(phase='time_level',temporal_level=level,H_s=H,requested_steps=steps,completed_steps=0,simulation_seconds=0.,eta_seconds=None,percent=0.)
                        identity=digest(dict(physical=row['physical_identity'],sources=plan['sources'],profile=profile,H=H,steps=steps,execution_policy=options['execution_policy'],screening_policy=options['screening_policy']))
                        if not valid_stage(stage,identity):
                            other=reusable_stage(reuse_roots,row,identity)
                            if other is not None:
                                import shutil
                                receipt=load(other/'result.json')
                                for filename in receipt['files']:
                                    dest=stage/filename;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(other/filename,dest)
                                receipt['reused_from']=str(other);save(stage/'result.json',receipt)
                        if not valid_stage(stage,identity):
                            cache=stage/'stability.json'
                            if not screening:
                                save(cache,dict(identity=identity,screen=dict(checked=False,accepted=None,verification='disabled_by_user'),seconds=0.))
                                event(phase='stability_screening_disabled_by_user',H_s=H,fine_dt_s=H/2)
                            else:
                                actions=(FastReusable if profile['backend']=='exact' else HybridReusable)(system,fine)
                                op=PolynomialAction(cp,actions,fine,len(force),H,profile['method'],profile.get('stages',3))
                                if cache.exists() and load(cache).get('identity')==identity:screen=load(cache)['screen']
                                else:
                                    event(phase='checking_stability',temporal_level=level,H_s=H)
                                    tick=time.perf_counter()
                                    try:
                                        if theoretical:
                                            from traxis.convergence_cutoff import verify as cutoff_verify
                                            screen=cutoff_verify(system,op,bound,ncv=s['stability']['ncv'],cycles=s['stability']['cycles'],
                                                relative_tolerance=s['stability']['relative_tolerance'],progress=event)
                                        else:
                                            screen=verify(system,op,bound,allow_numerical_positivity=allow_numerical,
                                                ncv=s['stability']['ncv'],cycles=s['stability']['cycles'],progress=event)
                                    except (ArithmeticError,ValueError) as exc:screen=dict(accepted=False,checked=True,decision='unresolved',error=str(exc),not_propagated=True)
                                    save(cache,dict(identity=identity,screen=screen,seconds=time.perf_counter()-tick))
                                del op,actions;gc.collect()
                                if not screen['accepted']:
                                    save(stage/'failure.json',dict(error='Stability not established: '+screen.get('error','margin rejected'),completed=False,not_propagated=True))
                                    if theoretical or fixed:
                                        event(phase='stability_halt',decision=screen.get('decision','unresolved'),threshold=4. if theoretical else s['stability']['threshold'],
                                            maximum_estimated_score=screen.get('maximum_estimated_score'),error=screen.get('error','Stability limit not resolved'),time_steps_changed=False)
                                        print('STABILITY STOP: '+screen.get('decision','unresolved')+'; score='+str(screen.get('maximum_estimated_score'))+
                                            '; cutoff='+str(4. if theoretical else s['stability']['threshold'])+'; '+screen.get('error','')+'; requested time steps unchanged; no propagation started.',flush=True)
                                        raise ArithmeticError('Stability '+screen.get('decision','unresolved')+': '+screen.get('error','limit not resolved'))
                                    previous=None;confirm=0;event(phase='unverified_step_skipped',temporal_level=level,H_s=H);continue
                                event(phase='stability_accepted',threshold=4. if theoretical else s['stability']['threshold'],stability_report=screen)
                            reused=None
                            if profile['method']=='lts2':
                                for old_root in reuse_roots:
                                    reused=legacy_kernel(old_root,row,H,steps,plan)
                                    if reused is not None:break
                            if reused is not None:t,k,d,stats=reused;event(phase='reusing_verified_historical_kernel',temporal_level=level)
                            elif profile.get('engine')=='original':
                                from traxis.gpu_local_aluminum import gpu_lts_simulate as legacy
                                from examples.pzt_broadband import interior_impulse
                                t,old,stats=legacy(system,steps,H,probes,force,fine=fine,force=interior_impulse(H),source_sampling='coarse',
                                    screen_stability=False,use_graphs=True,max_workspace_mib=65536,progress=lambda r:event(**r))
                                k=np.zeros_like(old);k[:-1]=old[1:];d=np.zeros(2)
                                stats['original_solver_reference']=True;stats['canonical_kernel_conversion']='one-node shift; final sample inactive for zero-start pulses'
                            else:
                                t,k,d,stats=run_kernel(system,force,probes,fine,H,steps,profile['method'],folder=stage,identity=identity,
                                    stages=profile.get('stages',3),progress=event,checkpoint_seconds=s['checkpoint_seconds'],graph_steps=s['graph_steps'],max_device_bytes=s['device_budget_bytes'])
                            np.savez(stage/'kernel.npz',time_s=t,voltage_v=k,direct_v=d);values=waveform(stage,t,k,d,plan)
                            files={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file() and (p.name in ('kernel.npz','waveforms.npz','stability.json'))}
                            save(stage/'result.json',dict(completed=True,identity=identity,physical_identity=row['physical_identity'],stats=stats,
                                configuration=profile,execution_policy=options['execution_policy'],H_s=H,steps=steps,files=files,mesh_initialization_seconds_shared=initialization,stage_wall_seconds=time.perf_counter()-stage_started))
                        else:values=read_waves(stage,plan);event(phase='reused_completed_time_level',temporal_level=level)
                        if fixed:
                            save(selection_path(case,s),dict(selected_stage=stage.name,physical_identity=row['physical_identity'],H_s=H,fine_dt_s=H/2,
                                stability_checked=screening,temporal_accuracy_verified=False,profile=profile,source_identity=digest(plan['sources'])))
                            event(phase='fixed_step_mesh_completed',temporal_level=level,percent=100.);break
                        if previous is not None:
                            comparisons=compare_waves(values,previous,plan,stage/'temporal-comparison')
                            passed=temporal_pass(comparisons,s['temporal_target_percent']);confirm=confirm+1 if passed else 0
                            save(stage/'temporal.json',dict(passed=passed,target_percent=s['temporal_target_percent'],consecutive=confirm))
                            if confirm>=s['temporal_confirmations']:
                                # Experimental methods must additionally match an independently time-checked LTS reference.
                                if profile['experimental']:
                                    refcase=root/'exact-lts'/row['id'];ref=load(refcase/'converged.json')
                                    reference=read_waves(refcase/ref['selected_stage'],plan)
                                    cross=compare_waves(reference,values,plan,stage/'vs-converged-lts')
                                    if not temporal_pass(cross,s['temporal_target_percent']):raise ArithmeticError('Experimental method differs from converged same-mesh LTS; no spatial certification')
                                save(case/'converged.json',dict(selected_stage=stage.name,physical_identity=row['physical_identity'],H_s=H,
                                    temporal_confirmations=confirm,target_percent=s['temporal_target_percent'],profile=profile,source_identity=digest(plan['sources']),
                                    evidence={p.relative_to(case).as_posix():sha(p) for p in case.rglob('*') if p.name in ('temporal.json','metrics.json')}))
                                event(phase='temporally_verified_mesh',temporal_level=level);break
                        previous=values
                    else:raise ArithmeticError('Temporal target not established within prepared levels; retain data, no spatial convergence claim')
                finally:
                    save(case/'resources.json',host_peak.finish())
                    if system is not None:system.close()
                    del system;gc.collect();cp.get_default_memory_pool().free_all_blocks()
            a,b=plan['meshes'];ca=root/name/a['id'];cb=root/name/b['id'];ra=load(selection_path(ca,s));rb=load(selection_path(cb,s))
            metrics=compare_waves(read_waves(ca/ra['selected_stage'],plan),read_waves(cb/rb['selected_stage'],plan),plan,root/name/'spatial-comparison')
            save(root/name/'spatial-results.json',dict(reference=a['id'],candidate=b['id'],metrics=metrics,temporal_target_percent=s['temporal_target_percent'] if not fixed else None,
                temporal_accuracy_verified=not fixed,stability_screening_enabled=screening,interpretation='Fixed-step mesh differences; temporal accuracy unverified' if fixed else 'Temporally screened mesh comparison'))
        collect(root);event(status='completed',phase='all_results_saved',percent=100.,pod_left_running=True)
    except BaseException as exc:
        if 'case' in locals():save(case/'failure.json',dict(error=str(exc),completed=False,last_status=state))
        if 'stage' in locals() and not (stage/'result.json').exists():save(stage/'failure.json',dict(error=str(exc),completed=False,last_status=state))
        collect(root)
        event(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',phase='halted',error=str(exc),pod_left_running=True);raise


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--settings',type=Path,default=ROOT/'configs/optimized-pzt-theoretical-cutoff.json')
    p.add_argument('--profiles',nargs='+',default=['exact-lts']);p.add_argument('--prepare',action='store_true');p.add_argument('--run',action='store_true');p.add_argument('--allow-numerical-positivity',action='store_true');p.add_argument('--reuse',type=Path,nargs='*',default=[]);a=p.parse_args()
    if a.prepare==a.run:raise ValueError('Choose exactly one of --prepare or --run')
    if a.prepare:
        profiles=a.profiles
        if any(load(a.settings)['profiles'][n]['experimental'] for n in profiles) and 'exact-lts' not in profiles:profiles=['exact-lts',*profiles]
        prepare(a.root,a.settings,profiles)
    else:run(a.root,a.allow_numerical_positivity,a.reuse)

if __name__=='__main__':main()
