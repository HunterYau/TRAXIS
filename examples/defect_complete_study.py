"""Opt-in unified defect convergence scheduler. Default is ASSEMBLY ONLY.

No RunPod API, cloud lifecycle, dependency install or remote operations.
--execute-full-plate is required separately from --prepare.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,hashlib,time,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.signal import hilbert
from traxis.config import Material
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.defect_complete_layout import CompleteDefectivePlate
from traxis.defect_complete_solver import CompleteDefectSolver
from traxis.defect_rectangular_atlas import rectangular_atlas
from traxis.defect_mass_orthogonal_lts import MassOrthogonalPartition,element_stability
from traxis.defect_fullplate_runtime import ExactPlateExecution,reconstruct_study,atomic_npz
from traxis.signal_comparison import waveform_metrics
from examples.defect_optimization_check import save
ROOT=Path(__file__).resolve().parents[1]
SOURCES=['traxis/'+n+'.py' for n in ('defect_complete_layout','defect_scalable_assembly','defect_rectangular_atlas','defect_atlas_extrusion',
    'defect_plate_unified','defect_complete_solver','defect_mass_orthogonal_lts','defect_fullplate_runtime','gpu_defect_complete','local_time',
    'defect_extruded_optimization','defect_mass_leaf_research','grouped_component_mass_research','gpu_native_cusparse','gpu_cached_lu')]+['examples/defect_complete_study.py']
SOURCES += ['traxis/'+n+'.py' for n in ('config','piezoelectric','defect_component_optimized','recess_hex',
    'spectral_piezoelectric','tensor_hex','pzt_contact_coupon_research','defect_bond_research',
    'defect_component_transfer_research','gpu_defect_extruded_optimization','gpu_defect_mass_leaf_research',
    'gpu_defect_cms_research','gpu_sparse_pzt_core','gpu_local_aluminum_batched','signal_comparison','arrival')]
SOURCES += ['examples/pzt_mesh_metrics.py']


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def manifest():return {p:sha(ROOT/p) for p in SOURCES}


def build(config,mesh,geometry):
    pm=PiezoMaterial.from_profile(read_profile(ROOT/config['material_profile']));hm=Material(**config['host_material'])
    inputs=mesh.get('mesh_npz_by_geometry')
    if inputs:
        with np.load(ROOT/inputs[geometry],allow_pickle=False) as z:
            def make(prefix):
                points=z[prefix+'_points_m'].copy();cells=z[prefix+'_cells'].copy()
                return SimpleNamespace(points_m=points,hexahedra=cells,element_nodes=cells,geometry_points_m=points,geometry_elements=cells,order=2,geometry_order=2)
            host,body=make('host'),make('body')
    else:
        g=config['geometry'];host,body=rectangular_atlas(pm,g['dimensions_m'],[p['center_xy_m'] for p in config['ports']],
            radius=g['pzt_radius_m'],patch_halfwidth=g['patch_halfwidth_m'],bulk_spacing=g['bulk_spacing_m'],
            subdivisions=mesh['subdivisions'],zknots=g['host_z_m'],body_z=g['pzt_z_m'],
            defect_centers=g['defect_centers_xy_m'] if geometry=='defective' else (),depth=g['defect_depth_m'],host_budget_bytes=config['host_budget_bytes'])
    g=config['geometry'];span=np.ptp(host.points_m,axis=0)
    if np.max(abs(span[:2]-g['dimensions_m']))>1e-11 or abs(span[2]-(g['host_z_m'][-1]-g['host_z_m'][0]))>1e-11:raise ValueError('Mesh changes the declared plate dimensions')
    if np.max(abs(host.points_m.min(axis=0)-[0.,0.,g['host_z_m'][0]]))>1e-11:raise ValueError('Plate origin differs from declared geometry')
    if abs(np.ptp(body.points_m[:,2])-(g['pzt_z_m'][-1]-g['pzt_z_m'][0]))>1e-12 or abs(np.linalg.norm(body.points_m[:,:2],axis=1).max()-g['pzt_radius_m'])>1e-11:
        raise ValueError('Mesh changes physical PZT radius/thickness')
    if mesh.get('fixed'):raise ValueError('Convergence boundaries must use physical fixed_xy_columns, not mesh-specific coordinate indices')
    boundary=config.get('mechanical_boundary',dict(type='free'));fixed=[]
    if boundary['type']=='fixed_xy_columns':
        selected=np.zeros(len(host.points_m),bool)
        for x0,x1,y0,y1 in boundary['boxes_m']:
            selected|=(host.points_m[:,0]>=x0-1e-13)&(host.points_m[:,0]<=x1+1e-13)&(host.points_m[:,1]>=y0-1e-13)&(host.points_m[:,1]<=y1+1e-13)
        if not selected.any():raise ValueError('Physical boundary selects no mesh coordinates')
        fixed=np.concatenate([np.flatnonzero(selected)+axis*len(host.points_m) for axis in boundary.get('axes',[0,1,2])])
    elif boundary['type']!='free':raise ValueError('Unsupported mechanical boundary: use the retained reference')
    plate=CompleteDefectivePlate(host,body,hm,pm,config['ports'],fixed=fixed,host_budget_bytes=config['host_budget_bytes'])
    return plate


def memory_estimate(plate,part,steps):
    import psutil
    from traxis.defect_extruded_optimization import sparse_bytes
    def factors(leaf):return leaf.factor.nnz+sum(p.factor.nnz for p in leaf.reference.parts)
    nnz=factors(plate.grouped_mass)+(factors(part.inverse) if part.inverse is not None else 0)
    electric=sum(f.nnz for f in plate.electrical.factors) if plate.electrical is not None else plate.local_dielectric_factor.nnz
    device=int(64*(nnz+electric)+4*sum(sparse_bytes(a) for a in (plate.k,plate.bi,plate.m,plate.g))+plate.n*8*28+(steps+1)*len(plate.maps)*8*3+steps*32)
    return dict(device_forecast_bytes=device,retained_factor_nnz=nnz,electrical_factor_nnz=electric,
        host_resident_bytes=int(psutil.Process().memory_info().rss),reconstruction_host_forecast_bytes=int((steps+1)*(len(plate.maps)*8*40+96)),
        qualification='Conservative accounting forecast; actual SpSM workspace and available device memory checked at initialization')


def prepare(config_path,out):
    cfg=json.loads(config_path.read_bytes());records=[];smallest=cfg['requested_coarse_dt_s'];start=time.perf_counter();volumes={}
    ids=[m['id'] for m in cfg['meshes']]
    if len(ids)<2 or len(set(ids))!=len(ids) or any(not isinstance(i,str) or not i or Path(i).name!=i or i in ('.','..') for i in ids):raise ValueError('Unique safe mesh IDs and at least two spatial configurations required')
    if cfg['geometries']!=['intact','defective'] or cfg['frequencies_hz']!=list(range(50000,300001,50000)):raise ValueError('Paired geometries and all six 50-300 kHz frequencies required')
    if not np.isfinite(smallest) or smallest<=0 or not np.isfinite(cfg['recording_s']) or cfg['recording_s']<=0:raise ValueError('Positive finite requested step/recording required')
    if not any(p.get('driven',False) for p in cfg['ports']) or not any(not p.get('driven',False) for p in cfg['ports']):raise ValueError('Physical driven and receiver electrodes required')
    if cfg['optional_reductions_enabled']:raise ValueError('Only exact formulation is qualified for this complete-layout scheduler')
    if cfg['lts_ratio'] not in (1,2) or cfg['temporal_levels']!=[0,1]:raise ValueError('Current qualified schedule is LF2(1/2) with H and H/2')
    for mesh in cfg['meshes']:
        for geometry in cfg['geometries']:
            print('ASSEMBLY/STABILITY ONLY starting',mesh['id'],geometry,'(zero time steps)',flush=True)
            tick=time.perf_counter();p=build(cfg,mesh,geometry);solver=CompleteDefectSolver.from_plate(p)
            part=solver.spatial_partition(fine=np.ones(p.n,bool)) if cfg['lts_ratio']==1 else solver.spatial_partition();bound=solver.stability_bounds()
            smallest=min(smallest,float(bound['safe_lts2_coarse_cutoff_s'])*(1-1e-8))
            case=out/'assembled'/mesh['id']/geometry;case.mkdir(parents=True,exist_ok=True)
            atomic_npz(case/'meshes.npz',host_points_m=p.host_mesh.points_m,host_cells=p.host_mesh.hexahedra,
                       body_points_m=p.body_mesh.points_m,body_cells=p.body_mesh.hexahedra)
            rows=dict(mesh_id=mesh['id'],geometry=geometry,mesh_sha256=sha(case/'meshes.npz'),assembly_and_verification_s=time.perf_counter()-tick,
                report=p.report,partition=part.report,stability=bound,n=p.n,prepared_mesh=(case/'meshes.npz').relative_to(out).as_posix())
            current=np.array([p.host_tensor.volume_m3,p.body_tensor.volume_m3])
            if geometry in volumes and np.max(abs(current-volumes[geometry])/volumes[geometry])>1e-8:raise ValueError('Spatial meshes change host or PZT physical volume; geometry convergence must be treated separately')
            volumes.setdefault(geometry,current);rows['physical_volume_m3']=current.tolist()
            # Bound peak size of actual factor storage after assembly as well.
            rows['memory']=memory_estimate(p,part,0)
            if rows['memory']['device_forecast_bytes']>cfg['device_budget_bytes']:raise MemoryError(('Configured GPU budget cannot fit unchanged exact model',rows['memory']))
            records.append(rows);save(out/'preparation-checkpoint.json',dict(cases=records));solver.close();del part,p,solver;gc.collect()
            print(mesh['id'],geometry,'ASSEMBLY ONLY checked',rows['n'],'DOFs',flush=True)
    # All meshes/geometries have the SAME coarse nodes. Also align the five-
    # cycle burst boundaries at every tested frequency (50..300 kHz).
    quantum=840 if cfg['lts_ratio']==1 else 420
    steps=int(np.ceil(cfg['recording_s']/smallest/quantum))*quantum;H=cfg['recording_s']/steps;schedule=[]
    for row in records:
        row['memory']['forecast_steps']=2*steps
        row['memory']['device_forecast_bytes']+=2*steps*(len(cfg['ports'])*8*3+32)
        row['memory']['reconstruction_host_forecast_bytes']=(2*steps+1)*(len(cfg['ports'])*8*40+96)
        if row['memory']['device_forecast_bytes']>cfg['device_budget_bytes']:raise MemoryError('Final common-grid trace/workspace forecast exceeds configured GPU budget')
        if row['memory']['host_resident_bytes']+row['memory']['reconstruction_host_forecast_bytes']>cfg['host_budget_bytes']:raise MemoryError('Model plus conservative broadband FFT forecast exceeds host budget')
        for level in cfg['temporal_levels']:
            for phase in range(cfg['lts_ratio']):schedule.append(dict(order=len(schedule)+1,mesh=row['mesh_id'],geometry=row['geometry'],
                temporal_level=level,phase=phase,steps=steps*2**level,coarse_dt_s=H/2**level,fine_dt_s=H/(cfg['lts_ratio']*2**level),
                type='Broadband phase kernel; all six frequency voltages reconstructed afterward'))
    plan=dict(config=cfg,config_sha256=sha(config_path),source_sha256=manifest(),profile_sha256=sha(ROOT/cfg['material_profile']),
        H_s=H,steps=steps,cases=records,schedule=schedule,preparation_s=time.perf_counter()-start,
        ready_for_authorized_convergence_testing=True,full_system_accuracy_validated=False,full_plate_transients_run=0,
        note='Exact shared-Q2 layout only. Actual full-plate spatial/temporal acceptance remains the purpose of the future study.')
    save(out/'prepared.json',plan);return plan


def compare_all(a,b,cfg,H_ref,H_test,frequency,out):
    if (len(b)-1)%(len(a)-1):raise ValueError('Non-nested convergence samples')
    stride=(len(b)-1)//(len(a)-1);candidate=b[::stride]
    if len(candidate)!=len(a) or abs(H_test*stride-H_ref)>1e-15:raise ValueError('Time grids differ')
    answer={};receivers=[j for j,p in enumerate(cfg['ports']) if not p.get('driven',False)]
    for j in range(a.shape[1]):
        x,y=a[:,j],candidate[:,j];row=waveform_metrics(x,y);ex,ey=abs(hilbert(x)),abs(hilbert(y))
        row.update(envelope_l2_percent=100*np.linalg.norm(ex-ey)/np.linalg.norm(ex) if np.linalg.norm(ex)>0 else None,
            envelope_pearson=float(np.corrcoef(ex,ey)[0,1]) if min(np.std(ex),np.std(ey))>0 else None,
            max_absolute_voltage_difference_v=float(np.max(abs(x-y))),included_in_acceptance=j in receivers)
        row['thresholds']={str(limit):{k:row[k] is not None and row[k]<limit for k in ('raw_voltage_difference_percent','normalized_wiggle_difference_percent','envelope_l2_percent')} for limit in (1.,.1)}
        row['arrivals']={}
        if j in receivers:
            from traxis.arrival import adaptive_packet
            source=np.array(next(p for p in cfg['ports'] if p.get('driven',False))['center_xy_m']);receiver=np.array(cfg['ports'][j]['center_xy_m']);g=cfg['geometry']
            images=[[-source[0],source[1]],[2*g['dimensions_m'][0]-source[0],source[1]],[source[0],-source[1]],[source[0],2*g['dimensions_m'][1]-source[1]]]
            for mode in ('S0','A0'):
                try:
                    settings=dict(distance_m=float(np.linalg.norm(source-receiver)),thickness_m=g['host_z_m'][-1]-g['host_z_m'][0],material=Material(**cfg['host_material']),cycles=5,
                        reflection_distance_m=min(float(np.linalg.norm(receiver-v)) for v in images))
                    r=adaptive_packet(np.arange(len(x))*H_ref,x,frequency,mode,**settings);s=adaptive_packet(np.arange(len(y))*H_ref,y,frequency,mode,**settings)
                    difference=s['packet_peak_us']-r['packet_peak_us'];reliable=r['status']==s['status']=='localized_packet'
                    percent=100*abs(difference)/abs(r['flight_us']) if r['flight_us']!=0 else None
                    row['arrivals'][mode]=dict(reference=r,candidate=s,difference_us=difference,absolute_difference_us=abs(difference),error_percent=percent,reliable=reliable,
                        thresholds={str(limit):percent<limit if reliable and percent is not None else None for limit in (1.,.1)},
                        note='Unreliable packet differences retained; no fitted time/phase/gain correction')
                except ValueError as exc:row['arrivals'][mode]=dict(reliable=False,difference_us=None,error=str(exc))
        answer[cfg['ports'][j]['id']]=row
    paired={}
    for pair in cfg.get('receiver_pairs',[]):
        from examples.pzt_mesh_metrics import compare,plots
        drive=next(p for p in cfg['ports'] if p.get('driven',False));g=cfg['geometry']
        setup=dict(actuator_center_xy_m=drive['center_xy_m'],receiver_center_xy_m=cfg['ports'][pair[0]]['center_xy_m'],
            plate_m=[*g['dimensions_m'],g['host_z_m'][-1]-g['host_z_m'][0]],host_material=cfg['host_material'])
        times=np.arange(len(a))*H_ref;fine_times=np.arange(len(b))*H_test
        paired[str(pair)]=compare(times,a[:,pair],fine_times,b[:,pair],frequency,setup)
        dest=out/('pair-'+str(pair[0])+'-'+str(pair[1]))
        if not (dest/'waveforms.png').exists():plots(dest,times,a[:,pair],fine_times,b[:,pair],str(frequency)+' Hz')
    result=dict(frequency_hz=frequency,ports=answer,paired_channels=paired,no_fitted_gain_phase_delay=True,comparison_path=str(out))
    save(out/'metrics.json',result);return result


def execute(plan,out,*,native=True):
    from traxis.gpu_defect_complete import DeviceSpatialLF2
    import cupy as cp
    cfg=plan['config'];results={};dt=plan['H_s'];driven=[j for j,p in enumerate(cfg['ports']) if p.get('driven',False)]
    amp=np.zeros(len(cfg['ports']));amp[driven[0]]=1.;comparisons=[]
    for row in plan['cases']:
        mesh=next(m for m in cfg['meshes'] if m['id']==row['mesh_id']);saved=out/row['prepared_mesh']
        if sha(saved)!=row['mesh_sha256']:raise ValueError('Prepared mesh archive changed')
        spec=dict(mesh,mesh_npz_by_geometry={row['geometry']:saved.relative_to(ROOT).as_posix()})
        p=build(cfg,spec,row['geometry']);solver=CompleteDefectSolver.from_plate(p,native_gpu=native)
        part=solver.spatial_partition(fine=np.ones(p.n,bool)) if cfg['lts_ratio']==1 else solver.spatial_partition()
        # Same saved mesh bytes, constitutive profile, configuration and source
        # manifest were checked above. Reuse its exact element-energy bound.
        solver.stability_result=dict(row['stability']);bound=solver.stability_bounds()
        if dt>=bound['safe_lts2_coarse_cutoff_s']:raise ArithmeticError('Recomputed stability failed; no propagation launched')
        free,total=cp.cuda.runtime.memGetInfo()
        estimate=memory_estimate(p,part,plan['steps']*2)
        if estimate['device_forecast_bytes']>min(cfg['device_budget_bytes'],.8*free):raise MemoryError('Actual available device memory fails unchanged-model forecast')
        import psutil
        if estimate['host_resident_bytes']+estimate['reconstruction_host_forecast_bytes']>cfg['host_budget_bytes'] or estimate['reconstruction_host_forecast_bytes']>.8*psutil.virtual_memory().available:
            raise MemoryError('Actual available RAM fails unchanged-model broadband reconstruction forecast')
        initialization_started=time.perf_counter()
        print('STATIC GPU operator verification',row['mesh_id'],row['geometry'],'(zero time steps)',flush=True)
        operator=DeviceSpatialLF2(p,part,p.drive_force(amp),native=native,budget_bytes=cfg['device_budget_bytes'],ratio=cfg['lts_ratio'])
        try:
            verification=verify_device(p,part,operator,cfg['optimization_equivalence_relative_target'])
            device_initialization_s=time.perf_counter()-initialization_started
            for level in cfg['temporal_levels']:
                N=plan['steps']*2**level;H=dt/2**level;folder=out/'runs'/row['mesh_id']/row['geometry']/f'time-{level}';folder.mkdir(parents=True,exist_ok=True);kernels=[];costs=[]
                for phase in range(cfg['lts_ratio']):
                    source=np.zeros(N*cfg['lts_ratio']+1);source[phase+1]=1.
                    engine=solver.execution(H,source,amp,partition=part,ratio=cfg['lts_ratio'],operator=operator)
                    try:
                        print(row['mesh_id'],row['geometry'],'temporal',level,'broadband phase',phase,flush=True)
                        kernel,cost=engine.run(folder/f'phase-{phase}',execute_full_plate=True,checkpoint_seconds=cfg['checkpoint_seconds'],label=f"{row['mesh_id']} {row['geometry']} time-{level} phase-{phase}")
                        kernels.append(kernel);costs.append(cost)
                    finally:engine.close();del engine
                t=np.arange(N*cfg['lts_ratio']+1)*H/cfg['lts_ratio'];sources={}
                for f in cfg['frequencies_hz']:
                    T=5/f;sources[f]=np.where(t<=T,.5*(1-np.cos(2*np.pi*t/T))*np.sin(2*np.pi*f*t),0.)
                waves=reconstruct_study(np.asarray(kernels),sources,amp,driven)
                for f,v in waves.items():
                    dest=folder/f'{f//1000}khz';dest.mkdir(parents=True,exist_ok=True);atomic_npz(dest/'waveforms.npz',time_s=np.arange(N+1)*H,voltage_v=v)
                    results[(row['mesh_id'],row['geometry'],level,f)]=(dest/'waveforms.npz',H)
                    print(row['mesh_id'],row['geometry'],'time',level,f,'Hz voltages saved; peak V',np.max(abs(v),axis=0).tolist(),
                        'kernel execution stopwatch',sum(c['elapsed_execution_s'] for c in costs),'s',flush=True)
                save(folder/'result.json',dict(complete=True,phase_costs=costs,memory=estimate,initialization=p.report,partition=part.report,
                    stability_cache_reused=True,device_initialization_and_verification_s=device_initialization_s,operator_verification=verification,
                    frequencies_hz=cfg['frequencies_hz'],all_physical_ports_preserved=True))
        finally:operator.close();p.close()
        del p,part,solver,operator;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    return collect_results(results,cfg,out)


def collect_results(results,cfg,out):
    """Postprocessing of saved voltages only; independently testable without GPU."""
    comparisons=[]
    def data(key):
        path,H=results[key]
        with np.load(path,allow_pickle=False) as z:return z['voltage_v'].copy(),H
    # Fail the study's temporal qualification rather than hiding spatial errors.
    temporal_pass=True
    for mesh in cfg['meshes']:
        for geometry in cfg['geometries']:
            for f in cfg['frequencies_hz']:
                a,Ha=data((mesh['id'],geometry,0,f));b,Hb=data((mesh['id'],geometry,1,f));dest=out/'comparisons'/mesh['id']/geometry/'temporal'/str(f)
                metric=compare_all(a,b,cfg,Ha,Hb,f,dest);comparisons.append(metric)
                for p in metric['ports'].values():
                    if p['included_in_acceptance'] and any(p[k] is None or p[k]>=cfg['temporal_target_percent'] for k in ('raw_voltage_difference_percent','normalized_wiggle_difference_percent','envelope_l2_percent')):temporal_pass=False
        for f in cfg['frequencies_hz']:
            a,Ha=data((mesh['id'],'defective',0,f));ai,_=data((mesh['id'],'intact',0,f));b,Hb=data((mesh['id'],'defective',1,f));bi,_=data((mesh['id'],'intact',1,f))
            metric=compare_all(a-ai,b-bi,cfg,Ha,Hb,f,out/'comparisons'/mesh['id']/'defect-induced'/'temporal'/str(f));comparisons.append(metric)
            for p in metric['ports'].values():
                if p['included_in_acceptance'] and any(p[k] is None or p[k]>=cfg['temporal_target_percent'] for k in ('raw_voltage_difference_percent','normalized_wiggle_difference_percent','envelope_l2_percent')):temporal_pass=False
        for f in cfg['frequencies_hz']:
            a,Ha=data((mesh['id'],'intact',1,f));b,Hb=data((mesh['id'],'defective',1,f))
            dest=out/'defect-differences'/mesh['id']/str(f);dest.mkdir(parents=True,exist_ok=True);atomic_npz(dest/'waveforms.npz',voltage_v=b-a,time_s=np.arange(len(a))*Ha)
    for previous,current in zip(cfg['meshes'][:-1],cfg['meshes'][1:]):
        for geometry in (*cfg['geometries'],'defect-induced'):
            for f in cfg['frequencies_hz']:
                if geometry=='defect-induced':
                    a,Ha=data((previous['id'],'defective',1,f));ai,_=data((previous['id'],'intact',1,f));b,Hb=data((current['id'],'defective',1,f));bi,_=data((current['id'],'intact',1,f));a=a-ai;b=b-bi
                else:a,Ha=data((previous['id'],geometry,1,f));b,Hb=data((current['id'],geometry,1,f))
                metric=compare_all(a,b,cfg,Ha,Hb,f,out/'comparisons'/('spatial-'+previous['id']+'-'+current['id'])/geometry/str(f))
                metric.update(spatial_interpretation_valid=temporal_pass);comparisons.append(metric)
    save(out/'all-results.json',dict(temporal_qualified=temporal_pass,comparisons=comparisons,production_defaults_changed=False))
    lines=['Temporal qualified: '+str(temporal_pass),'Comparison | Hz | port | raw L2 % | envelope L2 % | wiggle L2 % | raw Pearson | envelope Pearson']
    for record in comparisons:
        for port,row in record['ports'].items():
            lines.append(' | '.join(map(str,[record['comparison_path'],record['frequency_hz'],port,row['raw_voltage_difference_percent'],row['envelope_l2_percent'],row['normalized_wiggle_difference_percent'],row['correlation'],row['envelope_pearson']])))
    text='\n'.join(lines)+'\n'
    (out/'all-results.txt').write_text(text,encoding='utf-8');print(text,flush=True)
    return dict(temporal_qualified=temporal_pass,comparisons=comparisons)


def verify_device(plate,part,operator,target):
    """Static assembled-operator checks only. Never invokes a time step."""
    cp=operator.cp;rng=np.random.default_rng(7100);x=rng.normal(size=(plate.n,1))/np.sqrt(plate.m.diagonal())[:,None]*1e-12
    device_x=cp.asarray(x,order='F');device_y=cp.empty_like(device_x)
    operator.owner.apply(device_x,device_y);cp.cuda.Stream.null.synchronize()
    def relative(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))
    error=relative(cp.asnumpy(device_y),plate.action(x));projection=None
    if operator.projector is not None:
        operator.projector.apply(device_x,device_y);cp.cuda.Stream.null.synchronize();projection=relative(cp.asnumpy(device_y),part.project(x))
    if max(error,projection or 0.)>target:raise ArithmeticError(('Actual-mesh GPU/CPU equivalence failed',error,projection,target))
    return dict(action_relative_error=error,projection_relative_error=projection,target=target,time_steps=0,
        cupy_version=cp.__version__,cuda_runtime=int(cp.cuda.runtime.runtimeGetVersion()),cuda_driver=int(cp.cuda.runtime.driverGetVersion()),
        device_name=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),device_total_bytes=int(cp.cuda.runtime.memGetInfo()[1]))


def gpu_preflight(plan,out,*,native=True):
    """Actual complete layouts: assembly/static GPU actions, zero propagation."""
    from traxis.gpu_defect_complete import DeviceSpatialLF2
    cfg=plan['config'];amp=np.zeros(len(cfg['ports']));amp[next(j for j,p in enumerate(cfg['ports']) if p.get('driven',False))]=1.;rows=[]
    for row in plan['cases']:
        saved=out/row['prepared_mesh']
        if sha(saved)!=row['mesh_sha256']:raise ValueError('Prepared mesh bytes changed')
        mesh=dict(id=row['mesh_id'],mesh_npz_by_geometry={row['geometry']:saved.relative_to(ROOT).as_posix()})
        p=build(cfg,mesh,row['geometry']);solver=CompleteDefectSolver.from_plate(p,native_gpu=native)
        part=solver.spatial_partition(fine=np.ones(p.n,bool)) if cfg['lts_ratio']==1 else solver.spatial_partition()
        tick=time.perf_counter();owner=DeviceSpatialLF2(p,part,p.drive_force(amp),native=native,budget_bytes=cfg['device_budget_bytes'],ratio=cfg['lts_ratio'])
        try:check=verify_device(p,part,owner,cfg['optimization_equivalence_relative_target'])
        finally:owner.close();p.close()
        cp=owner.cp
        rows.append(dict(mesh=row['mesh_id'],geometry=row['geometry'],verification=check,device_setup_and_check_s=time.perf_counter()-tick))
        save(out/'gpu-preflight.json',dict(rows=rows,time_steps=0,full_plate_transients=0));print('STATIC GPU preflight passed',row['mesh_id'],row['geometry'],flush=True)
        del owner,p,solver,part;gc.collect();cp.get_default_memory_pool().free_all_blocks()


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--config',type=Path,default=ROOT/'configs/research/defect-complete-convergence.json');parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--execute-full-plate',action='store_true');parser.add_argument('--gpu-preflight-only',action='store_true');parser.add_argument('--ordinary-gpu',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    out.mkdir(parents=True,exist_ok=True)
    try:
        if args.prepare:
            if (out/'prepared.json').exists():raise ValueError('Prepared run already exists; preserve it and choose another output folder')
            prepare(args.config.resolve(),out)
        elif args.execute_full_plate or args.gpu_preflight_only:
            plan=json.loads((out/'prepared.json').read_bytes())
            if plan['config_sha256']!=sha(args.config) or plan['source_sha256']!=manifest() or plan['profile_sha256']!=sha(ROOT/plan['config']['material_profile']):raise ValueError('Prepared configuration/source/material changed; prepare a new folder')
            if args.gpu_preflight_only:gpu_preflight(plan,out,native=not args.ordinary_gpu)
            else:execute(plan,out,native=not args.ordinary_gpu)
        else:parser.error('Choose --prepare (assembly only), or explicitly authorized --execute-full-plate')
    except (Exception,KeyboardInterrupt) as exc:
        import traceback
        save(out/('failure-'+str(time.time_ns())+'.json'),dict(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc),traceback=traceback.format_exc(),
            completed_data_preserved=True,automatic_pod_actions=False))
        raise


if __name__=='__main__':main()
