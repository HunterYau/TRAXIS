"""Only isolated coupon operators; no plate simulation or time integration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_extruded_optimization import ConsistentRegionMass,SeparatedDielectric
from traxis.defect_component_transfer_research import recessed_host
from traxis.pzt_contact_coupon_research import mesh_from_patches,base_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error


def measure(cp,action,owners):
    stream=cp.cuda.Stream(non_blocking=True)
    for owner in owners:owner.bind_stream(stream)
    with stream:
        action();stream.synchronize()
        ordinary=[]
        for _ in range(3):
            a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream)
            started=time.perf_counter()
            for _ in range(6):action()
            b.record(stream);b.synchronize()
            ordinary.append(dict(event_ms=cp.cuda.get_elapsed_time(a,b)/6,wall_ms=1000*(time.perf_counter()-started)/6))
        action();stream.synchronize();stream.begin_capture()
        try:
            for _ in range(4):action()
        finally:graph=stream.end_capture()
        for _ in range(2):graph.launch(stream=stream)
        stream.synchronize();samples=[];walls=[]
        for _ in range(3):
            a=cp.cuda.Event();b=cp.cuda.Event();a.record(stream);started=time.perf_counter()
            for _ in range(6):graph.launch(stream=stream)
            b.record(stream);b.synchronize();samples.append(cp.cuda.get_elapsed_time(a,b)/24);walls.append(1000*(time.perf_counter()-started)/24)
        del graph
    for owner in owners:owner.bind_stream(cp.cuda.Stream.null)
    return dict(graph_median_ms=float(np.median(samples)),graph_event_samples_ms=samples,graph_wall_samples_ms=walls,
        ordinary_event_median_ms=float(np.median([s['event_ms'] for s in ordinary])),ordinary_samples=ordinary,
        graph_capture_success=True)


def verify_replay(cp,action,owners,x,y):
    """Change device input after capture: reject a graph replaying stale data."""
    stream=cp.cuda.Stream(non_blocking=True)
    for owner in owners:owner.bind_stream(stream)
    with stream:
        action();stream.synchronize();before=y.copy();stream.begin_capture()
        try:action()
        finally:graph=stream.end_capture()
        x*=.75;graph.launch(stream=stream);stream.synchronize()
        first=error(cp.asnumpy(y),.75*cp.asnumpy(before))
        x/=.75;graph.launch(stream=stream);stream.synchronize()
        second=error(cp.asnumpy(y),cp.asnumpy(before));del graph
    for owner in owners:owner.bind_stream(cp.cuda.Stream.null)
    if max(first,second)>2e-10:raise ArithmeticError('Captured action failed changed-input equivalence')
    return dict(changed_input_relative_error=first,restored_input_relative_error=second)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--case',choices=['small','frozen'],default='small');p.add_argument('--geometry',choices=['intact','recessed'],default='recessed')
    p.add_argument('--local-cuda-root',type=Path)
    p.add_argument('--combined-only',action='store_true',help='Measure complete retained vs optimized component actions without repeating individual measurements')
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp,psutil
    from traxis.gpu_cached_lu import CachedLU
    from traxis.gpu_native_cusparse import NativeCachedLU,NativeLibrary
    from traxis.gpu_defect_extruded_optimization import DeviceConsistentRegionMass,DeviceSeparatedDielectric,DeviceDefectComponent
    available=psutil.virtual_memory().available;vram=cp.cuda.runtime.memGetInfo()
    if available<2*2**30 or vram[0]<2*2**30:raise MemoryError('Need 2 GiB free host/device component headroom')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,_=base_patches(pm)
    depth=.00049375 if args.geometry=='recessed' else 0.
    if args.case=='frozen':
        from examples.defect_resolution_transfer import meshes,configurations
        host,body=meshes(configurations()['defect-floor2p5um-deep16-angular4'],patches,count,depth)
    else:
        host=recessed_host(mesh_from_patches(patches,2,[0,.00049375,.0015,.003175],half_y=True,quarter_voltage=True),depth)
        body=mesh_from_patches(patches[:count],2,[0,.00002,.00008,.0002],half_y=True,quarter_voltage=True)
    model=StructuredDefectComponent(host,body,Material(),pm);positions=np.stack([np.flatnonzero(model.components==c) for c in range(3)])
    if args.combined_only:
        rhs=np.asfortranarray(np.random.default_rng(91).normal(size=(model.nd,1)))
        x=cp.asarray(rhs,order='F');y=cp.empty_like(x);z=cp.empty_like(x)
        before=cp.get_default_memory_pool().used_bytes();tick=time.perf_counter()
        old=DeviceDefectComponent(model,separated_electrical=False,mass_backend='reference')
        old_setup=time.perf_counter()-tick;tick=time.perf_counter();new=DeviceDefectComponent(model)
        new_setup=time.perf_counter()-tick;allocated=cp.get_default_memory_pool().used_bytes()-before
        old.apply(x,y);new.apply(x,z);cp.cuda.Stream.null.synchronize();relative=error(cp.asnumpy(z),cp.asnumpy(y))
        if relative>2e-10:raise ArithmeticError('Combined reference mismatch')
        original=measure(cp,lambda:old.apply(x,y),[old]);optimized=measure(cp,lambda:new.apply(x,z),[new])
        save(out/'combined-only.json',dict(case=args.case,geometry=args.geometry,mechanical_dofs=model.nd,
            reference=original,optimized=optimized,speedup=original['graph_median_ms']/optimized['graph_median_ms'],relative_error=relative,
            reference_initialization_s=old_setup,optimized_initialization_s=new_setup,simultaneously_owned_device_bytes=allocated,
            peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
            measured_scope='Isolated complete M^-1K component action, no time integration',full_plate_simulations=0,runpod_operations=0))
        old.close();new.close();print('combined speedup',original['graph_median_ms']/optimized['graph_median_ms'],'error',relative,flush=True)
        return
    columns=positions[0];hs=model.hmap[:model.nh,:][:,columns];ts=model.t[:len(body.points_m),:][:,columns]
    cpu=ConsistentRegionMass([(model.host_tensor,2700.,hs),(model.body_tensor,pm.density_kg_m3,ts)],len(columns))
    matrix=model.m[columns][:,columns].tocsc();rng=np.random.default_rng(674);rhs=np.asfortranarray(rng.normal(size=(len(columns),3)))
    cpu_ref=splu(matrix,permc_spec='MMD_AT_PLUS_A');library=NativeLibrary()
    before_gpu=cp.get_default_memory_pool().used_bytes();tick=time.perf_counter()
    ref=NativeCachedLU(CachedLU(cpu_ref,3),library);new=DeviceConsistentRegionMass(cpu)
    setup=time.perf_counter()-tick;x=cp.asarray(rhs,order='F');y=cp.empty_like(x)
    ref.rhs[:]=x;expected=ref.solve();new.apply(x,y);cp.cuda.Stream.null.synchronize()
    cpu_error=error(cp.asnumpy(y),cpu_ref.solve(rhs));gpu_error=error(cp.asnumpy(y),cp.asnumpy(expected))
    if max(cpu_error,gpu_error)>2e-10:raise ArithmeticError(('GPU mass mismatch',cpu_error,gpu_error))
    def old_mass():ref.rhs[:]=x;ref.solve()
    old=measure(cp,old_mass,[ref]);fresh=measure(cp,lambda:new.apply(x,y),[new])
    replay_mass=verify_replay(cp,lambda:new.apply(x,y),[new],x,y)
    mass=dict(reference=old,optimized=fresh,speedup=old['graph_median_ms']/fresh['graph_median_ms'],
        cpu_relative_error=cpu_error,gpu_reference_relative_error=gpu_error,setup_s=setup,
        reference_device_factor_bytes=ref.bytes(),operator_report=new.report,replay_equivalence=replay_mass)
    ref.close();new.close();del ref,new,cpu_ref;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    electrical=SeparatedDielectric(model.body_tensor,pm.stress_charge[2]);new=DeviceSeparatedDielectric(electrical)
    cpu_ref=splu(model.di,permc_spec='MMD_AT_PLUS_A');ref=NativeCachedLU(CachedLU(cpu_ref,3),library)
    rhs=np.asfortranarray(rng.normal(size=(len(model.inside),3)));x=cp.asarray(rhs,order='F');y=cp.empty_like(x)
    ref.rhs[:]=x;expected=ref.solve();new.apply(x,y);cp.cuda.Stream.null.synchronize()
    electric_error=error(cp.asnumpy(y),cp.asnumpy(expected))
    if electric_error>2e-10:raise ArithmeticError(('GPU dielectric mismatch',electric_error))
    def old_electric():ref.rhs[:]=x;ref.solve()
    old=measure(cp,old_electric,[ref]);fresh=measure(cp,lambda:new.apply(x,y),[new])
    replay_electric=verify_replay(cp,lambda:new.apply(x,y),[new],x,y)
    electric=dict(reference=old,optimized=fresh,speedup=old['graph_median_ms']/fresh['graph_median_ms'],relative_error=electric_error,
        reference_factor_bytes=ref.bytes(),operator_report=new.report,replay_equivalence=replay_electric)
    ref.close();new.close();del ref,new;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    # Combined operator: compare all mechanical/electrical terms and mass.
    rhs=np.asfortranarray(rng.normal(size=(model.nd,1)));x=cp.asarray(rhs,order='F');y=cp.empty_like(x)
    combined=DeviceDefectComponent(model);combined.apply(x,y);cp.cuda.Stream.null.synchronize()
    force=model.k@rhs+model.bi@cpu_ref.solve(model.bi.T@rhs)+model.g[:,None]*(model.g@rhs)[None,:]/model.cap
    expected=np.empty_like(force)
    for c in range(3):expected[positions[c]]=cpu.solve(force[positions[c]])
    coupled_error=error(cp.asnumpy(y),expected)
    if coupled_error>2e-10:raise ArithmeticError(('Combined action mismatch',coupled_error))
    accelerated=measure(cp,lambda:combined.apply(x,y),[combined])
    replay_combined=verify_replay(cp,lambda:combined.apply(x,y),[combined],x,y)
    # Compare the same combined action retaining the full electrical factor.
    retained=DeviceDefectComponent(model,separated_electrical=False)
    unseparated=measure(cp,lambda:retained.apply(x,y),[retained]);retained.close()
    rows=[]
    if args.case=='frozen':
        folder=ROOT/'outputs/defect-resolution-transfer/run-001'/('defect-candidates' if depth else 'candidates')/'defect-floor2p5um-deep16-angular4'
        for f in FREQUENCIES:
            data=np.load(folder/f'{f}.npz')
            for mode in ('S0','A0'):
                u=data[f'{mode}_mechanical_displacement_m'];phi=data[f'{mode}_full_potential_v'];v=phi[np.argmax(body.points_m[:,2])]
                # Compare actual mechanical charge/voltage and operator on saved fields.
                xr=cp.asarray(np.asfortranarray(u.real[:,None]));xi=cp.asarray(np.asfortranarray(u.imag[:,None]))
                combined.stiffness(xr,y);vr=float(cp.asnumpy(combined.voltage)[0,0]);fr=cp.asnumpy(y).ravel()
                combined.stiffness(xi,y);vi=float(cp.asnumpy(combined.voltage)[0,0]);fi=cp.asnumpy(y).ravel()
                voltage=complex(vr,vi);expected=model.k@u+model.bi@(cpu_ref.solve((model.bi.T@u).real)+1j*cpu_ref.solve((model.bi.T@u).imag))+model.g*(model.g@u)/model.cap
                rows.append(dict(frequency_hz=f,mode=mode,voltage_v=voltage,reference_voltage_v=complex(v),
                    voltage_relative_error_percent=100*abs(voltage-v)/max(abs(v),1e-30),force_relative_error=error(fr+1j*fi,expected)))
    combined.close();cp.cuda.Stream.null.synchronize()
    record=dict(case=args.case,geometry=args.geometry,mechanical_dofs=model.nd,available_host_before_bytes=available,free_gpu_before_bytes=vram[0],
        gpu_total_bytes=vram[1],gpu_name=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),native_library=library.identity,
        mass=mass,electrical=electric,combined=dict(relative_error=coupled_error,separated=accelerated,retained_electrical=unseparated,
            separated_speedup=unseparated['graph_median_ms']/accelerated['graph_median_ms'],replay_equivalence=replay_combined),saved_fields=rows,
        sampled_gpu_pool_used_bytes=cp.get_default_memory_pool().used_bytes(),peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        scope='Isolated operator applications, no time integration',full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0)
    save(out/'gpu.json',record);print('GPU mass speedup',mass['speedup'],'electric',electric['speedup'],'combined error',coupled_error,flush=True)


if __name__=='__main__':main()
