"""Independent tensor/regional operator benchmarks; no full plate simulation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np


def relative(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--local-cuda-root',type=Path);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        libs=cuda_paths(args.local_cuda_root,out)
    import cupy as cp,psutil
    if min(psutil.virtual_memory().available,cp.cuda.runtime.memGetInfo()[0])<2*2**30:raise MemoryError('Need 2 GiB host/GPU headroom')
    from examples.component_gpu_operators import benchmark
    from traxis.spectral_partial import component
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.gpu_spectral_partial import DeviceTensor
    from traxis.gpu_spectral_solver_optimized import GroupTensor
    from traxis.gpu_extruded_pzt import DeviceExtrudedTensor,warp_mass_view
    from traxis.gpu_compact_pzt_geometry import CompactDeviceTensor
    root=Path(__file__).resolve().parents[1];material=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    records=[];device_info=dict(gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),cupy=cp.__version__,
        free_gpu_bytes=cp.cuda.runtime.memGetInfo()[0],available_ram_bytes=psutil.virtual_memory().available)
    for rings in (6,8):
        tick=time.perf_counter();d=component(DiskGeometry((.012,.012),.005,.0005,'top',1),material,rings=rings,sectors=64,layers=1)
        cpu_seconds=time.perf_counter()-tick
        for batches in (1,3):
            old=DeviceTensor(d.tensor);ref=old if batches==1 else GroupTensor(old,batches)
            tick=time.perf_counter();new=DeviceExtrudedTensor(d.tensor,batches);y=cp.empty(3*d.n*batches);q=cp.empty(d.n*batches);yn=cp.empty_like(y);qn=cp.empty_like(q)
            setup=time.perf_counter()-tick;rows=[]
            for mode in (0,1,2,3):
                x=cp.asarray(np.random.default_rng(463+mode).normal(size=(3 if mode==0 else 1)*d.n*batches))
                ref.apply(x,y,q,mode);new.apply(x,yn,qn,mode);cp.cuda.get_current_stream().synchronize()
                errors=[relative(cp.asnumpy(yn),cp.asnumpy(y)),relative(cp.asnumpy(qn),cp.asnumpy(q))]
                if max(errors)>2e-12:raise ArithmeticError(('GPU tensor mismatch',rings,batches,mode,errors))
                a=benchmark(cp,lambda:ref.apply(x,y,q,mode));b=benchmark(cp,lambda:new.apply(x,yn,qn,mode))
                rows.append(dict(mode=mode,maximum_relative_error=max(errors),reference=a,optimized=b,speedup=a['median_ms']/b['median_ms']))
            compact=None
            if batches==1:
                prior=CompactDeviceTensor(d.tensor);x=cp.asarray(np.random.default_rng(1).normal(size=3*d.n))
                compact=benchmark(cp,lambda:prior.apply(x,y,q,0));del prior
            record=dict(rings=rings,batches=batches,body_nodes=d.n,elements=len(d.mesh.hexahedra),rows=rows,
                reference_device_tensor_bytes=old.bytes(),optimized_device_tensor_bytes=new.bytes(),
                constructor_seconds_excluding_compilation=setup,cpu_component_assembly_seconds=cpu_seconds,
                prior_compact_mode0=compact,scope='Fixed isolated PZT action snapshots; no time marching')
            records.append(record);(out/'gpu-tensors.json').write_text(json.dumps(dict(device=device_info,cases=records,full_plate_simulations=0),indent=2))
            print('tensor',rings,batches,[(r['mode'],round(r['speedup'],3)) for r in rows],flush=True)
            del old,ref,new,x,y,q,yn,qn;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        del d;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    regional(root,out,cp,material,benchmark,warp_mass_view)


def regional(root,out,cp,material,benchmark,warp_mass_view):
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout,build_gpu_tensor
    from traxis.local_aluminum import LocalMesh,LocalAttachment
    from traxis.spectral_partial import component
    from traxis.pzt_receiver import DiskGeometry
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis import gpu_local_aluminum as reference
    from traxis import gpu_spectral_solver_optimized as optimized
    from traxis import gpu_extruded_pzt as new
    from traxis.lamb_profiles import fundamental_profile
    layout=make_layout(Plate(.08,.04,.001),(8,4,1),5,max_dofs=100000,max_device_mib=512)
    centers=[(.02,.02),(.06,.02)];mesh=LocalMesh(layout,Material(),centers,cells_per_patch_axis=4)
    geometry=lambda center,surface:DiskGeometry(center,.005,.0005,surface,1)
    data=component(geometry(centers[0],'top'),material,rings=2,sectors=16,layers=1)
    attachments=[];masses=[];first=3*mesh.n
    for center,surface,port in [(centers[0],'top','voltage'),(centers[1],'top','open'),(centers[1],'bottom','open')]:
        a=LocalAttachment(data,mesh,geometry(center,surface),first_dof=first,electrical=port)
        m=ConsistentMass(a,np.tile(mesh.diagonal,3),max_factor_mib=256)
        attachments.append(a);masses.append(m);first=a.next_dof
    n=first;load=np.zeros(n);load[attachments[0].indices]=-attachments[0].coupling
    x=cp.asarray(np.random.default_rng(195).normal(size=n));expected=None;records=[];field_reference={}
    for label in ('original_reference','original_batched','prior_exact_warp','new_extruded_warp','new_sparse_warp','new_sparse_ragged'):
        tick=time.perf_counter();base=build_gpu_tensor(layout,Material())
        if label=='original_reference':system=reference.build_system(base,mesh,attachments,masses,native=True)
        elif label=='original_batched':system=optimized.build_system(base,mesh,attachments,masses,native=True,mapped_host=False,group_electrical=False)
        elif label=='prior_exact_warp':
            system=optimized.build_system(base,mesh,attachments,masses,native=True,condensed_mass=True)
            system.research_warp=warp_mass_view(system.condensed_mass);system.inverse_mass_inplace=system.research_warp.apply
        else:system=new.build_system(base,mesh,attachments,masses,native=True,condensed_mass=True,warp_mass=True,
            pzt_backend='sparse' if label.startswith('new_sparse') else 'extruded',
            mass_backend='ragged' if label=='new_sparse_ragged' else 'warp')
        fine=reference.fine_partition(system,load)
        actions=(reference.HybridReusable if label=='original_reference' else optimized.FastReusable)(system,fine)
        projected=cp.where(cp.asarray(fine),x,0.);a=cp.empty_like(x);b=cp.empty_like(x)
        actions.full_into(x,a);actions.local_into(projected,b);actual=[cp.asnumpy(a),cp.asnumpy(b)]
        if expected is None:expected=actual
        errors=[relative(v,w) for v,w in zip(actual,expected)]
        if max(errors)>2e-10:raise ArithmeticError(('regional full/local mismatch',label,errors))
        stream=cp.cuda.Stream(non_blocking=True)
        for factor in system.native_factors:factor.bind_stream(stream)
        with stream:
            actions.full_into(x,a);actions.local_into(projected,b);stream.synchronize();stream.begin_capture()
            try:actions.full_into(x,a);actions.local_into(projected,b)
            finally:graph=stream.end_capture()
            for _ in range(4):graph.launch(stream=stream)
            samples=[]
            for _ in range(5):
                start=cp.cuda.Event();stop=cp.cuda.Event();start.record(stream)
                for _ in range(8):graph.launch(stream=stream)
                stop.record(stream);stop.synchronize();samples.append(cp.cuda.get_elapsed_time(start,stop)/8)
        graph_errors=[relative(cp.asnumpy(v),w) for v,w in zip((a,b),actual)]
        for factor in system.native_factors:factor.bind_stream()
        fields=[]
        for f in range(50000,300001,50000):
            for mode in ('S0','A0'):
                wave=fundamental_profile(f,.001,mode,Material());xyz=mesh.points();field=np.zeros(n,complex)
                field[:3*mesh.n]=(1e-9*wave.fields(xyz[:,2]-.0005)[0]*np.exp(1j*wave.wavenumber_rad_m*xyz[:,0])[None]).ravel()
                for body in attachments:
                    face=.0005 if body.geometry.surface=='top' else -.0005
                    xx=body.data.mesh.points_m[body.free_nodes,0]+body.geometry.center_xy_m[0]
                    field[body.indices[body.positions[body.nh:]]]=(1e-9*wave.fields(np.array([face]))[0]*np.exp(1j*wave.wavenumber_rad_m*xx)[None]).T
                values=[]
                for part in (field.real,field.imag):
                    inp=cp.asarray(part);actions.full_into(inp,a);values.append(cp.asnumpy(a))
                value=values[0]+1j*values[1];key=(f,mode)
                if label=='original_reference':field_reference[key]=value
                fields.append(dict(frequency_hz=f,mode=mode,acceleration_relative_error=relative(value,field_reference[key])))
        if max([*graph_errors,*[r['acceleration_relative_error'] for r in fields]])>2e-10:raise ArithmeticError('Graph/field mismatch')
        record=dict(variant=label,regional_dofs=n,pzt_mesh=[2,16,1],action_pair_ms=float(np.median(samples)),samples_ms=samples,
            full_local_relative_errors=errors,graph_relative_errors=graph_errors,fields=fields,
            core_reports=system.screen.get('advanced_pzt_core',[]),ragged_report=system.screen.get('ragged_mass'),
            component_setup_and_checks_seconds=time.perf_counter()-tick,gpu_pool_used_bytes=cp.get_default_memory_pool().used_bytes(),
            qualification='Independent random and manufactured field operator actions on bounded regional support; no time integration')
        records.append(record);print('regional',label,record['action_pair_ms'],max(errors),flush=True)
        (out/'gpu-regional.json').write_text(json.dumps(dict(cases=records,full_plate_simulations=0),indent=2))
        system.close();del system,actions,graph,base;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    # Controlled low-memory fault injection verifies the exact tensor fallback;
    # no actual allocation failure or hardware-memory exhaustion is induced.
    from unittest.mock import patch
    with patch('traxis.gpu_sparse_pzt_core.prepare',side_effect=MemoryError('injected sparse setup budget')):
        system=new.build_system(build_gpu_tensor(layout,Material()),mesh,attachments,masses,native=True,
            condensed_mass=True,warp_mass=True,pzt_backend='sparse')
    try:
        fine=reference.fine_partition(system,load);actions=optimized.FastReusable(system,fine)
        actions.full_into(x,a);error=relative(cp.asnumpy(a),expected[0])
        reports=system.screen['advanced_pzt_core']
        if error>2e-10 or not all('sparse_fallback_reason' in r for r in reports):raise ArithmeticError('Fallback verification failed')
        (out/'fallback.json').write_text(json.dumps(dict(injected_failure='MemoryError in sparse setup',
            resulting_backend='exact extruded tensor',relative_full_action_error=error,reports=reports,
            original_implementations_retained=True),indent=2))
    finally:system.close()


if __name__=='__main__':main()
