"""Small coupled operator snapshots only; no propagation or full plate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,gc,time
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        libs=cuda_paths(args.local_cuda_root,out)
    import cupy as cp,psutil
    if min(psutil.virtual_memory().available,cp.cuda.runtime.memGetInfo()[0])<2*2**30:raise MemoryError('Need 2 GiB host/GPU component headroom')
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout,build_gpu_tensor
    from traxis.local_aluminum import LocalMesh,LocalAttachment
    from traxis.spectral_partial import component
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis import gpu_extruded_pzt as reference
    from traxis import gpu_aligned_elastic as candidate
    from traxis.gpu_spectral_solver_optimized import FastReusable
    from traxis.gpu_local_aluminum import fine_partition
    from traxis.lamb_profiles import fundamental_profile
    root=Path(__file__).resolve().parents[1];mat=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    layout=make_layout(Plate(.16,.08,.001),(16,8,1),5,max_dofs=150000,max_device_mib=512)
    centers=[(.04,.04),(.12,.04)];mesh=LocalMesh(layout,Material(),centers,cells_per_patch_axis=4)
    geometry=lambda center,surface:DiskGeometry(center,.005,.0005,surface,1)
    data=component(geometry(centers[0],'top'),mat,rings=2,sectors=16,layers=1)
    attachments=[];masses=[];first=3*mesh.n;host=np.tile(mesh.diagonal,3)
    for center,surface,port in [(centers[0],'top','voltage'),(centers[1],'top','open'),(centers[1],'bottom','open')]:
        a=LocalAttachment(data,mesh,geometry(center,surface),first_dof=first,electrical=port)
        attachments.append(a);masses.append(ConsistentMass(a,host,max_factor_mib=256));first=a.next_dof
    x=cp.asarray(np.random.default_rng(576).normal(size=first));load=np.zeros(first);load[attachments[0].indices]=-attachments[0].coupling
    records=[];expected=None;manufactured={}
    for name in ('previous_best','aligned','blocks','node','node_jump'):
        tick=time.perf_counter();builder=reference.build_system if name=='previous_best' else candidate.build_system
        options={} if name=='previous_best' else dict(host_backend=name)
        system=builder(build_gpu_tensor(layout,Material()),mesh,attachments,masses,native=True,condensed_mass=True,warp_mass=True,pzt_backend='sparse',**options)
        fine=fine_partition(system,load);actions=FastReusable(system,fine);projected=cp.where(cp.asarray(fine),x,0.)
        a=cp.empty_like(x);b=cp.empty_like(x);actions.full_into(x,a);actions.local_into(projected,b)
        values=[cp.asnumpy(a),cp.asnumpy(b)]
        if expected is None:expected=values
        errors=[float(np.linalg.norm(v-w)/np.linalg.norm(w)) for v,w in zip(values,expected)]
        if max(errors)>2e-10:raise ArithmeticError((name,errors))
        stream=cp.cuda.Stream(non_blocking=True)
        for factor in system.native_factors:factor.bind_stream(stream)
        with stream:
            actions.full_into(x,a);actions.local_into(projected,b);stream.synchronize();stream.begin_capture()
            try:actions.full_into(x,a);actions.local_into(projected,b)
            finally:graph=stream.end_capture()
            samples=[]
            for _ in range(3):graph.launch(stream=stream)
            for _ in range(5):
                start=cp.cuda.Event();stop=cp.cuda.Event();start.record(stream)
                for _ in range(8):graph.launch(stream=stream)
                stop.record(stream);stop.synchronize();samples.append(cp.cuda.get_elapsed_time(start,stop)/8)
        for factor in system.native_factors:factor.bind_stream()
        from examples.component_gpu_operators import benchmark
        hsystem=system.stiffness.storage.base
        def host_pair():
            hsystem.launch(x[:3*mesh.n],a[:3*mesh.n],local=False)
            hsystem.launch(projected[:3*mesh.n],b[:3*mesh.n],local=True)
        host_timing=benchmark(cp,host_pair)
        fields=[];xyz=mesh.points()
        for f in range(50000,300001,50000):
            for mode in ('S0','A0'):
                wave=fundamental_profile(f,.001,mode,Material());field=np.zeros(first,complex)
                field[:3*mesh.n]=(1e-9*wave.fields(xyz[:,2]-.0005)[0]*np.exp(1j*wave.wavenumber_rad_m*xyz[:,0])[None]).ravel()
                for body in attachments:
                    z=.0005 if body.geometry.surface=='top' else -.0005;xx=body.data.mesh.points_m[body.free_nodes,0]+body.geometry.center_xy_m[0]
                    field[body.indices[body.positions[body.nh:]]]=(1e-9*wave.fields(np.array([z]))[0]*np.exp(1j*wave.wavenumber_rad_m*xx)[None]).T
                parts=[]
                for part in (field.real,field.imag):actions.full_into(cp.asarray(part),a);parts.append(cp.asnumpy(a))
                val=parts[0]+1j*parts[1];key=(f,mode)
                if name=='previous_best':manufactured[key]=val
                err=float(np.linalg.norm(val-manufactured[key])/np.linalg.norm(manufactured[key]))
                if err>2e-9:raise ArithmeticError(('manufactured',name,f,mode,err))
                fields.append(dict(frequency_hz=f,mode=mode,relative_acceleration_difference=err))
        rec=dict(variant=name,vector_dofs=first,regional_shape_m=[.16,.08,.001],mesh=mesh.report,
            action_pair_ms=float(np.median(samples)),samples_ms=samples,full_local_relative_errors=errors,fields=fields,
            host_only_pair_timing=host_timing,
            setup_and_checks_seconds=time.perf_counter()-tick,host_report=system.screen.get('structured_host_research'),
            gpu_pool_used_bytes=cp.get_default_memory_pool().used_bytes(),scope='Independent random/manufactured small regional actions; no time simulation')
        records.append(rec);(out/'hybrid.json').write_text(json.dumps(dict(cases=records,full_plate_simulations=0),indent=2))
        print(name,rec['action_pair_ms'],max(errors),flush=True)
        system.close();del system,actions,graph,a,b;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    # Main performance comparison: one shared system/factors, warmed clocks,
    # all host adapters retained and graph order randomized between samples.
    from examples.structured_gpu_timing import paired_actions
    from traxis.gpu_aligned_elastic import AlignedMappedHost,AlignedBlocksHost,NodeMappedHost
    from traxis.gpu_jump_elastic import JumpElasticity
    system=reference.build_system(build_gpu_tensor(layout,Material()),mesh,attachments,masses,native=True,
        condensed_mass=True,warp_mass=True,pzt_backend='sparse')
    try:
        storage=system.stiffness.storage;old=storage.base;ref=old.reference
        hosts=dict(previous_best=old,aligned=AlignedMappedHost(ref),blocks=AlignedBlocksHost(ref),node=NodeMappedHost(ref))
        hosts['node_jump']=NodeMappedHost(ref)
        hosts['node_jump'].node=JumpElasticity(layout,Material(),mapping=mesh.old_to_new,output_scalar_dofs=mesh.n)
        fine=fine_partition(system,load);projected=cp.where(cp.asarray(fine),x,0.);a=cp.empty_like(x);b=cp.empty_like(x)
        callbacks={};keepers=[]
        for name,h in hosts.items():
            storage.base=h;action=FastReusable(system,fine);keepers.append(action)
            def pair(h=h,action=action):
                storage.base=h;action.full_into(x,a);action.local_into(projected,b)
            def host_pair(h=h):
                h.launch(x[:3*mesh.n],a[:3*mesh.n],local=False);h.launch(projected[:3*mesh.n],b[:3*mesh.n],local=True)
            callbacks[name+'/total']=pair;callbacks[name+'/host']=host_pair
            if name=='previous_best':
                def two_full(h=h,action=action):
                    storage.base=h;action.full_into(x,a);action.full_into(x,b)
                callbacks['fourth_order_two_full/total']=two_full
        result=paired_actions(cp,callbacks,factors=system.native_factors)
        (out/'paired-hybrid.json').write_text(json.dumps(result,indent=2))
        print('paired',[(k,round(v['median_ms'],6)) for k,v in result['results'].items()],flush=True)
    finally:system.close()


if __name__=='__main__':main()
