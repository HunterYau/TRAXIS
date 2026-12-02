"""Fixed-input small coupon GPU actions only, never a time-marching run."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,hashlib
from pathlib import Path
import numpy as np
import psutil
from traxis.defect_coupled_cms_research import CoupledCMS,ExactCouponOperator
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.config import Material
from examples.defect_coupled_cms_study import coupon,OPTIONS
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,error
from examples.defect_optimization_gpu_check import measure,verify_replay


def graph_startup(cp,action,owner):
    """Capture, instantiate/replay and synchronize, including stream binding."""
    tick=time.perf_counter();stream=cp.cuda.Stream(non_blocking=True);owner.bind_stream(stream)
    with stream:
        stream.begin_capture()
        try:
            for _ in range(4):action()
        finally:graph=stream.end_capture()
        graph.launch(stream=stream);stream.synchronize();del graph
    owner.bind_stream(cp.cuda.Stream.null)
    return time.perf_counter()-tick


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate',choices=OPTIONS,default='response-closed');p.add_argument('--geometry',choices=['intact','recessed'],required=True)
    p.add_argument('--local-cuda-root',type=Path);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project component output required')
    out.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp
    from traxis.gpu_defect_cms_research import DeviceCMS,DeviceExactCoupon
    mem=cp.cuda.runtime.memGetInfo()
    if psutil.virtual_memory().available<1.5*2**30 or mem[0]<1.5*2**30:raise MemoryError('Small GPU plan needs 1.5 GiB free host/device memory')
    h,b,pz=coupon();model=StructuredDefectComponent(recessed_host(h,.00049375 if args.geometry=='recessed' else 0.),b,Material(),pz)
    ref=ExactCouponOperator(model);new=CoupledCMS(model,**OPTIONS[args.candidate])
    # Pay shared lazy-library/kernel startup before order-dependent setup
    # comparisons. Report this conservative common cost in BOTH totals.
    tick=time.perf_counter();warm_old=DeviceExactCoupon(ref);warm_new=DeviceCMS(new)
    for owner in (warm_old,warm_new):
        wx=cp.ones((owner.n,1),dtype=cp.float64,order='F');wy=cp.empty_like(wx);owner.apply(wx,wy)
    cp.cuda.Stream.null.synchronize();warm_old.close();warm_new.close();del warm_old,warm_new,wx,wy
    common_warmup_s=time.perf_counter()-tick
    tick=time.perf_counter();old=DeviceExactCoupon(ref);old_setup=time.perf_counter()-tick
    tick=time.perf_counter();device=DeviceCMS(new);new_setup=time.perf_counter()-tick
    rng=np.random.default_rng(331);a=np.asfortranarray(rng.normal(size=(old.n,1)));b=np.asfortranarray(rng.normal(size=(device.n,1)))
    x0=cp.asarray(a,order='F');x1=cp.asarray(b,order='F');y0=cp.empty_like(x0);y1=cp.empty_like(x1)
    old.apply(x0,y0);device.apply(x1,y1);cp.cuda.Stream.null.synchronize()
    original_error=error(cp.asnumpy(y0)[:,0],ref.action(a[:,0]));candidate_error=error(cp.asnumpy(y1)[:,0],new.action(b[:,0]))
    z=cp.empty_like(x1);device.stiffness(x1,z);cp.cuda.Stream.null.synchronize()
    stiffness_error=error(cp.asnumpy(z)[:,0],new.stiffness(b[:,0]))
    device.mass.apply(x1,z);cp.cuda.Stream.null.synchronize();mass_error=error(cp.asnumpy(z)[:,0],new.mass.solve(b[:,0]))
    core_error=None;part_errors=[]
    if hasattr(new.mass,'retained'):
        core_rhs=rng.normal(size=(len(new.mass.retained),1));device.mass.schur.rhs[:]=cp.asarray(core_rhs)
        core_actual=cp.asnumpy(device.mass.schur.solve());core_expected=new.mass.factor.solve(core_rhs);core_error=error(core_actual,core_expected)
        for p0,p1 in zip(new.mass.parts,device.mass.parts):
            prhs=rng.normal(size=p1['factor'].rhs.shape);p1['factor'].rhs[:]=cp.asarray(prhs)
            part_errors.append(error(cp.asnumpy(p1['factor'].solve()),p0.factor.solve(prhs)))
    save(out/'algebra.json',dict(original=original_error,candidate=candidate_error,stiffness=stiffness_error,mass=mass_error,
        core_factor=core_error,planar_factors=part_errors))
    if max(original_error,candidate_error)>2e-9:raise ArithmeticError(('GPU coupled action mismatch',original_error,candidate_error))
    old_capture=graph_startup(cp,lambda:old.apply(x0,y0),old);new_capture=graph_startup(cp,lambda:device.apply(x1,y1),device)
    before=measure(cp,lambda:old.apply(x0,y0),[old]);after=measure(cp,lambda:device.apply(x1,y1),[device])
    replay=verify_replay(cp,lambda:device.apply(x1,y1),[device],x1,y1)
    saving=(before['graph_median_ms']-after['graph_median_ms'])/1000
    extra=max(0.,new.report['preprocessing_s']+new_setup+new_capture-ref.report['setup_s']-old_setup-old_capture)
    sources=['traxis/defect_coupled_cms_research.py','traxis/gpu_defect_cms_research.py']
    result=dict(candidate=args.candidate,geometry=args.geometry,original_free_dofs=ref.n,reduced_free_dofs=new.n,
        reference_commit='3d753a1',reference=before,candidate_timing=after,graph_speedup=before['graph_median_ms']/after['graph_median_ms'],
        reference_cpu_setup_s=ref.report['setup_s'],candidate_cpu_setup_s=new.report['preprocessing_s'],
        reference_device_setup_s=old_setup,candidate_device_setup_s=new_setup,
        reference_graph_setup_s=old_capture,candidate_graph_setup_s=new_capture,
        additional_setup_s=extra,break_even_actions=extra/saving if saving>0 else None,
        common_first_use_warmup_s=common_warmup_s,
        estimated_cost_for_fixed_actions={str(count):dict(
            reference_s=common_warmup_s+ref.report['setup_s']+old_setup+old_capture+count*before['graph_median_ms']/1000,
            candidate_s=common_warmup_s+new.report['preprocessing_s']+new_setup+new_capture+count*after['graph_median_ms']/1000)
            for count in (100,1000,10000)},
        original_action_error=original_error,candidate_action_error=candidate_error,replay=replay,
        memory=dict(simultaneously_owned_device_bytes=cp.get_default_memory_pool().used_bytes(),vram_free_before_bytes=mem[0],
            host_rss_bytes=psutil.Process().memory_info().rss,host_peak_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None)),
        solver=new.report,source_sha256={s:hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},
        scope='Small coarse coupon, fixed independent inputs; not propagation or frozen-mesh certification',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0)
    save(out/'gpu.json',result);old.close();device.close()
    print('GPU complete action speedup',result['graph_speedup'],'extra setup',extra,'s',flush=True)


if __name__=='__main__':main()
