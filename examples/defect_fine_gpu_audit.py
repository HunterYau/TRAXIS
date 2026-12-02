"""Matched complete GPU component actions; no time marching or plate launch."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,time,json
from pathlib import Path
import numpy as np
import psutil
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,error
from examples.defect_optimization_gpu_check import measure,verify_replay
from examples.defect_cms_gpu_check import graph_startup
from traxis.fine_pzt_reduction_research import FineCoupledCMS,ProjectedExactComponent
from traxis.grouped_component_mass_research import grouped_device_exact,attach_grouped_cms_mass


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--basis-cache',type=Path,required=True)
    p.add_argument('--geometry',choices=['intact','recessed'],required=True);p.add_argument('--small',action='store_true')
    p.add_argument('--local-cuda-root',type=Path);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    out.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp
    from traxis.gpu_defect_cms_research import DeviceExactCoupon,DeviceCMS
    if psutil.virtual_memory().available<(1 if args.small else 3.8)*2**30 or cp.cuda.runtime.memGetInfo()[0]<2*2**30:raise MemoryError('Component GPU audit needs free host/device headroom')
    tick=time.perf_counter();model=fixture(args.geometry,args.small);model_s=time.perf_counter()-tick
    reference=ProjectedExactComponent(model);rng=np.random.default_rng(900);records=[]
    tick=time.perf_counter();warm=DeviceExactCoupon(reference);wx=cp.ones((warm.n,1),dtype=cp.float64,order='F');wy=cp.empty_like(wx)
    warm.apply(wx,wy);cp.cuda.Stream.null.synchronize();warm.close();del warm,wx,wy;gc.collect();common_startup=time.perf_counter()-tick
    def benchmark(name,cpu,device_factory,extra_setup=0.,pipeline=False):
        tick=time.perf_counter();owner=device_factory();device_s=time.perf_counter()-tick
        xcpu=np.asfortranarray(rng.normal(size=(cpu.n,1)));x=cp.asarray(xcpu,order='F');y=cp.empty_like(x)
        owner.apply(x,y);cp.cuda.Stream.null.synchronize();relative=error(cp.asnumpy(y)[:,0],cpu.action(xcpu[:,0]))
        if relative>2e-9:raise ArithmeticError((name,'GPU algebra mismatch',relative))
        capture_s=graph_startup(cp,lambda:owner.apply(x,y),owner);timing=measure(cp,lambda:owner.apply(x,y),[owner])
        replay=verify_replay(cp,lambda:owner.apply(x,y),[owner],x,y)
        record=dict(name=name,dofs=cpu.n,timing=timing,gpu_cpu_relative_error=relative,replay=replay,
            cpu_setup_s=cpu.report.get('preprocessing_s',cpu.report.get('setup_s')),device_setup_s=device_s,graph_setup_s=capture_s,
            extra_cold_basis_setup_s=extra_setup,owned_device_bytes=cp.get_default_memory_pool().used_bytes(),
            host_peak_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),configuration=owner.report)
        record['total_cold_setup_s']=model_s+common_startup+record['cpu_setup_s']+device_s+capture_s+extra_setup
        if pipeline:
            middle=cp.empty_like(x);owner.apply(x,middle);owner.apply(middle,y);cp.cuda.Stream.null.synchronize()
            record['dependent_two_action_error']=error(cp.asnumpy(y)[:,0],cpu.action(cpu.action(xcpu[:,0])))
            pair=measure(cp,lambda:(owner.apply(x,middle),owner.apply(middle,y)),[owner])
            record['dependent_two_action_timing']=pair
            record['per_action_pipeline_ratio']=pair['graph_median_ms']/(2*timing['graph_median_ms'])
        owner.close();del owner,x,y;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        records.append(record);save(out/'checkpoint.json',dict(records=records,model_s=model_s,common_startup_s=common_startup))
        print('component GPU',name,timing['graph_median_ms'],'ms',flush=True)
    benchmark('exact-sequential-free-reference',reference,lambda:DeviceExactCoupon(reference))
    benchmark('exact-grouped-free-reference',reference,lambda:grouped_device_exact(reference))
    hp=ProjectedExactComponent(model,host_degree=7)
    benchmark('hp7-exact-grouped',hp,lambda:grouped_device_exact(hp));del hp;gc.collect()
    for degree,hi,name in ((None,.001975,'cms-static-grouped'),(7,.001975,'cms-static-hp7-grouped'),(9,.003055,'cms-static-wide9-grouped')):
        cpu=FineCoupledCMS(model,degree=4,host_degree=degree,host_hi=hi,full_static=True,cache=args.basis_cache)
        cold=max(0.,cpu.basis.report['setup_s']-cpu.basis.report.get('load_s',0.))
        def device_factory():
            result=DeviceCMS(cpu);attach_grouped_cms_mass(result,cpu.mass);return result
        benchmark(name,cpu,device_factory,extra_setup=cold,pipeline=degree==7)
        del cpu;gc.collect()
    baseline=next(r for r in records if r['name']=='exact-grouped-free-reference')
    for r in records:
        r['speedup_vs_grouped_exact']=baseline['timing']['graph_median_ms']/r['timing']['graph_median_ms']
        saving=(baseline['timing']['graph_median_ms']-r['timing']['graph_median_ms'])/1000
        r['cold_break_even_actions']=max(0.,r['total_cold_setup_s']-baseline['total_cold_setup_s'])/saving if saving>0 else None
        r['cost_for_fixed_actions_s']={str(n):r['total_cold_setup_s']+n*r['timing']['graph_median_ms']/1000 for n in (1000,10000,100000)}
    save(out/'gpu.json',dict(records=records,model_s=model_s,common_startup_s=common_startup,geometry=args.geometry,small=args.small,
        comparison='All variants use same frozen geometry and homogeneous constraints; no speedup multiplication',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
