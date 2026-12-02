"""Local component actions and small connected-model traces, never a plate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
import psutil
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,error
from examples.defect_optimization_gpu_check import measure,verify_replay
from traxis.defect_unified_solver import UnifiedDefectSolver,DefectOptions


def refined_small(geometry):
    from examples.defect_coupled_cms_study import coupon
    from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
    from traxis.defect_component_transfer_research import recessed_host
    from traxis.defect_component_optimized import StructuredDefectComponent
    from traxis.config import Material
    h,b,pm=coupon();patches,_,_=base_patches(pm)
    z=np.r_[0.,.00049375,np.linspace(.000740625,.001975,5),.003055,.003175]
    h=mesh_from_patches(patches,1,z,half_y=True,quarter_voltage=True)
    return StructuredDefectComponent(recessed_host(h,.00049375 if geometry=='recessed' else 0.),b,Material(),pm)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',choices=['intact','recessed'],required=True);p.add_argument('--small',action='store_true')
    p.add_argument('--local-cuda-root',type=Path,required=True);p.add_argument('--steps',type=int,default=1024)
    p.add_argument('--dynamic-only',action='store_true')
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp
    from traxis.gpu_native_cusparse import NativeLibrary
    hardware=dict(gpu_name=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
        gpu_total_bytes=cp.cuda.runtime.getDeviceProperties(0)['totalGlobalMem'],cupy_version=cp.__version__,
        cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),cuda_driver=cp.cuda.runtime.driverGetVersion(),
        native_library=NativeLibrary().identity,host_total_bytes=psutil.virtual_memory().total)
    if psutil.virtual_memory().available<(1.5 if args.small else 4)*2**30 or cp.cuda.runtime.memGetInfo()[0]<1.5*2**30:raise MemoryError('Component headroom insufficient')
    tick=time.perf_counter();model=refined_small(args.geometry) if args.small else fixture(args.geometry)
    assembly_s=time.perf_counter()-tick;rows=[];rng=np.random.default_rng(83)
    variants=[('exact',DefectOptions()),('hp7',DefectOptions(thickness_degree=7)),('cms',DefectOptions(pzt_modes=True)),
        ('combined',DefectOptions(pzt_modes=True,thickness_degree=7)),
        ('dynamic-cms',DefectOptions(pzt_modes=True,dynamic_condensation=True)),
        ('dynamic-combined',DefectOptions(pzt_modes=True,thickness_degree=7,dynamic_condensation=True))]
    if args.dynamic_only:variants=variants[-1:]
    for name,options in variants:
        cache=out.parent/'small-body-basis' if args.small else ROOT/'outputs/defect-optimization-audit/basis-full-static-v2'
        tick=time.perf_counter();solver=UnifiedDefectSolver(model,options,basis_cache=cache);cpu_s=time.perf_counter()-tick
        tick=time.perf_counter();device=solver.device_operator();device_s=time.perf_counter()-tick
        xcpu=rng.normal(size=(solver.n,1));x=cp.asarray(xcpu,order='F');y=cp.empty_like(x)
        device.apply(x,y);cp.cuda.Stream.null.synchronize();relative=error(cp.asnumpy(y),solver.action(xcpu))
        if relative>2e-9:raise ArithmeticError(('GPU action mismatch',name,relative))
        timing=measure(cp,lambda:device.apply(x,y),[device]);replay=verify_replay(cp,lambda:device.apply(x,y),[device],x,y)
        row=dict(name=name,dofs=solver.n,cpu_setup_s=cpu_s,device_setup_s=device_s,assembly_s=assembly_s,
            timing=timing,algebra_relative_error=relative,replay=replay,configuration=solver.report,
            device_owned_bytes=cp.get_default_memory_pool().used_bytes(),host_peak_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None))
        print('unified GPU',name,solver.n,timing['graph_median_ms'],'ms',flush=True)
        if options.dynamic_condensation:
            from traxis.gpu_defect_lts_runtime import ReferenceModalLF2
            nh=solver.nh;old=cp.asarray(rng.normal(size=(solver.n,1)),order='F');drive=cp.zeros_like(x)
            ref=ReferenceModalLF2(device,nh,drive);dm=drive[nh:];fine=np.arange(solver.n)>=nh
            snapshot=[]
            for ratio in (2,4,8):
                H=1e-10;sample=cp.zeros(ratio);expected=cp.empty_like(x)
                ref.apply(old,x,expected,H,ratio,sample);device.fused_lf2(old,x,y,H,ratio,dm,sample);cp.cuda.Stream.null.synchronize()
                rel=error(cp.asnumpy(y),cp.asnumpy(expected))
                delta_actual=(cp.asnumpy(y)-2*xcpu+cp.asnumpy(old)).ravel()
                delta_expected=(cp.asnumpy(expected)-2*xcpu+cp.asnumpy(old)).ravel()
                difference=delta_actual-delta_expected
                increment_error=float(np.sqrt(max(0.,difference@(solver.m@difference)))/max(np.sqrt(max(0.,delta_expected@(solver.m@delta_expected))),1e-300))
                if max(rel,increment_error)>2e-9:raise ArithmeticError(('Fused GPU LF2 mismatch',name,ratio,rel,increment_error))
                before=measure(cp,lambda:ref.apply(old,x,expected,H,ratio,sample),[device]);after=measure(cp,lambda:device.fused_lf2(old,x,y,H,ratio,dm,sample),[device])
                snapshot.append(dict(ratio=ratio,H_s=H,relative_error=rel,mass_norm_increment_relative_error=increment_error,reference=before,fused=after,speedup=before['graph_median_ms']/after['graph_median_ms'],stability_claim=False))
            row['fused_snapshots']=snapshot
            if args.small:
                # Deliberately declared modal mechanical source, not a fitted
                # voltage actuator or a full-plate accuracy claim.
                force=np.zeros(solver.n);force[nh:]=rng.normal(size=solver.n-nh)*1e-15
                H=1e-10;source=lambda t:np.sin(2*np.pi*300000*t)
                traces=[];reports=[]
                for fused in (False,True):
                    v,r=solver.component_trace_gpu(force,source,H,args.steps,ratio=4,fused=fused)
                    traces.append(v);reports.append(r)
                row['transient']=dict(reference=reports[0],fused=reports[1],voltage_l2_error_percent=100*error(traces[1],traces[0]),
                    speedup=reports[0]['execution_s']/reports[1]['execution_s'],source='Declared modal-region mechanical force; component regression only')
                np.savez_compressed(out/f'{name}-trace.npz',reference=traces[0],fused=traces[1],dt=H)
        rows.append(row);save(out/'checkpoint.json',dict(records=rows,geometry=args.geometry,small=args.small))
        solver.close();del solver,device,x,y;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    baseline=rows[0]
    for row in rows:row['speedup_vs_exact']=None if args.dynamic_only else baseline['timing']['graph_median_ms']/row['timing']['graph_median_ms']
    save(out/'gpu.json',dict(records=rows,hardware=hardware,geometry=args.geometry,small=args.small,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
