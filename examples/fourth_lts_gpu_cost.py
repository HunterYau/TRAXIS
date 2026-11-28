"""Warmed ONE-STEP snapshots on a small regional fixture. No propagation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path,required=True)
    p.add_argument('--initialization-only',action='store_true')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    libs=cuda_paths(args.local_cuda_root,out)
    import cupy as cp,psutil
    available=dict(host_ram_bytes=psutil.virtual_memory().available,gpu_free_bytes=cp.cuda.runtime.memGetInfo()[0])
    if min(available.values())<2*2**30:raise MemoryError('2 GiB host/GPU headroom; predicted fixture peak <1 GiB')
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout,build_gpu_tensor
    from traxis.local_aluminum import LocalMesh,LocalAttachment
    from traxis.spectral_partial import component
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.pzt_receiver import DiskGeometry
    from traxis.quadratic_pzt_sparse import ConsistentMass
    from traxis.gpu_aligned_elastic import build_system
    from traxis.gpu_spectral_solver_optimized import FastReusable
    from traxis.gpu_local_aluminum import fine_partition
    from traxis.gpu_fourth_lts_research import SnapshotSteps
    from examples.structured_gpu_timing import paired_actions
    start=time.perf_counter();root=Path(__file__).resolve().parents[1]
    mat=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    layout=make_layout(Plate(.16,.08,.001),(16,8,1),5,max_dofs=150000,max_device_mib=512)
    centers=[(.04,.04),(.12,.04)];mesh=LocalMesh(layout,Material(),centers,cells_per_patch_axis=4)
    geometry=lambda center,surface:DiskGeometry(center,.005,.0005,surface,1)
    data=component(geometry(centers[0],'top'),mat,rings=2,sectors=16,layers=1)
    attachments=[];masses=[];first=3*mesh.n;host=np.tile(mesh.diagonal,3)
    for center,surface,port in [(centers[0],'top','voltage'),(centers[1],'top','open'),(centers[1],'bottom','open')]:
        a=LocalAttachment(data,mesh,geometry(center,surface),first_dof=first,electrical=port)
        attachments.append(a);masses.append(ConsistentMass(a,host,max_factor_mib=256));first=a.next_dof
    load=np.zeros(first);load[attachments[0].indices]=-attachments[0].coupling
    system=build_system(build_gpu_tensor(layout,Material()),mesh,attachments,masses,native=True,condensed_mass=True,warp_mass=True,pzt_backend='sparse',host_backend='aligned')
    try:
        fine=fine_partition(system,load);actions=FastReusable(system,fine)
        u=cp.asarray(np.random.default_rng(715).normal(size=first)*1e-9);old=u.copy();H=4.7e-9
        step=SnapshotSteps(actions,fine,u,old,H);timings={};errors=[]
        def full(x):
            out=cp.empty_like(x);actions.full_into(x,out);return out
        def local(x):
            out=cp.empty_like(x);actions.local_into(x*cp.asarray(fine),out);return out
        # Independent allocating delta recurrence; no large dense matrices.
        for ratio in (1,2,4,8):
            step.me4(ratio);actual=step.out.copy();r=-full(u);ar=full(r);h=H/ratio
            if ratio==1:expected=2*u-old+H*H*r-H**4/12*ar
            else:
                c=-ar+local(r);older=cp.zeros_like(u);v=h*h*r/2-h**4/24*ar
                for j in range(1,ratio):
                    residual=r-local(v)+(j*h)**2*c/2
                    older,v=v,2*v-older+h*h*residual+h**4/12*(c-local(residual))
                expected=2*u-old+2*v
            err=float(cp.linalg.norm(actual-expected)/cp.linalg.norm(expected))
            if err>2e-10:raise ArithmeticError(('GPU Horner mismatch',ratio,err))
            errors.append(dict(ratio=ratio,relative_difference=err))
            timings[f'me4-p{ratio}']=lambda ratio=ratio:step.me4(ratio)
        from traxis.lts_configuration_research import stabilized_split_step
        for ratio in (2,4,8):
            step.lf2(ratio,.05);actual=step.out.copy()
            expected=stabilized_split_step(old,u,H,ratio,full,local,cp.zeros_like(u),nu=.05)
            err=float(cp.linalg.norm(actual-expected)/cp.linalg.norm(expected))
            if err>2e-10:raise ArithmeticError(('GPU second-order recurrence mismatch',ratio,err))
            errors.append(dict(family='lf2',ratio=ratio,relative_difference=err))
            timings[f'lf2-p{ratio}']=lambda ratio=ratio:step.lf2(ratio,.05)
        from traxis.fourth_lts_research import cheb4_coefficients
        for stages in (3,4,6):
            step.cheb4(stages);actual=step.out.copy();r=-full(u);base=-full(r)
            coeff=cheb4_coefficients(stages);power=base.copy();expected=2*u-old+H*H*r
            for j,c in enumerate(coeff):
                if j:power=H*H*local(power)
                expected+=H**4*c*power
            err=float(cp.linalg.norm(actual-expected)/cp.linalg.norm(expected))
            if err>2e-10:raise ArithmeticError(('GPU fourth Chebyshev mismatch',stages,err))
            errors.append(dict(family='cheb4',stages=stages,relative_difference=err))
            timings[f'cheb4-s{stages}']=lambda stages=stages:step.cheb4(stages)
        timings['full_only']=lambda:actions.full_into(u,step.au)
        timings['local_only']=lambda:step.local_into(u,step.au)
        cp.cuda.get_current_stream().synchronize();setup=time.perf_counter()-start
        result={} if args.initialization_only else paired_actions(cp,timings,factors=system.native_factors,repetitions=4,samples=9)
        # Initialization only: build the lifted source using matrix-free actions.
        # This launches no time propagation and does not require a static solve.
        source_init=[]
        for stages in (2,3,4):
            coeff=cheb4_coefficients(stages)
            def curvature(x):
                v=coeff[-1]*x
                for c in coeff[-2::-1]:v=H*H*local(v)+c*x
                return H**4*v
            def prepare():
                if stages==2:
                    al=full(u);a2=full(al)
                    return H*H*u-H**4/6*al+H**6/144*a2,H*H/12*u
                al=full(u);d=curvature(u)/(H*H);d0=H*H*u-curvature(al)
                ad=full(d);a2d=full(ad);return d0-H*H*ad+curvature(a2d),d
            prepare();cp.cuda.get_current_stream().synchronize();values=[]
            for _ in range(5):
                a=cp.cuda.Event();b=cp.cuda.Event();a.record();prepared=prepare();b.record();b.synchronize();values.append(cp.cuda.get_elapsed_time(a,b))
            source_init.append(dict(stages=stages,median_ms=float(np.median(values)),samples_ms=values,full_actions=2 if stages==2 else 3,local_actions=3*(stages-2),
                qualification='One source vector, component matrix-free initialization only; excludes physical system assembly and graph build'))
        result.update(dofs=first,available_before=available,setup_and_validation_seconds=setup,snapshot_buffers_bytes=step.bytes,
            source_initialization=source_init,
            gpu_pool_used_bytes=cp.get_default_memory_pool().used_bytes(),equivalence=errors,H_ns_for_cost_only=4.7,
            scope='Same 160x80 mm regional action fixture; repeated fixed-input ONE-STEP snapshots; not propagated, no stability/accuracy certification',full_plate_simulations=0,runpod_operations=0)
        (out/('gpu-initialization.json' if args.initialization_only else 'gpu-cost.json')).write_text(json.dumps(result,indent=2)+'\n')
        print(source_init if args.initialization_only else [(k,v['median_ms']) for k,v in result['results'].items()],flush=True)
    finally:system.close()

if __name__=='__main__':main()
