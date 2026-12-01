"""Matched GPU component actions against da2a85c, not a simulation runner."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,copy,time
from pathlib import Path
import numpy as np
import psutil
from scipy.sparse.linalg import splu
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_workload_research import ThicknessSubspace
from traxis.defect_extruded_optimization import ConsistentRegionMass
from traxis.pzt_contact_coupon_research import base_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_resolution_transfer import configurations,meshes,FLOOR
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,error
from examples.defect_workload_study import candidates
from examples.defect_optimization_gpu_check import measure,verify_replay


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate',choices=[name for name in candidates() if name!='diagonal-voltage'],required=True);p.add_argument('--geometry',choices=['intact','recessed'],required=True)
    p.add_argument('--local-cuda-root',type=Path);p.add_argument('--small',action='store_true')
    p.add_argument('--leaf',action='store_true',help='Also compare exact leaf-plane condensation on top of the selected subspace')
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project component output required')
    out.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp
    from traxis.gpu_defect_extruded_optimization import DeviceDefectComponent
    from traxis.gpu_defect_workload_research import DeviceThicknessComponent,projected_operators
    available=psutil.virtual_memory().available;vram=cp.cuda.runtime.memGetInfo()
    if available<3*2**30 or vram[0]<2*2**30:raise MemoryError('Need 3 GiB host and 2 GiB device headroom')
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,_=base_patches(pm)
    config=copy.deepcopy(configurations()['defect-floor2p5um-deep16-angular4'])
    if args.small:config['host']['angular']=config['pzt']['angular']=1
    h,b=meshes(config,patches,count,FLOOR if args.geometry=='recessed' else 0.)
    model=StructuredDefectComponent(h,b,Material(),pm);spec=candidates()[args.candidate]
    tick=time.perf_counter();space=ThicknessSubspace(model,spec['host'],spec['pzt']);projected=projected_operators(model,space)
    cpu_mass=ConsistentRegionMass(space.projected_mass_inputs(),len(space.scalar_columns));projection_s=time.perf_counter()-tick
    rng=np.random.default_rng(625);rhs=np.asfortranarray(rng.normal(size=(space.r.shape[1],1)))
    physical=np.asfortranarray(space.r@rhs);xold=cp.asarray(physical,order='F');xnew=cp.asarray(rhs,order='F')
    yold=cp.empty_like(xold);ynew=cp.empty_like(xnew)
    tick=time.perf_counter();old=DeviceDefectComponent(model);old_setup=time.perf_counter()-tick
    tick=time.perf_counter();new=DeviceThicknessComponent(model,space,projected=projected);new_setup=time.perf_counter()-tick
    allocated=cp.get_default_memory_pool().used_bytes();new.apply(xnew,ynew);cp.cuda.Stream.null.synchronize()
    factor=splu(model.di);force=projected['k']@rhs+projected['bi']@factor.solve(projected['bi'].T@rhs)+projected['g'][:,None]*(projected['g']@rhs)[None,:]/model.cap
    expected=np.empty_like(force)
    positions=np.stack([np.flatnonzero(space.components==c) for c in range(3)])
    for c in range(3):expected[positions[c]]=cpu_mass.solve(force[positions[c]])
    relative=error(cp.asnumpy(ynew),expected);mass_residual=error(projected['m']@cp.asnumpy(ynew),force)
    original_force=model.k@physical+model.bi@factor.solve(model.bi.T@physical)+model.g[:,None]*(model.g@physical)[None,:]/model.cap
    force_equivalence=error(force,space.r.T@original_force)
    if max(relative,mass_residual,force_equivalence)>2e-10:raise ArithmeticError(('Reduced GPU algebra mismatch',relative,mass_residual,force_equivalence))
    baseline=measure(cp,lambda:old.apply(xold,yold),[old]);fresh=measure(cp,lambda:new.apply(xnew,ynew),[new])
    replay=verify_replay(cp,lambda:new.apply(xnew,ynew),[new],xnew,ynew)
    leaf_record=None
    if args.leaf:
        from traxis.gpu_defect_mass_leaf_research import attach_leaf_mass
        tick=time.perf_counter();leaf=attach_leaf_mass(new,cpu_mass);leaf_setup=time.perf_counter()-tick
        new.apply(xnew,ynew);cp.cuda.Stream.null.synchronize();leaf_error=error(cp.asnumpy(ynew),expected)
        if leaf_error>2e-10:raise ArithmeticError('Exact GPU leaf elimination mismatch')
        leaf_timing=measure(cp,lambda:new.apply(xnew,ynew),[new]);leaf_replay=verify_replay(cp,lambda:new.apply(xnew,ynew),[new],xnew,ynew)
        leaf_record=dict(timing=leaf_timing,setup_s=leaf_setup,report=leaf.report,relative_error=leaf_error,replay_equivalence=leaf_replay,
            incremental_leaf_speedup=fresh['graph_median_ms']/leaf_timing['graph_median_ms'],
            combined_speedup_vs_da2a85c=baseline['graph_median_ms']/leaf_timing['graph_median_ms'])
    save(out/'gpu.json',dict(candidate=args.candidate,geometry=args.geometry,small_preflight=args.small,
        original_dofs=model.nd,reduced_dofs=space.r.shape[1],original_k_nnz=model.k.nnz,reduced_k_nnz=projected['k'].nnz,
        projection_and_mass_setup_s=projection_s,reference_device_setup_s=old_setup,reduced_device_setup_s=new_setup,
        baseline_commit='da2a85c',reference=baseline,reduced=fresh,speedup=baseline['graph_median_ms']/fresh['graph_median_ms'],
        leaf=leaf_record,
        reduced_gpu_vs_same_reduced_cpu_relative_error=relative,projected_mass_residual=mass_residual,congruence_force_relative_error=force_equivalence,
        replay_equivalence=replay,subspace=space.report,device=new.report,sampled_simultaneously_owned_device_bytes=allocated,
        peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        scope='Fixed-input coupled operator application only; approximation accuracy comes from independent harmonic/transient tests',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    old.close();new.close();print('incremental speedup vs da2a85c',baseline['graph_median_ms']/fresh['graph_median_ms'],'algebra error',relative,flush=True)


if __name__=='__main__':main()
