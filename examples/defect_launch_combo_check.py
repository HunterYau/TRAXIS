"""Small PZT32 + causal-rotation compatibility/timing, not a plate runner."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from traxis.fine_pzt_basis_variants import FinePZTVariant
from traxis.defect_dynamic_transient import CausalCondensedComponent
from examples.defect_fine_reduction_audit import fixture
from examples.defect_h100_study import save


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.local_cuda_root,a.output)
    import cupy as cp
    from traxis.gpu_defect_cms_research import DeviceCMS
    from traxis.grouped_component_mass_research import attach_grouped_cms_mass
    from traxis.gpu_defect_dynamic_transient import DeviceCausalCondensed
    from traxis.gpu_fourth_lts_research import SnapshotSteps
    model=fixture('recessed',True);tick=time.perf_counter();reference=FinePZTVariant(model,variant='modal32',cache=a.output/'basis32');basis_s=time.perf_counter()-tick
    tick=time.perf_counter();rotated=CausalCondensedComponent(reference);rotation_s=time.perf_counter()-tick
    x=np.random.default_rng(66).normal(size=reference.n)*1e-12
    q=rotated.coordinate_rotation(x,True)
    error=float(np.linalg.norm(rotated.action(q)-rotated.coordinate_rotation(reference.action(x),True))/np.linalg.norm(reference.action(x)))
    force=np.asarray(reference.r.T@(-model.g));host_fraction=float(np.linalg.norm(force[:reference.host_dofs])/np.linalg.norm(force))
    rejected=False
    try:rotated.fused_lf2(q,q,1e-11,2,force,lambda t:1.,0.)
    except ValueError:rejected=True
    rows=[]
    for name,op in [('pzt32',reference),('pzt32-causal',rotated)]:
        started=time.perf_counter()
        if name=='pzt32':owner=DeviceCMS(op);attach_grouped_cms_mass(owner,op.mass)
        else:owner=DeviceCausalCondensed(op)
        u=cp.asarray((x if name=='pzt32' else q)[:,None],order='F');old=u.copy();step=SnapshotSteps(SimpleNamespace(full_into=owner.apply,local_into=owner.apply),cp.ones_like(u),u,old,1e-11)
        def one():step.lf2(1);cp.copyto(old,u);cp.copyto(u,step.out)
        stream=cp.cuda.Stream(non_blocking=True);owner.bind_stream(stream)
        with stream:
            one();stream.synchronize();stream.begin_capture()
            for _ in range(16):one()
            graph=stream.end_capture();setup=time.perf_counter()-started;samples=[]
            for repeat in range(5):
                begin=cp.cuda.Event();end=cp.cuda.Event();begin.record(stream)
                for _ in range(16):graph.launch(stream=stream)
                end.record(stream);stream.synchronize();samples.append(cp.cuda.get_elapsed_time(begin,end)/256000)
        rows.append(dict(name=name,step_s=float(np.median(samples)),samples=samples,initialization_s=setup,owned_pool_bytes=int(cp.get_default_memory_pool().used_bytes())))
        owner.close();del graph,owner,step,u,old;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    if error>2e-10 or host_fraction==0 or not rejected:raise ArithmeticError('Combination/source compatibility failed')
    result=dict(rows=rows,causal_over_pzt32_speedup=rows[0]['step_s']/rows[1]['step_s'],rotation_action_relative_error=error,basis_setup_s=basis_s,rotation_setup_s=rotation_s,
        actual_electrode_force_host_norm_fraction=host_fraction,modal_only_fusion_rejects_physical_host_drive=rejected,
        full_plate_qualified=False,production_enabled=False,full_plate_simulations=0,runpod_operations=0,
        scope='6-mm component, source-free changing-state uniform LF2, 5x256 steps; no larger-step multiplier')
    save(a.output/'combination-check.json',result);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
