"""Fine 6-mm component GPU stepping and prescribed-electrode operator checks.

Same unchanged uniform LF2 step for exact/reduced. No full plate, no temporal
algorithm comparison, no aluminum reduction, no cloud operations.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,copy,gc,json,time
from pathlib import Path
import numpy as np
import psutil
from examples.defect_fine_reduction_audit import fixture
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save
from examples.qualify_defect_methods import PeakMemory
from examples.qualify_defect_gpu import measure,cpu_action
from examples.defect_optimization_gpu_check import verify_replay
from traxis.fine_pzt_basis_variants import FinePZTVariant,OPTIONS
from traxis.fine_pzt_reduction_research import ProjectedExactComponent
from traxis.fine_pzt_stability import frozen_stability


def short_operator_check(model,op):
    import cupy as cp
    from traxis.gpu_defect_cms_research import DeviceCMS
    from traxis.grouped_component_mass_research import grouped_device_exact,attach_grouped_cms_mass
    exact=isinstance(op,ProjectedExactComponent);proxy=copy.copy(op)
    if exact:
        proxy.g=np.zeros_like(op.g);owner=grouped_device_exact(proxy,native=True);g=op.g
    else:
        proxy.basis=copy.copy(op.basis);proxy.basis.open_k=op.basis.k
        owner=DeviceCMS(proxy,native=True);attach_grouped_cms_mass(owner,op.mass)
        g=np.asarray(op.j.T@op.basis.g)
    xcpu=np.random.default_rng(17).normal(size=(op.n,1));x=cp.asarray(xcpu,order='F');y=cp.empty_like(x)
    feedback=g[:,None]*(g@xcpu)[None,:]/model.cap
    if exact:
        subtract=np.empty_like(feedback)
        for cols,m in zip(op.columns,op.mass):subtract[cols]=m.solve(feedback[cols])
    else:subtract=op.mass.solve(feedback)
    expected=cpu_action(op,xcpu)-subtract
    owner.apply(x,y);cp.cuda.Stream.null.synchronize()
    relative=float(np.linalg.norm(cp.asnumpy(y)-expected)/np.linalg.norm(expected))
    if relative>2e-9:raise ArithmeticError(('Prescribed-electrode GPU operator mismatch',relative))
    replay=verify_replay(cp,lambda:owner.apply(x,y),[owner],x,y)
    physical=np.asarray(op.r@xcpu[:,0]);physical_charge=float(model.g@physical)
    gpu_charge=float(cp.sum(cp.asarray(g)*x[:,0]).get())
    readout_error=abs(gpu_charge-physical_charge)/max(abs(physical_charge),1e-300)
    top_error=abs((model.cap-gpu_charge)-(model.cap-physical_charge))/max(abs(model.cap-physical_charge),1e-300)
    if max(readout_error,top_error)>2e-9:raise ArithmeticError('GPU physical electrode/voltage observation mismatch')
    result=dict(relative_error=relative,replay=replay,loading='Ksc, full dielectric Schur, no open-port g*g.T/C term',
        source='Original -g*V input; Qtop=C*V-g.T*u',original_open_matrix_unmodified=True,
        physical_mechanical_charge_observation_relative_error=readout_error,
        full_top_charge_observation_relative_error=top_error,
        open_voltage_observation_relative_error=readout_error)
    owner.close();del owner,proxy,x,y;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    return result


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',choices=['intact','recessed'],required=True)
    p.add_argument('--variant',choices=OPTIONS,default='modal32');p.add_argument('--local-cuda-root',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    result=out/f'gpu-{a.geometry}-{a.variant}.json'
    if result.exists():print('Fine GPU checkpoint retained',flush=True);return
    # Previous same-mesh native GPU audit measured ~1.71 GiB peak host RSS
    # for CMS (8 modes), with reference/candidate owners released in turn.
    if psutil.virtual_memory().available<2.5*2**30:raise MemoryError('Need 2.5 GiB free for sequential fine GPU setup')
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.local_cuda_root,out)
    import cupy as cp
    if cp.cuda.runtime.memGetInfo()[0]<2*2**30:raise MemoryError('Need 2 GiB free device headroom')
    model=fixture(a.geometry);bound=frozen_stability(model)
    H=.8*bound['uniform_LF2_sufficient_cutoff_s']
    save(out/f'stability-{a.geometry}.json',bound)
    rows=[]
    for name in dict.fromkeys(('reference','degree6',a.variant)):
        tick=time.perf_counter()
        with PeakMemory() as memory:
            op=ProjectedExactComponent(model) if name=='reference' else FinePZTVariant(model,variant=name,cache=out/f'basis-{name}')
        setup=time.perf_counter()-tick
        if name=='reference':
            # Warm shared CUDA libraries and kernels before paired timings.
            common=measure(op,'lf2',2,H,model)
            save(out/f'gpu-common-{a.geometry}.json',common)
        record=measure(op,'lf2',2,H,model)
        driven=short_operator_check(model,op)
        rows.append(dict(name=name,dofs=op.n,cached_host_setup_s=setup,host_memory=memory.report(),
            basis=None if name=='reference' else op.basis.report,stepping=record,driven_operator=driven))
        print('Fine GPU',a.geometry,name,record['step_median_s']*1000,'ms/step',flush=True)
        del op;gc.collect()
    baseline=next(r for r in rows if r['name']=='reference')
    selected=next(r for r in rows if r['name']==a.variant)
    previous=next(r for r in rows if r['name']=='degree6')
    save(result,dict(geometry=a.geometry,variant=a.variant,rows=rows,
        measured_same_step_speedup=baseline['stepping']['step_median_s']/selected['stepping']['step_median_s'],
        original_degree6_same_step_speedup=baseline['stepping']['step_median_s']/previous['stepping']['step_median_s'],
        adjusted_vs_original_degree6_step_cost=selected['stepping']['step_median_s']/previous['stepping']['step_median_s'],
        H_s=H,stability=bound,hardware=dict(name=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
            total_vram_bytes=cp.cuda.runtime.memGetInfo()[1],cupy=cp.__version__,
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),cuda_driver=cp.cuda.runtime.driverGetVersion()),
        host_peak_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        no_larger_step_speedup_assumed=True,scope='Paired changing-state component GPU timing; source/output copy excluded',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
