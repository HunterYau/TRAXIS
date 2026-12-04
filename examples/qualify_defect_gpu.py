"""Paired, changing-state native CUDA graph timing on bounded coupons only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from examples.defect_unified_gpu_audit import refined_small
from examples.qualify_defect_methods import PeakMemory
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save
from traxis.fine_pzt_reduction_research import ProjectedExactComponent,FineCoupledCMS
from traxis.grouped_component_mass_research import grouped_device_exact,attach_grouped_cms_mass
from traxis.gpu_defect_cms_research import DeviceCMS
from traxis.gpu_fourth_lts_research import SnapshotSteps


def cpu_action(op,x):
    # The retained ExactCouponOperator is a vector API (g*(g@x)). Do not
    # accidentally broadcast that term into an n-by-n block for an n-by-1
    # GPU probe. The production unified frontend already handles batching.
    return op.action(x) if x.ndim==1 else np.column_stack([op.action(x[:,j]) for j in range(x.shape[1])])


def measure(op,method,stages,H,model):
    import cupy as cp
    tick=time.perf_counter();before=cp.get_default_memory_pool().used_bytes()
    if isinstance(op,FineCoupledCMS):
        owner=DeviceCMS(op,native=True);attach_grouped_cms_mass(owner,op.mass)
    else:owner=grouped_device_exact(op,native=True)
    n=op.n;initial=np.random.default_rng(111).normal(size=(n,1))*1e-18
    u=cp.asarray(initial,order='F');old=u.copy();fine=cp.ones((n,1),dtype=cp.float64)
    action=SimpleNamespace(full_into=owner.apply,local_into=owner.apply)
    executor=SnapshotSteps(action,fine,u,old,H)
    stream=cp.cuda.Stream(non_blocking=True);owner.bind_stream(stream)
    def ordinary():
        if method=='lf2':executor.lf2(1)
        elif method=='fourth':executor.me4(1)
        else:executor.cheb4(stages)
        cp.copyto(old,u);cp.copyto(u,executor.out)
    with stream:
        ordinary();stream.synchronize()
        actual=cp.asnumpy(u);a=-cpu_action(op,initial)
        if method=='lf2':expected=H*H*a
        else:
            from traxis.fourth_lts_research import cheb4_coefficients
            coeff=(1/12,) if method=='fourth' else cheb4_coefficients(stages)
            base=-cpu_action(op,a);v=coeff[-1]*base
            for c in coeff[-2::-1]:v=H*H*cpu_action(op,v)+c*base
            expected=H*H*a+H**4*v
        increment_error=float(np.linalg.norm((actual-initial)-expected)/np.linalg.norm(expected))
        if increment_error>2e-8:raise ArithmeticError(('GPU step increment mismatch',increment_error))
        cp.copyto(u,cp.asarray(initial));cp.copyto(old,u);stream.synchronize()
        tick_capture=time.perf_counter();stream.begin_capture()
        for _ in range(16):ordinary()
        graph=stream.end_capture();capture_s=time.perf_counter()-tick_capture
        setup_s=time.perf_counter()-tick;owned=cp.get_default_memory_pool().used_bytes()-before
        mass=(op.r.T@model.m@op.r).tocsc()
        def effective(x):
            ax=cpu_action(op,x)
            if method=='lf2':return ax
            base=cpu_action(op,ax);v=coeff[-1]*base
            for c in coeff[-2::-1]:v=H*H*cpu_action(op,v)+c*base
            return ax-H*H*v
        def energy(previous,current):
            du=current-previous
            return float(.5*np.sum(du*(mass@du))/(H*H)+.5*np.sum(previous*(mass@effective(current))))
        initial_energy=energy(initial,initial)
        samples=[];gpu=[];energy_drifts=[]
        for repeat in range(5):
            cp.copyto(u,cp.asarray(initial));cp.copyto(old,u);stream.synchronize()
            begin=cp.cuda.Event();end=cp.cuda.Event();begin.record(stream);start=time.perf_counter()
            for _ in range(16):graph.launch(stream=stream)
            end.record(stream);stream.synchronize();samples.append((time.perf_counter()-start)/256)
            gpu.append(cp.cuda.get_elapsed_time(begin,end)/256000)
            energy_drifts.append(abs(energy(cp.asnumpy(old),cp.asnumpy(u))/initial_energy-1))
        finite=bool(cp.isfinite(u).all())
    owner.bind_stream(cp.cuda.Stream.null)
    result=dict(method=method,stages=stages,H_s=H,step_median_s=float(np.median(samples)),
        gpu_step_median_s=float(np.median(gpu)),step_samples_s=samples,device_setup_capture_s=setup_s,
        capture_s=capture_s,device_owned_increment_bytes=int(owned),
        device_pool_total_bytes=cp.get_default_memory_pool().used_bytes(),
        step_increment_error_relative=increment_error,finite_after_256_steps=finite,
        source_free_discrete_energy_drift_relative=max(energy_drifts),
        ms_per_simulated_us=float(np.median(samples)/H*.001),
        benchmark_steps_per_repeat=256,repeats=5,graph_tile=16,changing_state=True,
        forcing_and_observation_excluded=True,precision='FP64')
    owner.close();del executor,owner,graph,u,old,fine;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    return result


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--local-cuda-root',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    if psutil.virtual_memory().available<1.2*2**30:raise MemoryError('Need 1.2 GiB free')
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.local_cuda_root,out)
    import cupy as cp
    if cp.cuda.runtime.memGetInfo()[0]<1.2*2**30:raise MemoryError('Need 1.2 GiB free GPU memory')
    temporal=json.loads((out/'temporal-summary.json').read_bytes())['candidates']
    retimed={r['name']:r['winner'] for r in json.loads((out/'retimed-summary.json').read_bytes())['rows']}
    baseline=min([r for r in temporal if r['method']=='lf2' and r['preferred_pass']],
                 key=lambda r:sum(v['measured_cpu_ms_per_simulated_us'] for v in r['per_geometry'].values()))
    # Compare stable passing settings; retain all stage choices rather than
    # assuming CPU rankings also identify the GPU winner.
    choices={}
    for r in temporal:
        if not r['preferred_pass']:continue
        key=(r['method'],r['stages'])
        if key not in choices or r['H_s']>choices[key]['H_s']:choices[key]=r
    rows=[]
    for geometry in ('intact','recessed'):
        model=refined_small(geometry)
        if geometry=='intact' and not (out/'gpu-common-first-use.json').exists():
            op=ProjectedExactComponent(model);tick=time.perf_counter()
            warm=measure(op,'lf2',2,baseline['H_s'],model)
            save(out/'gpu-common-first-use.json',dict(elapsed_s=time.perf_counter()-tick,
                warmup=warm,note='Shared libraries/JIT warmed before all paired timings; report separately'))
            del op;gc.collect()
        for name in ('exact','hp3','hp5','hp7','pzt2','pzt3','pzt4','pzt5','pzt6'):
            path=out/f'gpu-{geometry}-{name}.json'
            if path.exists():rows.append(json.loads(path.read_bytes()));continue
            tick=time.perf_counter()
            with PeakMemory() as mem:
                if name.startswith('pzt'):op=FineCoupledCMS(model,degree=int(name[3:]),full_static=True,cache=out/f'basis-{geometry}-{name}')
                else:op=ProjectedExactComponent(model,host_degree=int(name[2:]) if name.startswith('hp') else None)
            setup=time.perf_counter()-tick
            from scipy.sparse.linalg import splu
            x=np.random.default_rng(71).normal(size=(op.n,2));u=op.r@x
            dielectric=splu(model.di)
            force=op.r.T@(model.k@u+model.bi@dielectric.solve(model.bi.T@u)
                          +model.g[:,None]*(model.g@u)[None,:]/model.cap)
            mass=(op.r.T@model.m@op.r).tocsc();calculated=mass@cpu_action(op,x)
            algebra=float(np.linalg.norm(calculated-force)/np.linalg.norm(force))
            if algebra>2e-9:raise ArithmeticError(('Projected electromechanical action mismatch',algebra))
            row=dict(name=name,geometry=geometry,host_setup_s=setup,host_memory=mem.report(),dofs=op.n,
                     projected_physical_action_relative_error=algebra,
                     basis_cached=name.startswith('pzt'),lf2=measure(op,'lf2',2,baseline['H_s'],model))
            if name in retimed and retimed[name] is not None:
                row['retimed_lf2']=measure(op,'lf2',2,retimed[name]['H_s'],model)
            if name=='exact':
                row['time_methods']={r['name']:measure(op,r['method'],r['stages'],r['H_s'],model) for r in choices.values()}
            save(path,row);rows.append(row);print('GPU',geometry,name,row['lf2']['step_median_s']*1e6,'us/step',flush=True)
            del op;gc.collect()
    save(out/'gpu-summary.json',dict(rows=rows,reference_H_s=baseline['H_s'],
        hardware=dict(name=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),cupy=cp.__version__,
            runtime=cp.cuda.runtime.runtimeGetVersion(),host_ram_bytes=psutil.virtual_memory().total),
        scope='Changing-state small-component graph execution; source/observation cost excluded',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
