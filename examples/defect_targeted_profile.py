"""Size-dependent GPU operator profiling on independent 150x50-mm components.

No time propagation or production assembly. Retains old solver; explicitly
composes each new mass with the same existing mechanical/electrical action.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,time,gc,json,traceback
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save,bench

def mass_work(mass):
    rows=[]
    for f in mass.owner.factors:
        if hasattr(f,'arrays'):
            if f.__class__.__name__=='FactoredMassFactor':
                nnz=[len(a[2]) for a in f.arrays];counts=[f.report['degree']-1,f.report['degree'],f.report['degree']];kind='FSAI Chebyshev'
            else:
                nnz=[len(a[0][2]) for a in f.arrays];k=f.report['fixed_applications'];counts=[k-1,k];kind='direct local inverse corrections'
            matrix_bytes=sum(12*n*k for n,k in zip(nnz,counts));uncached_gathers=sum(8*f.nrhs*n*k for n,k in zip(nnz,counts));flops=sum(2*f.nrhs*n*k for n,k in zip(nnz,counts))
            rows.append(dict(kind=kind,n=f.n,nrhs=f.nrhs,nnz=nnz,applications=counts,streamed_matrix_bytes=matrix_bytes,uncached_vector_gather_bytes=uncached_gathers,multiply_add_flops=flops,report=f.report))
        else:rows.append(dict(kind='bounded dense FP64 block',n=f.n,nrhs=f.nrhs,matrix_bytes=f.inverse.nbytes,flops=2*f.n*f.n*f.nrhs))
    return rows

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--sizes',type=int,nargs='+',default=[1,2,4]);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_accelerated_gpu import AcceleratedPlate
    from traxis.defect_factored_mass import FactoredSharedMass
    results=[]
    for size in a.sizes:
        if psutil.virtual_memory().available<3*2**30:raise MemoryError('Actual local host headroom too small')
        p,cfg,assembly=component(size);rng=np.random.default_rng(1234);x=cp.asarray(rng.normal(size=(p.n,1)),order='F');b=cp.asarray(rng.normal(size=(p.n,1)),order='F');out=cp.empty_like(x);exact=p.action(cp.asnumpy(x));mass_exact=p.grouped_mass.solve(cp.asnumpy(b));stream=cp.cuda.Stream(non_blocking=True);tick=time.perf_counter();base=AcceleratedPlate(p,compact=True,tensor=False,mass_backend='local_inverse',mass_halo=4,mass_target=16,mass_cache=str(a.output/'baseline-cache'));base.bind_stream(stream);initialization=time.perf_counter()-tick
        row=dict(subdivision=size,n=p.n,pzt_nodes=len(p.body_mesh.points_m),assembly_s=assembly,baseline_initialization_s=initialization,rows={},scope='Independent component, static graph actions, no plate or time steps')
        for name,call in [('complete',lambda:base.apply(x,out)),('mass',lambda:base.mass.apply(b,out)),('mechanical',lambda:base.mechanical.apply(x,out)),('electrical',lambda:(out.fill(0.),base.electrical.add(x,out)))]:row['rows']['baseline_'+name]=bench(cp,stream,call,repeats=5,applications=16)
        row['baseline_mass_work']=mass_work(base.mass);row['baseline_backend']=base.report
        for power in (1,2,3):
            candidate=None;tick=time.perf_counter()
            try:
                candidate=FactoredSharedMass(p,power=power);candidate.bind_stream(stream);setup=time.perf_counter()-tick
                with stream:candidate.apply(b,out);stream.synchronize();mass_error=relative(cp.asnumpy(out),mass_exact)
                timing=bench(cp,stream,lambda:candidate.apply(b,out),repeats=5,applications=16)
                def complete():base.stiffness(x,base.force);candidate.apply(base.force,out)
                with stream:complete();stream.synchronize();action_error=relative(cp.asnumpy(out),exact)
                combined=bench(cp,stream,complete,repeats=5,applications=16)
                if max(mass_error,action_error)>1e-11:raise ArithmeticError(('FSAI exact-reference mismatch',mass_error,action_error))
                row['rows'][f'fsai_{power}']=dict(mass=timing,complete=combined,mass_relative_error=mass_error,action_relative_error=action_error,initialization_s=setup,factor_bytes=sum(f.bytes() for f in candidate.owner.factors),work=mass_work(candidate),backend=candidate.report)
                print('PROFILE',size,p.n,'power',power,'mass ms',timing['seconds']*1000,'complete ms',combined['seconds']*1000,flush=True)
            except Exception as e:row['rows'][f'fsai_{power}']=dict(failed=True,error=str(e),initialization_to_failure_s=time.perf_counter()-tick);print('PROFILE FAILED',size,power,str(e),flush=True)
            finally:
                if candidate is not None:candidate.close();del candidate
                gc.collect()
            save(a.output/f'size-{size}.json',row)
        row['sampled_gpu_pool_bytes']=cp.get_default_memory_pool().used_bytes();row['host_rss_bytes']=psutil.Process().memory_info().rss;results.append(row);save(a.output/'profile.json',dict(rows=results,hardware=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),runtime=cp.cuda.runtime.runtimeGetVersion(),full_plate_simulations=0,propagation_steps=0,runpod_operations=0))
        base.close();p.close();del base,p,x,b,out;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    bandwidth=[]
    for n in (2**18,2**20,2**23):
        x=cp.ones(n,dtype=cp.float64);y=cp.ones_like(x);z=cp.empty_like(x);stream=cp.cuda.Stream(non_blocking=True);t=bench(cp,stream,lambda:cp.add(x,y,out=z),repeats=5,applications=32);bandwidth.append(dict(elements=n,seconds=t['seconds'],logical_bytes_per_action=n*24,effective_GB_s=n*24/t['seconds']/1e9));del x,y,z;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    save(a.output/'bandwidth.json',dict(rows=bandwidth,interpretation='Logical triad bandwidth; small cases can fit cache. No H100 measurements.'))

if __name__=='__main__':main()
