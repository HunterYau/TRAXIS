"""Independent component coefficient screening and optional static GPU test.

No plate propagation. All resource checks use actual local free memory.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--size',type=int,default=2);ap.add_argument('--gpu',action='store_true');ap.add_argument('--cuda-root',type=Path);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    import psutil
    minimum={1:1.5,2:2.5,4:4.}[a.size]*2**30
    if psutil.virtual_memory().available<minimum:raise MemoryError(f'Need actual {minimum/2**30:g}-GiB host headroom for this component size')
    from traxis.defect_local_inverse_mass import local_inverse
    from traxis.defect_substructured_mass import scalar_coordinates
    from traxis.defect_compact_inverse import sparsify,CompactInverseMass
    p,cfg,assembly=component(a.size);coords=scalar_coordinates(p);leaf=p.mass[0];row=[];report=dict(size=a.size,n=p.n,assembly_s=assembly,scope='Independent 150x50-mm component; no time propagation',full_plate_steps=0,runpod_operations=0)
    matrices=[('core',leaf.matrix,coords[leaf.reference.retained[leaf.core]])]+[(f'part-{j}',s.a,coords[s.ids[:,0]]) for j,s in enumerate(leaf.reference.parts) if s.a.shape[0]>2048]
    for name,A,xy in matrices:
        S,B,d,source=local_inverse(A,xy,halo=4,target=16,storage='float64',cache=a.output/'source-cache');tests=[]
        for drop in (0.,1e-5,1e-4,3e-4,.001,.003,.01):
            C=None
            for method in ('richardson','chebyshev'):
                try:
                    C,r=sparsify(S,B,drop,1e-10,method);k=r['fixed_applications'];r['streamed_matrix_bytes']=12*(k*C.nnz+(k-1)*S.nnz);tests.append(r);print('SCREEN',a.size,name,drop,method,'nnz',C.nnz,'k',k,'q',r['contraction_infinity_upper'],flush=True)
                except (ArithmeticError,ValueError) as e:tests.append(dict(drop=drop,method=method,failed=True,error=str(e)))
            del C;gc.collect()
        row.append(dict(name=name,n=A.shape[0],source=source,variants=tests));save(a.output/'screen.json',dict(report,rows=row));del S,B,d;gc.collect()
    if a.gpu:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(a.cuda_root,a.output)
        import cupy as cp
        from examples.defect_targeted_controlled_check import timed
        from traxis.defect_targeted_gpu import TargetedPlate
        x=cp.asarray(np.random.default_rng(49).normal(size=(p.n,1)),order='F');force=cp.asarray(np.random.default_rng(7).normal(size=(p.n,1)),order='F');out=cp.empty_like(x);stream=cp.cuda.Stream(non_blocking=True);wanted=p.grouped_mass.solve(cp.asnumpy(force));base=TargetedPlate(p,tolerance=1e-10,cache=a.output/'source-cache');base.bind_stream(stream);reference=timed(cp,stream,lambda:base.mass.apply(force,out),batch=8,repeats=5,launches=4);gpu=[]
        for drop in (1e-5,1e-4,.001,.003):
            for method in ('richardson','chebyshev'):
                op=None;tick=time.perf_counter()
                try:
                    op=CompactInverseMass(p,drop=drop,tolerance=1e-10,method=method,source_cache=a.output/'source-cache',cache=a.output/'compact-cache');op.bind_stream(stream);init=time.perf_counter()-tick
                    with stream:op.apply(force,out)
                    stream.synchronize();error=relative(cp.asnumpy(out),wanted)
                    if error>1e-8:raise ArithmeticError(('Physical mass solve failed',error))
                    t=timed(cp,stream,lambda:op.apply(force,out),batch=8,repeats=5,launches=4)
                    def combined():base.stiffness(x,base.force);op.apply(base.force,out)
                    ct=timed(cp,stream,combined,batch=8,repeats=5,launches=4);gpu.append(dict(drop=drop,method=method,mass=t,complete=ct,error=error,initialization_s=init,mass_speedup=reference['seconds']/t['seconds'],report=op.report));print('GPU',a.size,drop,method,'mass ms',t['seconds']*1e3,'complete ms',ct['seconds']*1e3,flush=True)
                except (ArithmeticError,ValueError,MemoryError) as e:gpu.append(dict(drop=drop,method=method,failed=True,error=str(e)));print('REJECT',drop,method,str(e),flush=True)
                finally:
                    if op is not None:op.close();del op
                    gc.collect()
                save(a.output/'gpu.json',dict(report,reference_mass=reference,rows=gpu))
        base.close();del base,x,force,out;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    p.close()

if __name__=='__main__':main()
