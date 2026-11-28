"""Nominal isolated PZT sparse-core comparisons; no plate time integration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path)
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if args.local_cuda_root:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        libs=cuda_paths(args.local_cuda_root,out)
    import cupy as cp,psutil
    if min(psutil.virtual_memory().available,cp.cuda.runtime.memGetInfo()[0])<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    from traxis.spectral_partial import component
    from traxis.pzt_receiver import DiskGeometry
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.gpu_spectral_partial import DeviceTensor
    from traxis.gpu_spectral_solver_optimized import GroupTensor
    from traxis.gpu_sparse_pzt_core import SparsePZTCore,prepare
    from examples.component_gpu_operators import benchmark
    from examples.advanced_wave_gpu_check import regional
    from traxis.gpu_extruded_pzt import warp_mass_view
    root=Path(__file__).resolve().parents[1];material=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    cases=[]
    for rings in (6,8):
        d=component(DiskGeometry((.012,.012),.005,.0005,'top',1),material,rings=rings,sectors=64,layers=1)
        assembly=prepare(d.tensor);rows=[]
        for batches in (1,3):
            reference=DeviceTensor(d.tensor);ref=reference if batches==1 else GroupTensor(reference,batches)
            tick=time.perf_counter();new=SparsePZTCore(d.tensor,batches,assembly=assembly);setup=time.perf_counter()-tick
            y=cp.empty(3*d.n*batches);q=cp.empty(d.n*batches);yn=cp.empty_like(y);qn=cp.empty_like(q)
            for mode in (0,1,2,3):
                x=cp.asarray(np.random.default_rng(1563+mode).normal(size=(3 if mode==0 else 1)*d.n*batches))
                ref.apply(x,y,q,mode);new.apply(x,yn,qn,mode);cp.cuda.get_current_stream().synchronize()
                errors=[float(cp.linalg.norm(a-b).get()/max(float(cp.linalg.norm(b).get()),1e-300)) for a,b in [(yn,y),(qn,q)]]
                if max(errors)>2e-12:raise ArithmeticError((rings,batches,mode,errors))
                old=benchmark(cp,lambda:ref.apply(x,y,q,mode));fresh=benchmark(cp,lambda:new.apply(x,yn,qn,mode))
                rows.append(dict(batches=batches,mode=mode,maximum_relative_error=max(errors),reference=old,optimized=fresh,
                    speedup=old['median_ms']/fresh['median_ms'],device_core_bytes=new.bytes(),constructor_seconds=setup))
            del reference,ref,new,x,y,q,yn,qn;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        cases.append(dict(rings=rings,assembly_seconds=assembly.sparse_core_setup_seconds,rows=rows,
            qualification='FP64 sparse Ke/B/Bt/D/M actions, original quadrature, no dense electrical Schur or inverse'))
        (out/'gpu-sparse.json').write_text(json.dumps(dict(cases=cases,full_plate_simulations=0),indent=2))
        print('sparse',rings,[(r['batches'],r['mode'],round(r['speedup'],2)) for r in rows],flush=True)
        del assembly,d;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    regional(root,out,cp,material,benchmark,warp_mass_view)


if __name__=='__main__':main()
