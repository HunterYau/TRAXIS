"""Independent bounded aluminum stiffness actions; no time propagation."""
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
    from traxis.config import Plate,Material
    from traxis.gpu_tensor import make_layout,build_gpu_tensor,streamed_action
    from traxis.gpu_structured_elastic import NodeElasticity
    from traxis.gpu_aligned_elastic import AlignedTensor
    from traxis.gpu_jump_elastic import JumpElasticity
    from examples.component_gpu_operators import benchmark
    records=[]
    for cells,order in [((8,4,1),5),((16,8,1),5),((4,3,2),3),((4,3,2),2)]:
        layout=make_layout(Plate(.004*cells[0],.004*cells[1],.001),(cells),order,max_dofs=100000,max_device_mib=512)
        system=build_gpu_tensor(layout,Material());base=system.stiffness.storage
        tick=time.perf_counter();node=NodeElasticity(layout,Material());setup=time.perf_counter()-tick
        n=layout.screen['vector_dofs'];x=cp.asarray(np.random.default_rng(111).normal(size=n));a=cp.empty_like(x);b=cp.empty_like(x)
        original=lambda:base._launch(x,a,1.,0.);new=lambda:node.apply(x,b)
        original();new();cp.cuda.get_current_stream().synchronize()
        error=float(cp.linalg.norm(a-b).get()/cp.linalg.norm(a).get())
        if error>1e-11:raise ArithmeticError(('structured GPU parity',cells,order,error))
        ref=benchmark(cp,original);candidate=benchmark(cp,new)
        aligned=AlignedTensor(base);align_action=lambda:aligned.apply(x,b)
        align_action();cp.cuda.get_current_stream().synchronize();ae=float(cp.linalg.norm(a-b).get()/cp.linalg.norm(a).get())
        if ae>1e-11:raise ArithmeticError(('aligned GPU parity',cells,order,ae))
        at=benchmark(cp,align_action)
        jump=JumpElasticity(layout,Material());jump_action=lambda:jump.apply(x,b)
        jump_action();cp.cuda.get_current_stream().synchronize();je=float(cp.linalg.norm(a-b).get()/cp.linalg.norm(a).get())
        if je>1e-11:raise ArithmeticError(('jump GPU parity',cells,order,je))
        jt=benchmark(cp,jump_action)
        from examples.structured_gpu_timing import paired_actions
        paired=paired_actions(cp,dict(original=original,node=new,aligned=align_action,jump=jump_action))
        rec=dict(cells=cells,order=order,vector_dofs=n,relative_action_error=error,original=ref,node=candidate,
            aligned=at,aligned_relative_error=ae,aligned_speedup=ref['median_ms']/at['median_ms'],
            jump=jt,jump_relative_error=je,jump_speedup=ref['median_ms']/jt['median_ms'],
            paired=paired,
            speedup=ref['median_ms']/candidate['median_ms'],setup_seconds_excluding_compilation=setup,report=node.report,
            scope='Independent random bounded component actions, no simulation')
        records.append(rec);(out/'aluminum-gpu.json').write_text(json.dumps(dict(cases=records,full_plate_simulations=0),indent=2))
        print(cells,order,'node',rec['speedup'],'aligned',rec['aligned_speedup'],'jump',rec['jump_speedup'],'error',max(error,ae,je),flush=True)
        if hasattr(system,'close'):system.close()
        del system,node,aligned,jump,base,x,a,b;gc.collect();cp.get_default_memory_pool().free_all_blocks()


if __name__=='__main__':main()
