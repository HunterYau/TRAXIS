"""Static auxiliary tensor inverse at actual layout sizes, NO wave updates.

This is an algebraic workload/roofline benchmark, not a plate simulation.
No physical source, stiffness, coupling or integration is instantiated.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import relative,save

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_capacitance_mass import background_axes,TensorReference
    from traxis.gpu_defect_capacitance_mass import TensorMassGPU
    from examples.defect_targeted_controlled_check import timed
    cfg=json.loads(Path('configs/research/defect-h100-targeted-two-mesh.json').read_bytes());rows=[]
    for resolution in cfg['meshes']:
        axes,centers=background_axes(cfg,resolution);n=int(np.prod([len(x) for x in axes]));forecast=n*3*8*14
        if forecast>min(.45*psutil.virtual_memory().available,.5*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Actual headroom insufficient for static auxiliary algebra')
        tick=time.perf_counter();ref=TensorReference(axes,cfg['host_material']['density_kg_m3']);op=TensorMassGPU(ref,3);x=cp.asarray(np.random.default_rng(76).normal(size=(n,3)),order='F');y=cp.empty_like(x);stream=cp.cuda.Stream(non_blocking=True);init=time.perf_counter()-tick
        with stream:op.apply(x,y)
        stream.synchronize();wanted=ref.solve(cp.asnumpy(x));error=relative(cp.asnumpy(y),wanted)
        if error>2e-11:raise ArithmeticError('Full-size auxiliary tensor inverse mismatch')
        timing=timed(cp,stream,lambda:op.apply(x,y),batch=4,repeats=5,launches=4);rows.append(dict(mesh=resolution['id'],background_scalar_dofs=n,shape=ref.shape,seconds_per_inverse=timing['seconds'],timing=timing,relative_error=error,initialization_s=init,operator_device_bytes=op.bytes(),host_rss_bytes=psutil.Process().memory_info().rss,report=op.report));save(a.output/'qualification.json',dict(rows=rows,scope='Static auxiliary mass algebra, actual background dimensions; no plate stiffness or physical excitation or time integration',wave_steps=0,full_plate_simulations=0,runpod_operations=0));print('ACTUAL-SIZE AUXILIARY ALGEBRA',resolution['id'],n,timing['seconds']*1000,'ms',flush=True);del ref,op,x,y,wanted;gc.collect();cp.get_default_memory_pool().free_all_blocks()

if __name__=='__main__':main()
