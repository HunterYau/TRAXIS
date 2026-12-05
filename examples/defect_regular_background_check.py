"""Static auxiliary rectangular elasticity algebra only; no plate/transient."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,gc,time
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import save,relative
from examples.defect_targeted_controlled_check import timed

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_regular_stencil import RectangularElastic,ExteriorStencilGPU
    from traxis.defect_capacitance_mass import background_axes
    from traxis.config import Material
    cfg=json.loads(Path('configs/research/defect-h100-structured-two-mesh.json').read_bytes());stream=cp.cuda.Stream(non_blocking=True);rows=[]
    for mesh in cfg['meshes']:
        axes,_=background_axes(cfg,mesh);rect=RectangularElastic(axes,Material(**cfg['host_material']));forecast=rect.n*8*3*9
        if forecast>min(.45*psutil.virtual_memory().available,.45*cp.cuda.runtime.memGetInfo()[0]):raise MemoryError('Static auxiliary scratch exceeds actual memory')
        x=np.random.default_rng(202).normal(size=(rect.n,3));tick=time.perf_counter();expected=rect.action(x);cpu=time.perf_counter()-tick;physical=np.arange(rect.n*3).reshape(3,rect.n);dev=cp.asarray(x,order='F');out=cp.empty_like(dev)
        for variant in ('sumfactor','sumfactor32'):
            op=ExteriorStencilGPU(rect,np.arange(rect.n),physical,variant=variant)
            with stream:op.apply(dev,out)
            stream.synchronize();err=relative(cp.asnumpy(out),expected)
            if err>(2e-6 if variant.endswith('32') else 2e-12):raise ArithmeticError((variant,err))
            row=dict(mesh=mesh['id'],shape=rect.shape,scalar_nodes=rect.n,variant=variant,error=err,timing=timed(cp,stream,lambda:op.apply(dev,out),batch=4,repeats=7,launches=4),device_operator_bytes=op.bytes(),CPU_reference_s=cpu);rows.append(row);save(a.output/'qualification.json',dict(rows=rows,scope='Static auxiliary rectangular elasticity only: no physical plate, PZT, excitation, wave propagation or time integration',full_plate_steps=0,component_steps=0,RunPod_operations=0));print('STATIC BACKGROUND',row['mesh'],variant,row['timing']['seconds']*1000,'ms',err,flush=True);del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        del dev,out,x,expected,rect;gc.collect();cp.get_default_memory_pool().free_all_blocks()

if __name__=='__main__':main()
