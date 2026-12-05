"""Independent exact consistent-mass embedding checks; no propagation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--size',type=int,default=1);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--mass-only',action='store_true');ap.add_argument('--fine-contact',action='store_true');ap.add_argument('--gpu',action='store_true');ap.add_argument('--regional',action='store_true');ap.add_argument('--hybrid',action='store_true');ap.add_argument('--reflection',action='store_true');ap.add_argument('--split',action='store_true');ap.add_argument('--split-local',action='store_true');ap.add_argument('--cuda-root',type=Path);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    import psutil
    minimum=(3. if a.fine_contact else ({1:1.,2:1.5,4:2.,6:3.} if a.mass_only else {1:1.5,2:2.5,4:4.})[a.size])*2**30
    if psutil.virtual_memory().available<minimum:raise MemoryError('Insufficient actual local headroom for component assembly')
    from traxis.defect_capacitance_mass import from_plate
    if a.fine_contact:
        from traxis.defect_mass_only_component import fine_contact
        p,cfg,assembly=fine_contact()
    elif a.mass_only:
        from traxis.defect_mass_only_component import component as mass_component
        p,cfg,assembly=mass_component(a.size)
    else:p,cfg,assembly=component(a.size)
    tick=time.perf_counter();op=from_plate(p,cfg,cfg['meshes'][0]);init=time.perf_counter()-tick;nr=3;rng=np.random.default_rng(132);b=rng.normal(size=(op.n,nr));want=p.mass[0].solve(b);tick=time.perf_counter();got=op.solve(b);elapsed=time.perf_counter()-tick;err=relative(got,want);res=relative(op.A@got,b);c=rng.normal(size=(op.n,nr));second=op.solve(c);sym=abs(float(np.sum(c*got)-np.sum(b*second)))/max(np.linalg.norm(c)*np.linalg.norm(got),1e-300)
    if max(err,res,sym)>2e-10:raise ArithmeticError(('Exact capacitance mass reference mismatch',err,res,sym))
    save(a.output/'qualification.json',dict(n=p.n,scalar_n=op.n,size=a.size,assembly_s=assembly,initialization_s=init,CPU_apply_s=elapsed,relative_mass_solve_error=err,relative_residual=res,reciprocity_error=sym,report=op.report,host_rss_bytes=psutil.Process().memory_info().rss,scope='Independent 150x50-mm coupled scalar mass, actual current recess/PZTs; no plate or component time steps',full_plate_steps=0,runpod_operations=0));print('EXACT CAPACITANCE',a.size,op.report,'error',err,'residual',res,flush=True);p.close()
    if a.gpu:
        from examples.quadratic_pzt_sparse_check import cuda_paths
        handles=cuda_paths(a.cuda_root,a.output)
        import cupy as cp
        from traxis.gpu_defect_capacitance_mass import CapacitanceMassGPU,TensorMassGPU
        from traxis.defect_controlled_mass import ControlledLeaf
        from traxis.defect_substructured_mass import scalar_coordinates
        from examples.defect_targeted_controlled_check import timed
        backend='regional-hybrid' if a.hybrid else 'regional-reflection' if a.reflection else 'regional' if a.regional else 'sparse3d';stream=cp.cuda.Stream(non_blocking=True);gpu=CapacitanceMassGPU(op,nr,local_backend=backend,split=a.split,split_local=a.split_local,cache=a.output/'local-cache');gpu.bind_stream(stream);x=cp.asarray(b,order='F');y=cp.empty_like(x)
        with stream:gpu.apply(x,y)
        stream.synchronize();gpu_error=relative(cp.asnumpy(y),want)
        if gpu_error>2e-10:raise ArithmeticError(('GPU exact embedding mismatch',gpu_error))
        timing=timed(cp,stream,lambda:gpu.apply(x,y),batch=8,repeats=5,launches=4);coords=scalar_coordinates(p);base=None;baseline=None;baseline_failure=None
        stage=dict(background_inverse=timed(cp,stream,lambda:gpu.tensor.apply(gpu.padded,gpu.first),batch=8,repeats=5,launches=4),port_dense=timed(cp,stream,gpu.port_plan.solve,batch=8,repeats=5,launches=4),local=[])
        for part in gpu.parts:
            stage['local'].append(dict(forward=timed(cp,stream,part['forward'].solve,batch=8,repeats=5,launches=4),backward=timed(cp,stream,part['backward'].solve,batch=8,repeats=5,launches=4),mass_inverse=timed(cp,stream,part['factor'].solve,batch=8,repeats=5,launches=4),configuration=part['factor'].report if hasattr(part['factor'],'report') else {}))
        try:
            base=ControlledLeaf(p.mass[0],nr,coords,tolerance=1e-10,cache=a.output/'baseline-cache');base.bind_stream(stream);baseline=timed(cp,stream,lambda:base.apply(x,y),batch=8,repeats=5,launches=4)
        except MemoryError as e:baseline_failure=str(e)
        with stream:
            altered=cp.array(x*.73,order='F');gpu.apply(altered,y)
        stream.synchronize();changed=relative(cp.asnumpy(y),.73*want)
        tensor=TensorMassGPU(op.background,nr);tx=cp.asarray(np.random.default_rng(31).normal(size=(op.background.n,nr)),order='F');ty=cp.empty_like(tx)
        with stream:tensor.apply(tx,ty)
        stream.synchronize();tensor_error=relative(cp.asnumpy(ty),op.background.solve(cp.asnumpy(tx)))
        if max(changed,tensor_error)>2e-10:raise ArithmeticError(('Changed-input/tensor inverse mismatch',changed,tensor_error))
        save(a.output/'gpu.json',dict(whole_mass=timing,stages=stage,baseline_mass=baseline,baseline_failure=baseline_failure,speedup=baseline['seconds']/timing['seconds'] if baseline else None,gpu_error=gpu_error,changed_input_error=changed,tensor_error=tensor_error,report=gpu.report,gpu_bytes=gpu.bytes(),host_rss_bytes=psutil.Process().memory_info().rss,full_plate_steps=0,runpod_operations=0));print('GPU EXACT MASS',a.size,timing['seconds']*1e3,'ms baseline',baseline['seconds']*1e3 if baseline else baseline_failure,'error',gpu_error,flush=True);gpu.close()
        if base is not None:base.close()

if __name__=='__main__':main()
