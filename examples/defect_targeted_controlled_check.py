"""Bounded independent component profiling; zero production-plate steps.

Multiple sizes, wall/device timing and captured batches separate CPU launch
overhead. Static complete action and mass compare to the original exact CPU
factor solve. Optional reflected component has independently checked M/K.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save

def timed(cp,stream,fn,batch=8,repeats=5,launches=8):
    with stream:
        fn();stream.synchronize();stream.begin_capture()
        for _ in range(batch):fn()
        graph=stream.end_capture();samples=[];walls=[]
        for _ in range(repeats):
            start=cp.cuda.Event();end=cp.cuda.Event();tick=time.perf_counter();start.record(stream)
            for _ in range(launches):graph.launch(stream=stream)
            end.record(stream);end.synchronize();walls.append((time.perf_counter()-tick)/(batch*launches));samples.append(cp.cuda.get_elapsed_time(start,end)/1000/(batch*launches))
    return dict(seconds=float(np.median(samples)),wall_s=float(np.median(walls)),samples=samples,captured_batch=batch,operations=batch*repeats*launches)

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--sizes',type=int,nargs='+',default=[1,2,4]);ap.add_argument('--half',action='store_true');ap.add_argument('--fused',action='store_true');ap.add_argument('--cache',type=Path);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_targeted_gpu import TargetedPlate
    from traxis.defect_accelerated_gpu import AcceleratedPlate
    from traxis.defect_symmetric_component import symmetric_plate
    from traxis.config import Material
    from traxis.piezoelectric import PiezoMaterial,read_profile
    root=Path(__file__).resolve().parents[1];rows=[]
    for size in a.sizes:
        if psutil.virtual_memory().available<3*2**30:raise MemoryError('Insufficient actual local host headroom')
        full,cfg,assembly=component(size);p=full;R=None
        if a.half:
            p,R=symmetric_plate(full.host_mesh,full.body_mesh,Material(**cfg['host_material']),PiezoMaterial.from_profile(read_profile(root/cfg['material_profile'])),cfg['ports'],plane=.025)
            full.close();del full;gc.collect()
        rng=np.random.default_rng(1234);u=rng.normal(size=(p.n,1));f=rng.normal(size=(p.n,1));exact=p.action(u);mf=p.grouped_mass.solve(f);stream=cp.cuda.Stream(non_blocking=True);x=cp.asarray(u,order='F');b=cp.asarray(f,order='F');out=cp.empty_like(x)
        row=dict(size=size,n=p.n,half=a.half,assembly_s=assembly,variants=[])
        for tolerance in (1e-14,1e-12,1e-10,1e-8):
            tick=time.perf_counter();op=TargetedPlate(p,tolerance=tolerance,cache=a.cache or a.output/'mass-cache',fused=a.fused);op.bind_stream(stream);init=time.perf_counter()-tick
            with stream:op.apply(x,out)
            stream.synchronize();error=relative(cp.asnumpy(out),exact)
            with stream:op.mass.apply(b,out)
            stream.synchronize();mass_error=relative(cp.asnumpy(out),mf)
            if max(error,mass_error)>max(5e-12,tolerance*10):raise ArithmeticError(('Unacceptable component error',error,mass_error,tolerance))
            r=dict(tolerance=tolerance,complete=timed(cp,stream,lambda:op.apply(x,out)),mass=timed(cp,stream,lambda:op.mass.apply(b,out)),mechanical=timed(cp,stream,lambda:op.mechanical.apply(x,out)),electrical=timed(cp,stream,lambda:(out.fill(0.),op.electrical.add(x,out))),action_relative_error=error,mass_relative_error=mass_error,initialization_s=init,report=op.report,device_live_bytes=cp.get_default_memory_pool().used_bytes(),host_rss_bytes=psutil.Process().memory_info().rss)
            row['variants'].append(r);print('CONTROLLED',size,'half',a.half,'tolerance',tolerance,'action ms',r['complete']['seconds']*1e3,'error',error,flush=True)
            save(a.output/f'size-{size}.json',row);op.close();del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        rows.append(row);save(a.output/'qualification.json',dict(rows=rows,full_plate_steps=0,runpod_operations=0,hardware=cp.cuda.runtime.getDeviceProperties(0)['name'].decode()))
        p.close();del p,R,x,b,out;gc.collect();cp.get_default_memory_pool().free_all_blocks()

if __name__=='__main__':main()
