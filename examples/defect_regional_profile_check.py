"""Static coupled-operator scaling on bounded independent components only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save
from examples.defect_targeted_controlled_check import timed

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_targeted_gpu import TargetedPlate
    from traxis.defect_structured_mass_gpu import StructuredPlate
    from traxis.defect_regional_gpu import RegionalPlate
    rows=[]
    for size in (2,4):
        if psutil.virtual_memory().available<(2.5 if size==2 else 3.5)*2**30:raise MemoryError('Actual coupled-component host headroom insufficient; completed results preserved')
        p,cfg,assembly=component(size);u=np.random.default_rng(62).normal(size=(p.n,1));exact=p.action(u);stream=cp.cuda.Stream(non_blocking=True);x=cp.asarray(u,order='F');out=cp.empty_like(x);row=dict(size=size,n=p.n,assembly_s=assembly,mechanical_nnz=p.k.nnz,variants=[])
        for name in ('f000aa4-reference','stiffness-only','blocked-mass-only','combined'):
            tick=time.perf_counter()
            if name=='f000aa4-reference':op=StructuredPlate(p,cfg,cfg['meshes'][0],cache=a.output/'local-cache')
            else:op=RegionalPlate(p,cfg,cfg['meshes'][0],cache=a.output/'local-cache',local_backend='regional-hybrid',variant='csr' if name=='blocked-mass-only' else 'sumfactor',blocked_tensor=name!='stiffness-only')
            op.bind_stream(stream);init=time.perf_counter()-tick
            with stream:op.apply(x,out)
            stream.synchronize();error=relative(cp.asnumpy(out),exact)
            if error>2e-10:raise ArithmeticError(('Coupled static equivalence',error))
            stage={key:timed(cp,stream,call,batch=4,repeats=5,launches=4) for key,call in [('mass',lambda:op.mass.apply(x,out)),('mechanical',lambda:op.mechanical.apply(x,out)),('electrical',lambda:(out.fill(0.),op.electrical.add(x,out))),('complete',lambda:op.apply(x,out))]}
            row['variants'].append(dict(name=name,initialization_s=init,error=error,stages=stage,backend=op.report,host_rss_bytes=psutil.Process().memory_info().rss,device_live_bytes=cp.get_default_memory_pool().used_bytes()));save(a.output/f'size-{size}.json',row);print('COUPLED STATIC',size,name,'whole ms',stage['complete']['seconds']*1000,'error',error,flush=True);op.close();del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        rows.append(row);save(a.output/'qualification.json',dict(rows=rows,full_plate_steps=0,component_steps=0,runpod_operations=0));p.close();del p,x,out;gc.collect();cp.get_default_memory_pool().free_all_blocks()

if __name__=='__main__':main()
