"""Revisit existing exact planar mass sectors on the actual fine contact."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,time
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import save,relative
from examples.defect_targeted_controlled_check import timed

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--multi',action='store_true');ap.add_argument('--blocked',action='store_true');a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    if psutil.virtual_memory().available<3*2**30:raise MemoryError('Fine independent contact requires actual host headroom')
    from traxis.defect_mass_only_component import fine_contact,component
    from traxis.defect_capacitance_mass import from_plate
    from traxis.gpu_defect_capacitance_mass import CapacitanceMassGPU
    p,cfg,assembly=component(6) if a.multi else fine_contact();tick=time.perf_counter();ref=from_plate(p,cfg,cfg['meshes'][0]);cpu=time.perf_counter()-tick;b=np.random.default_rng(28).normal(size=(ref.n,3));want=ref.solve(b);stream=cp.cuda.Stream(non_blocking=True);x=cp.asarray(b,order='F');out=cp.empty_like(x);rows=[]
    nd=p.n;body_nodes=len(p.body_mesh.points_m);p=None;gc.collect()  # reference already owns every required physical patch factor
    for variant in (('regional-hybrid','regional-reflection') if a.multi else ('regional-hybrid','regional','regional-reflection')):
        tick=time.perf_counter();op=CapacitanceMassGPU(ref,3,local_backend=variant,split=True,split_local=False,cache=a.output/'local-cache')
        if a.blocked and variant=='regional-reflection':
            from traxis.gpu_blocked_tensor_mass import BlockedTensorMassGPU
            op.tensor=BlockedTensorMassGPU(ref.background,3);op.report.update(tensor=op.tensor.report,shared_memory_PCR=True)
        op.bind_stream(stream);init=time.perf_counter()-tick
        with stream:op.apply(x,out)
        stream.synchronize();error=relative(cp.asnumpy(out),want)
        if error>2e-10:raise ArithmeticError((variant,error))
        row=dict(variant=variant,blocked=bool(a.blocked and variant=='regional-reflection'),n=nd,pzt_nodes=body_nodes,error=error,initialization_s=init,CPU_reference_setup_s=cpu,performance=timed(cp,stream,lambda:op.apply(x,out),batch=4,repeats=7,launches=4),background_inverse=timed(cp,stream,lambda:op.tensor.apply(op.padded,op.first),batch=4,repeats=7,launches=4),local_inverse=timed(cp,stream,op.parts[0]['factor'].solve,batch=4,repeats=7,launches=4),backend=op.report,device_bytes=op.bytes(),host_RSS_bytes=psutil.Process().memory_info().rss);rows.append(row);save(a.output/'qualification.json',dict(rows=rows,scope='Independent 150x50-mm two-PZT/recess mass component' if a.multi else '35-mm independent fine contact; scalar full consistent mass, no time integration',full_plate_steps=0,component_steps=0,RunPod_operations=0));print('FINE LOCAL SECTORS',variant,row['performance']['seconds']*1000,'ms',error,flush=True);op.close();del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()

if __name__=='__main__':main()
