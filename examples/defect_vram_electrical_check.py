"""Bounded actual-PZT electrical blocks only; no plate propagation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np


def body_electrical(resolution):
    from traxis.pzt_contact_coupon_research import base_patches
    from traxis.defect_atlas_extrusion import extrude_atlas
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.defect_scalable_assembly import ScalableExtrudedOperators
    from traxis.defect_extruded_optimization import SeparatedDielectric
    cfg=json.loads(Path('configs/research/defect-h100-regional-two-mesh.json').read_bytes())
    pm=PiezoMaterial.from_profile(read_profile(Path(cfg['material_profile'])))
    scale=.0035/.0008; patches,count,_=base_patches(pm,.0175/scale);patches*=scale
    b=extrude_atlas(patches[:count],resolution['subdivisions'],resolution['pzt_z_m'],budget_bytes=1_000_000_000)
    tensor=ScalableExtrudedOperators(b,quadrature=6,host_budget_bytes=1_000_000_000)
    return SeparatedDielectric(tensor,pm.stress_charge[2]),len(b.points_m)


def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.gpu_defect_complete import BudgetedSeparatedDielectric
    from traxis.gpu_resident_dielectric import ResidentSeparatedDielectric
    from examples.defect_targeted_controlled_check import timed
    from examples.defect_acceleration_check import relative,save
    if psutil.virtual_memory().available<2.5*2**30 or cp.cuda.runtime.memGetInfo()[0]<2*2**30:raise MemoryError('Bounded electrical component headroom')
    cfg=json.loads(Path('configs/research/defect-h100-regional-two-mesh.json').read_bytes());rows=[]
    for resolution in cfg['meshes']:
        tick=time.perf_counter();ref,nodes=body_electrical(resolution);cpu_setup=time.perf_counter()-tick
        for count in (1,2,8):
            stream=cp.cuda.Stream(non_blocking=True);rhs=np.random.default_rng(30).normal(size=(len(ref.inside),count));wanted=ref.solve(rhs);x=cp.asarray(rhs,order='F');y=cp.empty_like(x)
            names=['native-sparse','resident-planes','resident-batched','resident-columns']+(['resident-gpu-setup'] if count==2 else [])
            for name in names:
                tick=time.perf_counter();op=BudgetedSeparatedDielectric(ref,count) if name=='native-sparse' else ResidentSeparatedDielectric(ref,count,batched=name.endswith('batched'),split_rhs=name.endswith(('columns','setup')),inverse_backend='gpu' if name.endswith('setup') else 'cpu');op.bind_stream(stream);setup=time.perf_counter()-tick
                with stream:op.apply(x,y)
                stream.synchronize();err=relative(cp.asnumpy(y),wanted)
                if err>2e-11:raise ArithmeticError((name,err))
                perf=timed(cp,stream,lambda:op.apply(x,y),batch=4,repeats=5,launches=8)
                row=dict(mesh=resolution['name'] if 'name' in resolution else resolution.get('id'),body_nodes=nodes,lookup=list(ref.lookup.shape),count=count,method=name,error=err,setup_s=setup,cpu_electrical_setup_s=cpu_setup,performance=perf,report=op.report,device_live_bytes=cp.get_default_memory_pool().used_bytes());rows.append(row)
                save(a.output/'qualification.json',dict(rows=rows,scope='Actual 7mm x 0.2mm PZT dielectric only; all modes, no plate time steps',full_plate_steps=0,RunPod_operations=0))
                print(row['mesh'],ref.lookup.shape,count,name,perf['seconds']*1e3,'ms',err,flush=True);op.close();del op;gc.collect();cp.get_default_memory_pool().free_all_blocks()
            del x,y;gc.collect();cp.get_default_memory_pool().free_all_blocks()
        del ref;gc.collect()

if __name__=='__main__':main()
