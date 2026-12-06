"""Throughput baseline vs resident electrical cache on independent fine contact.

Actual finalized 12439-node PZT, full 3-D elastic/electric reference, 512
random-IC steps. Not a full/shortened production plate or 350-us fine proof.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time,gc
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import save,relative
from examples.defect_accelerated_transient_check import trajectory

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from traxis.defect_throughput_environment import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    if psutil.virtual_memory().available<3.5*2**30:raise MemoryError('Actual full-physics independent fine-contact headroom insufficient')
    from traxis.pzt_contact_coupon_research import base_patches
    from traxis.defect_atlas_extrusion import extrude_atlas
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.config import Material
    from traxis.defect_complete_layout import CompleteDefectivePlate
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_launch_stability import bound
    from traxis.defect_throughput_gpu import ThroughputScientificExecution as ReferenceExecution
    from traxis.defect_vram_gpu import ResidentScientificExecution as StructuredScientificExecution
    from examples.defect_targeted_controlled_check import timed
    from examples.defect_complete_study import verify_device
    cfg=json.loads(Path('configs/research/defect-h100-regional-two-mesh.json').read_bytes());resolution=cfg['meshes'][1];cfg['meshes']=[resolution];cfg['geometry'].update(dimensions_m=[.035,.035],defect_center_xy_m=[.0175,.0175],defect_depth_m=0.);cfg['ports']=[dict(id='open',surface='top',center_xy_m=[.0175,.0175],driven=False)];cfg['recording'].update(roi_grid=5,line_nodes=9,roi_halfwidth_m=.017,buffer_steps=256);pm=PiezoMaterial.from_profile(read_profile(Path(cfg['material_profile'])));scale=.0035/.0008;patches,count,_=base_patches(pm,.0175/scale);patches*=scale;h=extrude_atlas(patches,6,resolution['host_z_m'],budget_bytes=3_000_000_000);b=extrude_atlas(patches[:count],6,resolution['pzt_z_m'],budget_bytes=3_000_000_000);h.points_m[:,:2]+=.0175
    p=CompleteDefectivePlate(h,b,Material(**cfg['host_material']),pm,cfg['ports'],host_budget_bytes=3_000_000_000)
    if p.n>100000 or np.ptp(h.points_m[:,:2],axis=0).max()>.03500001:raise ValueError('Independent fine component guard')
    s=CompleteDefectSolver.from_plate(p);part=s.spatial_partition(fine=np.ones(p.n,bool));cert=bound(p,a.output/'stability-cache');H=350e-6/58800;N=512;source=np.zeros(N+1);amp=np.zeros(1);u=np.random.default_rng(85).normal(size=(p.n,1))*1e-11;rows=[];reference=None
    def energy(x,old):
        v=(x-old)/H;ax=p.action(x);return float((.5*v.T@(p.m@v)+.5*old.T@(p.m@(ax-H*H/12*p.action(ax))))[0,0])
    for name in ('reference','structured'):
        p.reflection_factor_factory=None;p.throughput_options=dict(layout=True,projection=True,force_layout=True,sparse_lift=True,sparse_min_dofs=25000)
        kw=dict(ratio=1,recording=cfg,record_directory=a.output/name/'science',temporal_receipt=dict(qualified=True,method='fourth',H_s=H));tick=time.perf_counter()
        if name=='structured':engine=StructuredScientificExecution(p,part,H,source,amp,cert,configuration=cfg,resolution=resolution,cache=a.output/'local-cache',**kw)
        else:engine=ReferenceExecution(p,part,H,source,amp,cert,configuration=cfg,resolution=resolution,cache=a.output/'baseline-cache',**kw)
        init=time.perf_counter()-tick
        with engine.stream:static=verify_device(p,part,engine.operator,1e-10)
        engine.stream.synchronize();x,old,v,probe,elapsed=trajectory(engine,u,u.copy(),N);drift=abs(energy(x,old)/energy(u,u)-1)
        if reference is None:reference=(x.copy(),v.copy(),probe.copy())
        errors=dict(state=relative(x,reference[0]),voltage=relative(v,reference[1]),probes=relative(probe,reference[2]))
        if max(errors.values())>1e-7 or drift>1e-8:raise ArithmeticError(('Fine-contact integration failed',errors,drift))
        cp_x=cp.asarray(u,order='F');out=cp.empty_like(cp_x);stage={key:timed(cp,engine.stream,call,batch=4,repeats=5,launches=4) for key,call in [('mass',lambda:engine.operator.owner.mass.apply(cp_x,out)),('mechanical',lambda:engine.operator.owner.mechanical.apply(cp_x,out)),('electrical',lambda:(out.fill(0.),engine.operator.owner.electrical.add(cp_x,out))),('complete',lambda:engine.operator.owner.apply(cp_x,out))]}
        rows.append(dict(name=name,n=p.n,pzt_nodes=len(b.points_m),H_s=H,steps=N,initialization_s=init,propagation_s=elapsed,errors=errors,reference_modified_energy_drift=drift,static=static,stages=stage,backend=engine.operator.owner.report,host_rss_bytes=psutil.Process().memory_info().rss,device_live_bytes=cp.get_default_memory_pool().used_bytes()));save(a.output/'qualification.json',dict(rows=rows,scope='35-mm one-open-PZT independent 512-step random-IC test; not fine-layout driven-charge/full-duration qualification',full_plate_steps=0,runpod_operations=0));print('FINE CONTACT',name,elapsed,'s',errors,'energy',drift,flush=True);engine.close();del engine,cp_x,out;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    p.close();s.close()

if __name__=='__main__':main()
