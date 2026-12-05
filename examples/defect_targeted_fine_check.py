"""Finalized fine PZT/contact component, not a full/shortened plate."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,gc,time
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import relative,save
from examples.defect_accelerated_transient_check import trajectory

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.pzt_contact_coupon_research import base_patches
    from traxis.defect_atlas_extrusion import extrude_atlas
    from traxis.piezoelectric import PiezoMaterial,read_profile
    from traxis.defect_complete_layout import CompleteDefectivePlate
    from traxis.config import Material
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_launch_stability import bound
    from traxis.defect_accelerated_time import PolynomialScientificExecution
    from traxis.defect_targeted_gpu import TargetedScientificExecution
    cfg=json.loads(Path('configs/research/defect-h100-optimized-two-mesh.json').read_bytes());pm=PiezoMaterial.from_profile(read_profile(Path(cfg['material_profile'])));scale=.0035/.0008;patches,count,_=base_patches(pm,.0175/scale);patches*=scale
    h=extrude_atlas(patches,6,[0.,.00075,.0015,.003175],budget_bytes=3_000_000_000);b=extrude_atlas(patches[:count],6,[0.,.0002/3,.0004/3,.0002],budget_bytes=3_000_000_000)
    if (len(h.points_m)+len(b.points_m))*60000>.6*psutil.virtual_memory().available:raise MemoryError('Actual local fine-contact assembly headroom')
    cfg['ports']=[dict(id='open',surface='top',center_xy_m=[0.,0.],driven=False)];cfg['geometry']['defect_center_xy_m']=[0.,0.];cfg['recording'].update(roi_grid=5,line_nodes=9,roi_halfwidth_m=.017,buffer_steps=256)
    p=CompleteDefectivePlate(h,b,Material(**cfg['host_material']),pm,cfg['ports'],host_budget_bytes=3_000_000_000)
    if p.n>100000 or np.ptp(h.points_m[:,:2],axis=0).max()>.03500001:raise MemoryError('Independent 35-mm component guard')
    solver=CompleteDefectSolver.from_plate(p);part=solver.spatial_partition(fine=np.ones(p.n,bool));cert=bound(p,a.output/'stability-cache');H=350e-6/58800;N=512;source=np.zeros(N+1);amp=np.zeros(1);rng=np.random.default_rng(63);u=rng.normal(size=(p.n,1))*1e-11;rows=[];ref=None
    def energy(x,old):
        v=(x-old)/H;ax=p.action(x);effective=p.m@(ax-H*H/12*p.action(ax));return float((.5*v.T@(p.m@v)+.5*old.T@effective)[0,0])
    for tolerance in (None,1e-10,1e-8):
        folder=a.output/('reference' if tolerance is None else str(tolerance));kwargs=dict(ratio=1,recording=cfg,record_directory=folder/'science',temporal_receipt=dict(qualified=True,method='fourth',H_s=H));tick=time.perf_counter()
        if tolerance is None:engine=PolynomialScientificExecution(p,part,H,source,amp,cert,features=dict(compact=True,tensor=False,mass_backend='local_inverse',mass_halo=4,mass_target=16,mass_cache=str(a.output/'mass-cache')),**kwargs)
        else:engine=TargetedScientificExecution(p,part,H,source,amp,cert,tolerance=tolerance,cache=a.output/'mass-cache',**kwargs)
        init=time.perf_counter()-tick;dx=cp.asarray(u);out=cp.empty_like(dx)
        with engine.stream:engine.operator.owner.apply(dx,out)
        engine.stream.synchronize();static=relative(cp.asnumpy(out),p.action(u));x,old,v,probe,elapsed=trajectory(engine,u,u.copy(),N);drift=abs(energy(x,old)/energy(u,u)-1)
        if ref is None:ref=(x.copy(),old.copy(),v.copy())
        errors=dict(state=relative(x,ref[0]),previous_state=relative(old,ref[1]),receiver_voltage=relative(v,ref[2]))
        if max(errors.values())>1e-5 or static>1e-8 or drift>1e-6:raise ArithmeticError(('Fine contact qualification failed',errors,static,drift))
        rows.append(dict(tolerance=tolerance,n=p.n,pzt_nodes=len(b.points_m),steps=N,H_s=H,propagation_s=elapsed,initialization_s=init,static_error=static,errors=errors,modified_reference_energy_drift=drift,backend=engine.operator.owner.report,gpu_live_bytes=cp.get_default_memory_pool().used_bytes(),host_rss_bytes=psutil.Process().memory_info().rss));save(a.output/'qualification.json',dict(rows=rows,scope='35-mm single open fine PZT contact, zero-source random IC, 512 steps; no recess or full-layout driven qualification',full_plate_simulations=0,runpod_operations=0));print('FINE CONTACT',tolerance,'s',elapsed,'errors',errors,'energy',drift,flush=True);engine.close();del engine,dx,out;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    solver.close();p.close()

if __name__=='__main__':main()
