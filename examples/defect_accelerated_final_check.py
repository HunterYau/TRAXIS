"""Released-adapter integration/energy checks on independent local components."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,time,gc,json
from pathlib import Path
import numpy as np
from examples.defect_acceleration_check import component,relative,save
from examples.defect_accelerated_transient_check import trajectory

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--cuda-root',type=Path,required=True);ap.add_argument('--fine-contact',action='store_true');a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(a.cuda_root,a.output)
    import cupy as cp,psutil
    from traxis.defect_complete_solver import CompleteDefectSolver
    from traxis.defect_launch_stability import bound
    from traxis.defect_accelerated_time import PolynomialScientificExecution,coefficients
    from traxis.defect_accelerated_recording import AcceleratedScientificExecution
    from examples.defect_complete_study import verify_device
    if a.fine_contact:
        from traxis.pzt_contact_coupon_research import base_patches
        from traxis.defect_atlas_extrusion import extrude_atlas
        from traxis.piezoelectric import PiezoMaterial,read_profile
        from traxis.defect_complete_layout import CompleteDefectivePlate
        from traxis.config import Material
        cfg=json.loads(Path('configs/research/defect-h100-optimized-two-mesh.json').read_bytes());pm=PiezoMaterial.from_profile(read_profile(Path(cfg['material_profile'])));scale=.0035/.0008;patches,count,_=base_patches(pm,.0175/scale);patches*=scale
        h=extrude_atlas(patches,6,[0.,.00075,.0015,.003175],budget_bytes=3_000_000_000);b=extrude_atlas(patches[:count],6,[0.,.0002/3,.0004/3,.0002],budget_bytes=3_000_000_000);forecast=(len(h.points_m)+len(b.points_m))*60000
        if forecast>.6*psutil.virtual_memory().available:raise MemoryError('Fine contact construction exceeds actual local headroom')
        cfg['ports']=[dict(id='open',surface='top',center_xy_m=[0.,0.],driven=False)];cfg['geometry']['defect_center_xy_m']=[0.,0.];cfg['recording'].update(roi_grid=5,line_nodes=9,roi_halfwidth_m=.017,buffer_steps=256)
        p=CompleteDefectivePlate(h,b,Material(**cfg['host_material']),pm,cfg['ports'],host_budget_bytes=3_000_000_000)
    else:p,cfg,_=component(4)
    s=CompleteDefectSolver.from_plate(p);part=s.spatial_partition(fine=np.ones(p.n,bool));cert=bound(p,a.output/'stability-cache');N=512;source=np.zeros(N+1);amp=np.zeros(len(p.maps));amp[list(p.driven)]=1.;rng=np.random.default_rng(77);u=rng.normal(size=(p.n,1))*1e-11;rows=[]
    if p.n>150000 or np.ptp(p.host_mesh.points_m[:,:2],axis=0).max()>.15000001:raise MemoryError('Independent component guard')
    for method,stages,H in [('lf2',2,350e-6/175560),('fourth',2,350e-6/58800),('cheb4',3,350e-6/44520)]:
        kw=dict(ratio=1,recording=cfg,record_directory=a.output/method/'science',features=dict(compact=True,tensor=False,mass_backend='local_inverse',mass_halo=4,mass_target=16,mass_cache=str(a.output/'mass-cache')))
        tick=time.perf_counter();engine=AcceleratedScientificExecution(p,part,H,source,amp,cert,**kw) if method=='lf2' else PolynomialScientificExecution(p,part,H,source,amp,cert,method=method,stages=stages,temporal_receipt=dict(qualified=True,H_s=H,method=method,stages=stages),**kw);setup=time.perf_counter()-tick
        def effective(x):
            ax=p.action(x)
            if method=='lf2':return p.m@ax
            c=coefficients(method,stages);second=p.action(ax);v=c[-1]*second
            for coefficient in c[-2::-1]:v=H*H*p.action(v)+coefficient*second
            return p.m@(ax-H*H*v)
        def energy(x,old):
            v=(x-old)/H;return float((.5*v.T@(p.m@v)+.5*old.T@effective(x))[0,0])
        with engine.stream:static=verify_device(p,part,engine.operator,1e-10);engine.stream.synchronize()
        x,old,v,probe,elapsed=trajectory(engine,u,u.copy(),N);drift=abs(energy(x,old)/energy(u,u)-1)
        if drift>1e-9:raise ArithmeticError(('Modified discrete energy drift',method,drift))
        rows.append(dict(method=method,stages=stages,H_s=H,n=p.n,pzt_nodes=len(p.body_mesh.points_m),steps=N,propagation_s=elapsed,seconds_per_simulated_us=elapsed/(N*H*1e6),initialization_s=setup,modified_energy_relative_drift=drift,static=static,device_pool_bytes=cp.get_default_memory_pool().used_bytes(),host_rss_bytes=psutil.Process().memory_info().rss,actual_backend=engine.operator.owner.report));save(a.output/'final-integration.json',dict(rows=rows,full_plate_simulations=0,runpod_operations=0,scope='35x35-mm single-contact component with current fine PZT/host layers; no recess; zero-source random IC' if a.fine_contact else '143937-DOF 150x50-mm component; current coarse PZT discretization; zero-source random IC, no plate'))
        print(method,elapsed,'energy',drift,flush=True);engine.close();del engine;gc.collect();cp.get_default_memory_pool().free_all_blocks()
    s.close();p.close()

if __name__=='__main__':main()
