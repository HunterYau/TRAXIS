"""Only bounded component diagnostics / analytical temporal qualification."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import sys,json,time,argparse,copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.linalg import eigh
from traxis.config import Material
from traxis.defect_complete_layout import CompleteDefectivePlate
from traxis.defect_layout_mesh import tiled_layout
from traxis.defect_mass_orthogonal_lts import MassOrthogonalPartition,element_stability
from examples.defect_complete_integration_check import material
from examples.defect_complete_temporal_check import discrete_coefficients
from traxis.defect_modal_validation import hann_coefficients
from traxis.stable_modal_norm_research import stable_compare
from examples.defect_h100_study import save,grid
ROOT=Path(__file__).resolve().parents[1]


def component():
    pm=material();h,b,c=tiled_layout(pm,tiles=(1,1),zknots=(0.,.003175));nh=len(h.points_m)
    fixed=np.concatenate([np.flatnonzero(abs(h.points_m[:,0])<1e-13)+a*nh for a in range(3)])
    return CompleteDefectivePlate(h,b,Material(),pm,[dict(id='actuator',center_xy_m=c[0].tolist(),surface='top',driven=True),dict(id='receiver',center_xy_m=c[0].tolist(),surface='bottom',driven=False)],fixed=fixed)


def temporal(out):
    cfg=json.loads((ROOT/'configs/research/defect-h100-two-mesh.json').read_bytes());plate=component();n=plate.n
    if n>1800 or np.ptp(plate.host_mesh.points_m[:,:2],axis=0).max()>.0060000001:raise MemoryError('Small component only')
    mass=plate.m.toarray();K=plate.stiffness(np.eye(n));values,U=eigh((K+K.T)/2,mass)
    obs=plate.g.toarray()[:,1]/plate.cap[1];load=plate.grouped_mass.solve(plate.drive_force(np.array([1.,0.])));A=plate.action(np.eye(n))
    rows=[];start=time.perf_counter()
    for requested in (1e-9,2e-9,3e-9):
        settings=dict(cfg,requested_dt_s=requested);N,H=grid(settings)
        for f in cfg['frequencies_hz']:
            continuous=hann_coefficients(np.sqrt(values),U.T@obs,U.T@plate.drive_force(np.array([1.,0.])),np.zeros(n),0.,f)
            discrete=discrete_coefficients(H*H*A,mass,load,obs,H,f,ratio=1)
            metric=stable_compare(continuous,discrete,target=2e-6,cache=out/'temporal-norm-cache')
            rows.append(dict(H_s=H,requested_H_s=requested,frequency_hz=f,metric=metric,upper_percent=metric['upper_percent']))
            print('All-mode COMPONENT temporal',requested,f,metric['relative_l2_percent'],'upper',metric['upper_percent'],flush=True)
        save(out/'temporal-checkpoint.json',dict(rows=rows,component_dofs=n,propagation_steps=0))
    current=[r for r in rows if r['requested_H_s']==cfg['requested_dt_s']];H=current[0]['H_s']
    receipt=dict(qualified=all(r['upper_percent']<.1 for r in current),H_s=H,worst_upper_percent=max(r['upper_percent'] for r in current),
        rows=rows,recording_s=350e-6,component_dofs=n,all_modes=True,analytical_discrete_vs_continuous=True,
        full_layout_temporal_qualified=False,propagation_steps=0,full_plate_simulations=0,runpod_operations=0,elapsed_s=time.perf_counter()-start,
        scope='Physical two-body 6-mm component driven by electrode voltage; not a whole-plate temporal convergence certificate')
    save(out/'component-temporal.json',receipt)


def gpu(out,cuda_root):
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(cuda_root,out)
    import cupy as cp
    from traxis.defect_scientific_recording import ScientificExecution
    from traxis.defect_fullplate_runtime import ExactPlateExecution
    from traxis.defect_complete_solver import CompleteDefectSolver
    plate=component();solver=CompleteDefectSolver.from_plate(plate);part=solver.spatial_partition(fine=np.ones(plate.n,bool));bound=solver.stability_bounds()
    H=1e-9;N=512;source=np.zeros(N+1);source[1]=1.;amp=np.array([1.,0.])
    cfg=json.loads((ROOT/'configs/research/defect-h100-two-mesh.json').read_bytes());cfg=copy.deepcopy(cfg)
    cfg['ports']=plate.ports;cfg['geometry']['defect_center_xy_m']=[.003,.003]
    cfg['recording'].update(buffer_steps=64,roi_halfwidth_m=.002,roi_grid=5,line_nodes=5,full_state_interval_s=64*H,field_interval_s=H,animations=False)
    base=ExactPlateExecution(plate,part,H,source,amp,bound,ratio=1);a,cost=base.run(out/'gpu-reference',component_only=True);x=cp.asnumpy(base.u);base.close()
    native=ScientificExecution(plate,part,H,source,amp,bound,ratio=1,recording=cfg,record_directory=out/'gpu-recorded'/'science')
    b,other=native.run(out/'gpu-recorded',component_only=True);y=cp.asnumpy(native.u);native.close()
    # Genuine interruption/resume, including truncation of any trailing HDF5
    # data and restoration of the same raw recorder/state fingerprint.
    partial=ScientificExecution(plate,part,H,source,amp,bound,ratio=1,recording=cfg,record_directory=out/'gpu-resumed'/'science')
    partial.run(out/'gpu-resumed',component_only=True,max_chunks=3);partial.close()
    resumed=ScientificExecution(plate,part,H,source,amp,bound,ratio=1,recording=cfg,record_directory=out/'gpu-resumed'/'science')
    c,resume_cost=resumed.run(out/'gpu-resumed',component_only=True);z=cp.asnumpy(resumed.u);resumed.close()
    import h5py
    with h5py.File(out/'gpu-recorded'/'science'/'linear-kernels.h5','r') as h:probes=h['linear_kernels'][:]
    with h5py.File(out/'gpu-resumed'/'science'/'linear-kernels.h5','r') as h:restored=h['linear_kernels'][:]
    def relative(v,w):return float(np.linalg.norm(v-w)/max(np.linalg.norm(w),1e-300))
    errors=dict(recorded_voltage=relative(b,a),recorded_state=relative(y,x),resumed_voltage=relative(c,a),resumed_state=relative(z,x),resumed_recording=relative(restored,probes),
        recorded_electrical_coupling=relative(probes[1:,-1]/plate.cap[1],a[1:,1]))
    crash=ScientificExecution(plate,part,H,source,amp,bound,ratio=1,recording=cfg,record_directory=out/'gpu-submission-interrupted'/'science')
    with crash.stream:
        crash.stream.begin_capture()
        for _ in range(16):crash._one()
        actual_graph=crash.stream.end_capture()
    def interrupted_launch(stream):
        actual_graph.launch(stream=stream)
        raise KeyboardInterrupt('Injected AFTER GPU submission, BEFORE CPU completed-counter update')
    crash.graphs[16]=SimpleNamespace(launch=interrupted_launch)
    try:crash.run(out/'gpu-submission-interrupted',component_only=True)
    except KeyboardInterrupt:pass
    else:raise ArithmeticError('Injected interruption did not occur')
    with np.load(out/'gpu-submission-interrupted'/'checkpoint.npz') as checkpoint:
        if int(checkpoint['completed'])!=16:raise ArithmeticError('Checkpoint did not use actual device-completed step count')
    crash.close()
    recovery=ScientificExecution(plate,part,H,source,amp,bound,ratio=1,recording=cfg,record_directory=out/'gpu-submission-interrupted'/'science')
    recovered,recovery_cost=recovery.run(out/'gpu-submission-interrupted',component_only=True)
    errors['post_submission_interruption_voltage']=relative(recovered,a);errors['post_submission_interruption_state']=relative(cp.asnumpy(recovery.u),x);recovery.close()
    if max(errors.values())>2e-10:raise ArithmeticError(errors)
    save(out/'gpu-recording-check.json',dict(errors=errors,reference=cost,recorded=other,resumed=resume_cost,
        hardware=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),scope='512-step 6-mm component only; output/checkpoint intervals deliberately frequent',
        full_plate_simulations=0,runpod_operations=0))
    print('GPU recorder/checkpoint errors',errors,flush=True)
    solver.close()


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',action='store_true');p.add_argument('--local-cuda-root',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    if a.gpu:gpu(a.output,a.local_cuda_root)
    else:temporal(a.output)
if __name__=='__main__':main()
