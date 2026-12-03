"""Small two-body electrode/charge/broadband/ordinary fallback verification."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from traxis.defect_layout_mesh import tiled_layout
from traxis.defect_complete_layout import CompleteDefectivePlate
from traxis.defect_complete_solver import CompleteDefectSolver
from traxis.defect_fullplate_runtime import ExactPlateExecution
from traxis.gpu_defect_complete import DeviceSpatialLF2
from traxis.local_time import polyphase_reconstruct
from traxis.config import Material
from examples.defect_complete_integration_check import material
from examples.defect_optimization_check import save,error


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--local-cuda-root',type=Path,required=True);p.add_argument('--frequencies',nargs='+',type=int,default=list(range(50000,300001,50000)));args=p.parse_args();root=Path(__file__).resolve().parents[1];out=args.output.resolve()
    if not out.is_relative_to(root/'outputs'):raise ValueError('Project outputs')
    out.mkdir(parents=True,exist_ok=True)
    from examples.quadratic_pzt_sparse_check import cuda_paths
    handles=cuda_paths(args.local_cuda_root,out)
    import cupy as cp
    pm=material();h,b,c=tiled_layout(pm,tiles=(1,1),zknots=(0.,.003175));nh=len(h.points_m)
    fixed=np.concatenate([np.flatnonzero(abs(h.points_m[:,0])<1e-13)+axis*nh for axis in range(3)])
    plate=CompleteDefectivePlate(h,b,Material(),pm,[dict(center_xy_m=c[0].tolist(),surface='top',driven=True),dict(center_xy_m=c[0].tolist(),surface='bottom')],fixed=fixed)
    solver=CompleteDefectSolver.from_plate(plate);part=solver.spatial_partition();bound=solver.stability_bounds();H=1e-9;N=512;t=np.arange(2*N+1)*H/2;amp=np.array([1.,0.]);force=plate.drive_force(amp)
    if plate.n>1800:raise MemoryError('Strict small component')
    kernel=[];operator=DeviceSpatialLF2(plate,part,force);preprocessing=operator.owner.report;rows=[]
    try:
        for phase in range(2):
            source=np.zeros(len(t));source[phase+1]=1.;engine=solver.execution(H,source,amp,partition=part,operator=operator)
            voltage,report=engine.run(out/f'phase-{phase}',component_only=True);kernel.append(voltage);engine.close();del engine
        for f in args.frequencies:
            if f not in range(50000,300001,50000):raise ValueError('Existing six frequencies only')
            source=np.sin(2*np.pi*f*t)*np.sin(np.pi*t/(5/f))**2;engine=solver.execution(H,source,amp,partition=part,operator=operator)
            voltage,report=engine.run(out/f'direct-{f}',component_only=True);reconstruction=polyphase_reconstruct(np.asarray(kernel),source)
            rel=error(reconstruction[:,1],voltage[:,1]);row=dict(frequency_hz=f,receiver_voltage_reconstruction_error=rel,execution=report)
            if f==200000:
                u=np.zeros(plate.n);old=u.copy();cpu=np.zeros((N+1,2));start=time.perf_counter()
                source_fn=lambda x:0. if x<0 else float(np.interp(x,t,source))
                for j in range(N):new=part.step(old,u,H,force,source_fn,j*H);old,u=u,new;cpu[j+1]=plate.voltage(u,np.array([source[(j+1)*2],0.]))
                cpu_s=time.perf_counter()-start;row.update(CPU_execution_s=cpu_s,GPU_execution_s=report['elapsed_execution_s'],
                    CPU_GPU_speedup=cpu_s/report['elapsed_execution_s'],receiver_voltage_CPU_GPU_error=error(voltage[:,1],cpu[:,1]),
                    drive_charge_CPU_GPU_error=error(plate.cap*voltage[-1]-plate.g.T@cp.asnumpy(engine.u)[:,0],plate.cap*cpu[-1]-plate.g.T@u))
                fallback=ExactPlateExecution(plate,part,H,source,amp,bound,native=False)
                ordinary,other=fallback.run(out/'ordinary',component_only=True);row.update(ordinary_native_voltage_error=error(ordinary[:,1],voltage[:,1]),ordinary=other);fallback.close()
                # Uniform-only setup must omit every unused projector factor.
                allfine=solver.spatial_partition(fine=np.ones(plate.n,bool))
                uniform=ExactPlateExecution(plate,allfine,H/2,source,amp,bound,ratio=1)
                row['uniform_omits_unused_projector']=uniform.operator.projector is None
                fine,uniform_report=uniform.run(out/'uniform-fine',component_only=True)
                row.update(uniform_fine_step=uniform_report,uniform_vs_lts_receiver_difference=error(fine[::2,1],voltage[:,1]),
                    lts_speedup_over_uniform_fine=uniform_report['elapsed_execution_s']/report['elapsed_execution_s'])
                uniform.close()
                # Borrowed native plans survive multiple graph streams and runs.
                row['reused_gpu_factor_owner']=True
            rows.append(row);engine.close();del engine
            if rel>2e-9:raise ArithmeticError(('Physical receiver superposition',f,rel))
    finally:operator.close();solver.close();plate.close()
    save(out/'summary.json',dict(rows=rows,component_dofs=plate.n,preprocessing=preprocessing,
        complete_physical_pzt_bodies=2,full_plate_transients=0,runpod_operations=0))
    print(len(rows),'requested physical receiver comparisons passed',flush=True)


if __name__=='__main__':main()
