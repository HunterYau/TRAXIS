"""Original frozen fine COMPONENT assembly equivalence. No time integration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,gc,time
from pathlib import Path
import numpy as np
import psutil
from examples.defect_fine_reduction_audit import fixture
from examples.defect_optimization_check import save,error
from traxis.defect_complete_layout import CompleteDefectivePlate
from traxis.defect_complete_solver import CompleteDefectSolver


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output.resolve()
    if not out.is_relative_to(root/'outputs'):raise ValueError('Project outputs only')
    if psutil.virtual_memory().available<4.3*2**30:raise MemoryError('Fine assembly equivalence requires 4.3 GiB free')
    rows=[]
    for geom in ('intact','recessed'):
        tick=time.perf_counter();reference=fixture(geom);fixed=reference.boundary_indices()[-1]
        fresh=CompleteDefectivePlate(reference.host,reference.body,reference.host_material,reference.pzt_material,
            [dict(center_xy_m=[0.,0.],surface='top')],fixed=fixed)
        keep=fresh.free;rng=np.random.default_rng(91);x=rng.normal(size=(fresh.n,2));m=reference.m[keep][:,keep]
        from scipy.sparse.linalg import splu
        di=splu(reference.di);physical=np.zeros((reference.nd,2));physical[keep]=x
        expected=reference.k@physical+reference.bi@di.solve(reference.bi.T@physical)+reference.g[:,None]*(reference.g@physical)[None,:]/reference.cap
        row=dict(geometry=geom,mechanical_dofs=fresh.n,stiffness_relative_error=error(fresh.stiffness(x),expected[keep]),
            mass_relative_error=error(fresh.m@x,m@x),voltage_relative_error=error(fresh.voltage(x.T[0]),np.array([reference.g[keep]@x[:,0]/reference.cap])),
            capacitance_relative_error=abs(fresh.cap[0]-reference.cap)/reference.cap,
            complete_shared_faces_verified=all(v['parametric_face_orientation_verified'] for v in fresh.report['contact_checks']),
            assembly_s=time.perf_counter()-tick,peak_process_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None))
        if max(row[k] for k in ('stiffness_relative_error','mass_relative_error','voltage_relative_error','capacitance_relative_error'))>2e-10:raise ArithmeticError(row)
        rows.append(row);save(out/'checkpoint.json',dict(rows=rows));print(row,flush=True)
        fresh.close();del reference,fresh,m,x,physical,expected,di;gc.collect()
    save(out/'summary.json',dict(rows=rows,frozen_configuration_changed=False,time_steps=0,full_plate_transients=0))


if __name__=='__main__':main()
