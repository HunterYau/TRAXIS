"""Physical component source-lift residuals and setup costs, no time march."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import splu
from examples.defect_unified_gpu_audit import refined_small
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save
from traxis.fine_pzt_reduction_research import ProjectedExactComponent
from traxis.defect_workload_research import prescribed_profile
from traxis.defect_extruded_optimization import solve_real_factor
from traxis.defect_boundary_source_qualification import lift_boundary_source


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    rows=[];shared=[]
    for geometry in ('intact','recessed'):
        model=refined_small(geometry);op=ProjectedExactComponent(model);tick=time.perf_counter()
        mass=(op.r.T@model.m@op.r).tocsc();mf=splu(mass);di=splu(model.di)
        observation=np.asarray(op.r.T@model.g)/model.cap
        shared.append(dict(geometry=geometry,qualification_mass_and_dielectric_factors_s=time.perf_counter()-tick,
            note='Independent reference factors for this check; existing structured inverses remain the runtime path'))
        def action(x):return op.action(x.real)+1j*op.action(x.imag)
        for f in FREQUENCIES:
            for mode in ('S0','A0'):
                tick=time.perf_counter();lift=prescribed_profile(model,f,mode)
                kl=model.k@lift+model.bi@solve_real_factor(di,model.bi.T@lift)+model.g*(model.g@lift)/model.cap
                a0=solve_real_factor(mf,np.asarray(-op.r.T@kl))
                a2=solve_real_factor(mf,np.asarray(-op.r.T@(model.m@lift)))
                original_prep=time.perf_counter()-tick
                values=[lift_boundary_source(action,a0,a2,observation,model.g@lift/model.cap) for _ in range(3)]
                port=values[-1];w=np.random.default_rng(75).normal(size=op.n)*1e-11;s=.3;s2=-2.1
                q=w+a2*s;qdd=-action(w)+port.acceleration*s+a2*s2
                residual=np.linalg.norm(qdd+action(q)-a0*s-a2*s2)/max(np.linalg.norm(a0*s+a2*s2),1e-300)
                voltage=observation@q+(model.g@lift/model.cap)*s
                other=observation@w+port.direct_observation*s
                voltage_error=abs(voltage-other)/max(abs(voltage),1e-300)
                if residual>2e-9 or voltage_error>2e-9:raise ArithmeticError('Boundary lift physical equations/voltage failed')
                rows.append(dict(geometry=geometry,frequency_hz=f,mode=mode,
                    original_source_setup_s=original_prep,additional_lift_setup_median_s=float(np.median([r.preprocessing_s for r in values])),
                    additional_persistent_bytes=port.acceleration.nbytes+port.displacement_lift.nbytes,
                    equation_relative_error=float(residual),voltage_relative_error=float(voltage_error)))
    save(out/'boundary-lift-physical.json',dict(rows=rows,shared=shared,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    print('Physical source lift:',max(r['equation_relative_error'] for r in rows),'equation residual;',
          max(r['voltage_relative_error'] for r in rows),'voltage residual; setup',
          [min(r['additional_lift_setup_median_s'] for r in rows),max(r['additional_lift_setup_median_s'] for r in rows)],'s',flush=True)


if __name__=='__main__':main()
