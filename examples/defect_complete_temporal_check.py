"""Analytic all-mode component temporal accuracy; NO time marching."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
from pathlib import Path
import argparse,time
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from types import SimpleNamespace
from traxis.defect_mass_orthogonal_lts import MassOrthogonalPartition,element_stability
from traxis.defect_complete_layout import CompleteDefectivePlate
from traxis.defect_layout_mesh import tiled_layout
from traxis.defect_modal_validation import hann_coefficients
from traxis.stable_modal_norm_research import stable_compare
from traxis.config import Material
from examples.defect_complete_integration_check import material,component
from examples.defect_optimization_check import save


def discrete_coefficients(B,mass,load,observation,H,f,*,ratio=2,APload=None):
    # All eigenmodes retained. This is a closed-form solution of the SAME
    # source-symmetric discrete recurrence, evaluated as a time interpolation.
    values,U=eigh((mass@B+(mass@B).T)/2,mass)
    if values[0]<=0 or values[-1]>=4:raise ArithmeticError('Clamped component discrete spectrum outside (0,4)')
    theta=2*np.arcsin(np.sqrt(values)/2);omega=theta/H
    nu=2*np.pi*f*np.array([1.,1.2,.8]);amp=np.array([.5,-.25,-.25]);L=U.T@(mass@load)
    if ratio==2:
        rhs=H*H*((.5+.5*np.cos(nu*H/2))[None,:]*L[:,None]-H*H/16*(U.T@(mass@APload))[:,None])*amp
        first=H*H/4*L*float(amp@np.sin(nu*H/2))
    else:rhs=H*H*L[:,None]*amp;first=np.zeros_like(L)
    den=values[:,None]-4*np.sin(nu[None,:]*H/2)**2
    if np.min(abs(den)/np.maximum(values[:,None],1e-300))<1e-9:raise ArithmeticError('Exact near-resonance needs resonant formula')
    forced=rhs/den;natural=(first-forced@np.sin(nu*H))/np.sin(theta);obs=U.T@observation
    natural=natural*obs;carrier=(obs[:,None]*forced).sum(axis=0)
    return SimpleNamespace(omega=np.r_[omega,nu],sine=np.r_[natural,carrier],cosine=np.zeros(len(natural)+3),
        natural_omega=omega,natural_sine=natural,duration_s=5/f)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--levels',nargs='+',type=int,default=[0,1]);p.add_argument('--ratio',type=int,choices=[1,2],default=2);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    if not out.is_relative_to(root/'outputs'):raise ValueError('Project outputs')
    pm=material();h,b,c=tiled_layout(pm,tiles=(1,1),zknots=(0.,.003175))
    nh=len(h.points_m);fixed=np.concatenate([np.flatnonzero(abs(h.points_m[:,0])<1e-13)+axis*nh for axis in range(3)])
    plate=CompleteDefectivePlate(h,b,Material(),pm,[dict(center_xy_m=c[0].tolist(),surface='top',driven=True),
        dict(center_xy_m=c[0].tolist(),surface='bottom',driven=False)],fixed=fixed)
    if plate.n>1800:raise MemoryError('Analytic small-model bound')
    partition=MassOrthogonalPartition(plate,plate.fine_columns());force=plate.drive_force(np.array([1.,0.]));load,_=partition.check_force(force)
    m=plate.m.toarray();A=plate.action(np.eye(plate.n));k=plate.stiffness(np.eye(plate.n));vals,U=eigh((k+k.T)/2,m)
    observation=plate.g.toarray()[:,1]/plate.cap[1];obs=U.T@observation;forcing=U.T@force
    bound=element_stability(plate);base=100e-6/(60*np.ceil(100e-6/(60*.9*bound['safe_lts2_coarse_cutoff_s'])))
    rows=[];tick=time.perf_counter()
    for level in a.levels:
        if not 0<=level<=5:raise ValueError('Bounded analytical levels 0..5')
        H=base/2**level;B=H*H*A-(H**4/16*A@partition.project(A) if a.ratio==2 else 0.)
        for f in range(50000,300001,50000):
            exact=hann_coefficients(np.sqrt(vals),obs,forcing,np.zeros_like(forcing),0.,f)
            discrete=discrete_coefficients(B,m,load,observation,H,f,ratio=a.ratio,APload=A@partition.project(load))
            metric=stable_compare(exact,discrete,target=1e-5)
            row=dict(level=level,ratio=a.ratio,H_s=float(H),frequency_hz=f,receiver_voltage_error_percent=metric['relative_l2_percent'],metric=metric)
            rows.append(row);save(out/'checkpoint.json',dict(rows=rows));print('analytic temporal',level,f,row['receiver_voltage_error_percent'],'%',flush=True)
    save(out/'summary.json',dict(rows=rows,dofs=plate.n,bound=bound,total_s=time.perf_counter()-tick,
        all_modes=True,recording_s=350e-6,spatial_discretization_identical=True,time_marching_steps=0,
        interpretation='Interpolated exact discrete recurrence versus continuous exact small-system ODE; production temporal convergence remains required'))


if __name__=='__main__':main()
