"""Analytic Fourier tail and small local dynamic-stiffness/port screens."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from scipy.special import jv
from examples.defect_coupled_cms_study import coupon,OPTIONS
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,timing,error
from traxis.config import Material
from traxis.defect_accuracy import research_lamb_profile
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_coupled_cms_research import CoupledCMS


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True);fourier=[]
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            k=research_lamb_profile(f,.003175,mode,Material()).wavenumber_rad_m;ka=k*.0008
            tails={str(m):float(100*np.sqrt(2*np.sum(jv(np.arange(m+1,81),ka)**2))) for m in range(9)}
            fourier.append(dict(frequency_hz=f,mode=mode,wavenumber_rad_m=k,ka=ka,
                scalar_incident_phase_angular_l2_tail_percent=tails,
                minimum_order_for_0p1percent=next(m for m in range(9) if tails[str(m)]<.1)))
    h,b,pm=coupon();model=StructuredDefectComponent(h,b,Material(),pm);cms=CoupledCMS(model,**OPTIONS['response-closed']);c=cms.component
    ids,j=c.boundary,c.interior;K=c.k+np.outer(c.g,c.g)/c.cap;M=c.m
    def dynamic(f):
        a=K-(2*np.pi*f)**2*M
        response=-np.linalg.solve(a[np.ix_(j,j)],a[np.ix_(j,ids)])
        z=a[np.ix_(ids,ids)]+a[np.ix_(ids,j)]@response
        voltage=(c.g[ids]+c.g[j]@response)/c.cap
        return a,response,z,voltage
    operators={};construction=[]
    for f in [*FREQUENCIES,75000,125000,175000,225000,275000,325000]:
        tick=time.perf_counter();a,r,z,v=dynamic(f);elapsed=time.perf_counter()-tick
        ub=np.random.default_rng(85).normal(size=len(ids))*1e-9;u=np.zeros(len(M));u[ids]=ub;u[j]=r@ub
        force_error=error(z@ub,(a@u)[ids]);voltage_error=abs(v@ub-c.g@u/c.cap)/max(abs(c.g@u/c.cap),1e-30)
        construction.append(dict(frequency_hz=f,setup_s=elapsed,physical_reaction_error=force_error,voltage_error=voltage_error,
            impedance_reciprocity_relative=error(z,z.T)))
        operators[f]=(z,v)
    # Operator-based shared port space; normalization ONLY defines the SVD
    # ranking objective. Physical Z, volts and tests remain unscaled.
    stack=np.vstack([term for f in FREQUENCIES for term in (operators[f][0]/np.linalg.norm(operators[f][0]),operators[f][1][None]/np.linalg.norm(operators[f][1]))])
    tick=time.perf_counter();_,singular,vh=np.linalg.svd(stack,full_matrices=False);svd_setup=time.perf_counter()-tick
    ports=[]
    for rank in (4,8,16,24,32,len(ids)):
        q=vh[:rank].T;projector=q@q.T
        for f,(z,v) in operators.items():
            ports.append(dict(rank=rank,full_port_dofs=len(ids),frequency_hz=f,held_out=f not in FREQUENCIES,
                force_operator_frobenius_error_percent=100*error(projector@z@projector,z),
                voltage_functional_error_percent=100*error(v@projector,v)))
    save(out/'screens.json',dict(fourier=fourier,dynamic_stiffness=construction,port=ports,svd_setup_s=svd_setup,
        port_singular_values=singular.tolist(),randomized_port_reduction_selected=False,
        reason='Small direct contact map is inexpensive to analyze exactly; no oversampling transfer/error estimator implemented',
        warning='Incident angular truncation is not a bound on scattered fields or receiver voltage; port restriction changes admissible host traces',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    print('Small analytical and port screens complete',flush=True)


if __name__=='__main__':main()
