"""Tiny curved PZT CMS probe using retained published-framework implementation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh,cho_factor,cho_solve
from traxis.pzt_component_research import CraigBampton
from traxis.pzt_contact_coupon_research import base_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.defect_accuracy import research_lamb_profile
from traxis.config import Material
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,timing


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project component output required')
    out.mkdir(parents=True,exist_ok=True)
    material=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));_,_,c=base_patches(material)
    n=len(c.mesh.points_m);M=sparse.block_diag([c.scalar_mass]*3).toarray();K=c.stiffness;g=c.g;C=c.capacitance_f
    lower=c.lower;boundary=np.concatenate([lower+i*n for i in range(3)]);inside=np.setdiff1d(np.arange(3*n),boundary)
    component=SimpleNamespace(mesh=c.mesh,n=n,M=M,Kshort=K,Kopen=K+np.outer(g,g)/C,g=g,C=C,boundary=boundary,interior=inside,lower=lower)
    refs={}
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            profile=research_lamb_profile(f,.003175,mode,Material());field=profile.fields(np.full(len(lower),.003175/2))[0]
            ub=(field*np.exp(1j*profile.wavenumber_rad_m*c.mesh.points_m[lower,0])[None]*1e-9).ravel()
            A=component.Kopen-(2*np.pi*f)**2*M;tick=time.perf_counter();u=np.empty(3*n,complex);u[boundary]=ub
            u[inside]=np.linalg.solve(A[np.ix_(inside,inside)],-A[np.ix_(inside,boundary)]@ub)
            refs[f,mode]=(ub,g@u/C,(A@u)[boundary],time.perf_counter()-tick)
    ref_max=float(eigh(component.Kopen,M,eigvals_only=True)[-1]);tick=time.perf_counter()
    ref_action=cho_solve(cho_factor(M),component.Kopen);reference_action_setup=time.perf_counter()-tick
    full_timing=timing(lambda:ref_action@np.ones(3*n),repeats=60);results=[]
    for modes in (0,8,24,64):
        cb=CraigBampton(component,modes,electrical_attachment=True,inertia_degree=4,mass_attachment=True);rows=[]
        for f in FREQUENCIES:
            for mode in ('S0','A0'):
                ub,vref,force_ref,tref=refs[f,mode];tick=time.perf_counter();q,v,fgeneral=cb.harmonic(f,ub)
                u=cb.T@q;A=component.Kopen-(2*np.pi*f)**2*M;physical=(A@u)[boundary];elapsed=time.perf_counter()-tick
                rows.append(dict(frequency_hz=f,mode=mode,voltage_relative_error_percent=float(100*abs(v-vref)/abs(vref)),
                    physical_contact_force_error_percent=float(100*np.linalg.norm(physical-force_ref)/np.linalg.norm(force_ref)),
                    generalized_contact_force_error_percent=float(100*np.linalg.norm(fgeneral-force_ref)/np.linalg.norm(force_ref)),
                    reference_s=tref,reduced_with_reconstruction_s=elapsed))
        b=cb.nb;cross=cb.M[:b,b:];low=eigh(cb.Kopen[b:,b:],cb.M[b:,b:],eigvals_only=True) if cb.nr else np.array([])
        tick=time.perf_counter();reduced_action=cho_solve(cho_factor(cb.M),cb.Kopen);action_setup=time.perf_counter()-tick
        reduced_timing=timing(lambda:reduced_action@np.ones(len(cb.M)),repeats=60)
        reduced_max=float(eigh(cb.Kopen,cb.M,eigvals_only=True)[-1])
        moment=float(g@cho_solve(cho_factor(M),g));reduced_moment=float(cb.g@cho_solve(cho_factor(cb.M),cb.g))
        results.append(dict(report=cb.report,rows=rows,boundary_interior_mass_coupling_relative=float(np.linalg.norm(cross)/np.linalg.norm(cb.M)),
            isolated_dense_action_setup_s=action_setup,isolated_dense_action=reduced_timing,
            isolated_dense_action_speedup=full_timing['median_s']/reduced_timing['median_s'],
            ordinary_cfl_gain=float(np.sqrt(ref_max/reduced_max)),initial_port_acceleration_moment_relative_error=abs(moment-reduced_moment)/abs(moment),
            fixed_interface_lowest_hz=float(np.sqrt(low[0])/(2*np.pi)) if len(low) else None))
    save(out/'cms.json',dict(original_mechanical_dofs=3*n,physical_interface_dofs=len(boundary),results=results,
        governing_component='same 0.8-mm-radius curved Q2 PZT, coarser component mesh; prescribed analytical contact motion',
        scalar_extruded_mass_adapter_compatible=False,reason='Modal basis mixes Cartesian components and makes reduced interface mass dense; requires separately verified new coupled mass handling',
        reference_isolated_dense_action=full_timing,reference_isolated_dense_action_setup_s=reference_action_setup,
        timing_scope='Additional isolated dense-action timings exclude interface reconstruction; harmonic record timings include validation work and are not a controlled speed comparison',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    print('CMS small probe complete',[(r['report']['reduced_dofs'],max(x['voltage_relative_error_percent'] for x in r['rows']),max(x['physical_contact_force_error_percent'] for x in r['rows'])) for r in results],flush=True)


if __name__=='__main__':main()
