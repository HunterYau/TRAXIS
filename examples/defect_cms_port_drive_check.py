"""Small prescribed-voltage port verification, with exact electric loading.

The retained port convention is Ksc u + g V = F, Q = g^T u - C V.
Testing both mechanical charge and full electrode charge prevents the direct
capacitance from hiding a mechanical response error. No time integrator runs.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from examples.defect_coupled_cms_study import coupon,OPTIONS,difference
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save
from traxis.config import Material
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_coupled_cms_research import CoupledCMS
from traxis.defect_workload_research import ThicknessSubspace
from traxis.defect_modal_validation import hann_coefficients,compare_voltage


def eigensystem(model,p):
    if p.shape[1]>1600:raise MemoryError('Bounded port verification only')
    b=(p.T@model.bi).toarray();g=np.asarray(p.T@model.g)
    k=(p.T@model.k@p).toarray()+b@splu(model.di).solve(b.T)
    mass=(p.T@model.m@p).toarray();lam,modes=eigh((k+k.T)/2,mass)
    if lam[0]<=0:raise ArithmeticError('Constrained short-circuit stiffness not positive')
    force=-(modes.T@g);observe=modes.T@g
    return SimpleNamespace(w=np.sqrt(lam),force=force,observe=observe)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True);h,body,pm=coupon();results=[];responses=[]
    for depth in (0.,.00049375):
        model=StructuredDefectComponent(recessed_host(h,depth),body,Material(),pm);cms=CoupledCMS(model,**OPTIONS['response-closed'])
        old=eigensystem(model,ThicknessSubspace(model).homogeneous()[0]);new=eigensystem(model,cms.r);cached={}
        for f in FREQUENCIES:
            records={}
            for name,direct in (('mechanical_charge',0.),('full_electrode_charge',-model.cap)):
                a,b=(hann_coefficients(s.w,s.observe,s.force,np.zeros_like(s.force),direct,f) for s in (old,new))
                records[name]=compare_voltage(a,b);cached[f,name]=(a,b)
            results.append(dict(depth_m=depth,frequency_hz=f,units='coulomb at unit prescribed electrode voltage',**records))
            save(out/'checkpoint.json',dict(total=results,complete=False))
            print('short-circuit port drive',depth,f//1000,records['mechanical_charge']['roundoff_adjusted_error_percent'],'%',flush=True)
        responses.append(cached)
    delta=[]
    for f in FREQUENCIES:
        row=dict(frequency_hz=f)
        for name in ('mechanical_charge','full_electrode_charge'):
            a0,b0=responses[0][f,name];a1,b1=responses[1][f,name]
            row[name]=compare_voltage(difference(a0,a1),difference(b0,b1))
        delta.append(row)
    save(out/'port-drive.json',dict(total=results,defect_charge=delta,recording_s=350e-6,
        all_small_reference_eigenmodes_retained=True,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
