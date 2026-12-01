"""All-mode, continuous-time validation on small bonded coupons only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_workload_research import ThicknessSubspace
from traxis.defect_modal_validation import ModalCoupon,compare_voltage
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--degree',type=int,choices=[5,7],default=5);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Component project output required')
    out.mkdir(parents=True,exist_ok=True)
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'));patches,count,_=base_patches(pm)
    host=mesh_from_patches(patches,1,[0,.00049375,*np.linspace(.000740625,.001975,5),.003055,.003175],half_y=True,quarter_voltage=True)
    body=mesh_from_patches(patches[:count],1,[0,.00001,.00004,.0001,.0002],half_y=True,quarter_voltage=True)
    results=[];responses=[];preprocessing=[]
    for depth in (0.,.00049375):
        model=StructuredDefectComponent(recessed_host(host,depth),body,Material(),pm)
        original=ThicknessSubspace(model);space=ThicknessSubspace(model,[dict(lo=.000740625,hi=.001975,degree=args.degree)])
        tick=time.perf_counter();ref=ModalCoupon(model,original.homogeneous()[0]);new=ModalCoupon(model,space.homogeneous()[0]);prep=time.perf_counter()-tick
        if new.omega[-1]>ref.omega[-1]*(1+1e-10):raise ArithmeticError('Galerkin Ritz maximum-frequency bound violated')
        preprocessing.append(dict(depth_m=depth,reference=ref.report,reduced=new.report,total_s=prep,
            first_six_resonance_shifts_percent=(100*(new.omega[:6]/ref.omega[:6]-1)).tolist()))
        records={}
        for f in FREQUENCIES:
            for mode in ('S0','A0'):
                a,b=ref.coefficients(f,mode),new.coefficients(f,mode);record=compare_voltage(a,b)
                np.savez_compressed(out/f'coeff-{depth:.8f}-{f}-{mode}.npz',reference_omega=a.omega,reference_sine=a.sine,
                    reference_natural_omega=a.natural_omega,reference_natural_sine=a.natural_sine,
                    candidate_omega=b.omega,candidate_sine=b.sine,candidate_natural_omega=b.natural_omega,candidate_natural_sine=b.natural_sine,duration_s=a.duration_s)
                results.append(dict(depth_m=depth,frequency_hz=f,mode=mode,**record));records[f,mode]=(a,b)
                print('analytic transient',depth,f//1000,mode,record['raw_complex_voltage_l2_error_percent'],'%',flush=True)
        responses.append(records)
    # Compare defect-induced waveforms, retaining both geometries' complete
    # natural spectra. No sampling, fitted shift, modal truncation or gain.
    from types import SimpleNamespace
    def difference(first,second):
        return SimpleNamespace(omega=np.r_[first.omega,second.omega],sine=np.r_[-first.sine,second.sine],
            cosine=np.r_[-first.cosine,second.cosine],natural_omega=np.r_[first.natural_omega,second.natural_omega],
            natural_sine=np.r_[-first.natural_sine,second.natural_sine],duration_s=first.duration_s)
    delta=[]
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            a0,b0=responses[0][f,mode];a1,b1=responses[1][f,mode]
            delta.append(dict(frequency_hz=f,mode=mode,**compare_voltage(difference(a0,a1),difference(b0,b1))))
    save(out/'transient.json',dict(preprocessing=preprocessing,total_voltage=results,defect_voltage=delta,
        harmonic_window_m= [.000740625,.001975],polynomial_degree=args.degree,all_reference_and_candidate_modes_retained=True,
        scope='Small coarse-in-plane coupon; verification of temporal behavior, not full frozen-mesh transient certification',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
