"""Small coupled CMS study. No plate runs, sampled time march, or cloud calls."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from scipy import sparse
from scipy.sparse.linalg import splu
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_coupled_cms_research import CoupledCMS,ExactCouponOperator
from traxis.defect_workload_research import ThicknessSubspace,prescribed_profile
from traxis.defect_modal_validation import ModalCoupon,compare_voltage
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.config import Material
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save,timing,error


OPTIONS={
    'low':dict(modes=8,degree=2),
    'residual':dict(modes=8,degree=4),
    'response':dict(modes=8,degree=2,shifts=(175000.,)),
    'response-wide':dict(modes=8,degree=4,shifts=(100000.,250000.)),
    'response-32':dict(modes=32,degree=4,shifts=(100000.,250000.)),
    'mass-closed':dict(modes=8,degree=2,shifts=(175000.,),interface_mass_closure=True),
    'response-closed':dict(modes=8,degree=4,shifts=(100000.,250000.),interface_mass_closure=True,mass_decouple=True),
}


def coupon():
    pm=PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
    patches,count,_=base_patches(pm)
    host=mesh_from_patches(patches,1,[0,.00049375,.000740625,.001358,.001975,.003055,.003175],half_y=True,quarter_voltage=True)
    body=mesh_from_patches(patches[:count],1,[0,.0000025,.00001,.00004,.0001,.0002],half_y=True,quarter_voltage=True)
    return host,body,pm


def difference(a,b):
    return SimpleNamespace(omega=np.r_[a.omega,b.omega],sine=np.r_[-a.sine,b.sine],cosine=np.r_[-a.cosine,b.cosine],
        natural_omega=np.r_[a.natural_omega,b.natural_omega],natural_sine=np.r_[-a.natural_sine,b.natural_sine],duration_s=a.duration_s)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--candidate',choices=OPTIONS,default='response-closed');p.add_argument('--harmonic-only',action='store_true')
    args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    if psutil.virtual_memory().available<1.5*2**30:raise MemoryError('Small component plan requires 1.5 GiB available RAM')
    out.mkdir(parents=True,exist_ok=True);started=time.perf_counter();host,body,pm=coupon()
    records=[];responses=[];harmonic=[]
    for depth in (0.,.00049375):
        tick=time.perf_counter();model=StructuredDefectComponent(recessed_host(host,depth),body,Material(),pm)
        component_setup=time.perf_counter()-tick
        r0=ThicknessSubspace(model).homogeneous()[0];tick=time.perf_counter();cms=CoupledCMS(model,**OPTIONS[args.candidate]);setup=time.perf_counter()-tick
        rm=(cms.r.T@model.m@cms.r).tocsc();lu=splu(rm)
        rng=np.random.default_rng(1986);rhs=rng.normal(size=(cms.n,3));expected=lu.solve(rhs);actual=cms.mass.solve(rhs)
        mass_error=error(actual,expected);mass_residual=error(rm@actual,rhs)
        # Compare the complete operator, including electrical Schur and host.
        di=splu(model.di);x=rng.normal(size=cms.n);u=cms.r@x
        exact_k=cms.r.T@(model.k@u+model.bi@di.solve(model.bi.T@u)+model.g*(model.g@u)/model.cap)
        stiffness_error=error(cms.stiffness(x),exact_k)
        if max(mass_error,mass_residual,stiffness_error)>2e-9:raise ArithmeticError('Coupled algebra mismatch')
        free=np.flatnonzero(np.asarray(abs(r0).sum(axis=1)).ravel()>0)
        mass0=(r0.T@model.m@r0).tocsc();massfactor=splu(mass0)
        def reference_action(x):
            u=r0@x
            return massfactor.solve(r0.T@(model.k@u+model.bi@di.solve(model.bi.T@u)+model.g*(model.g@u)/model.cap))
        a0=np.ones(r0.shape[1]);a1=np.ones(cms.n);optimized=ExactCouponOperator(model)
        baseline_error=error(optimized.action(a0),(r0@reference_action(a0))[optimized.free])
        if baseline_error>2e-10:raise ArithmeticError('Retained exact optimized reference mismatch')
        old=timing(lambda:optimized.action(a0),repeats=20);new=timing(lambda:cms.action(a1),repeats=20)
        gain=old['median_s']/new['median_s'];saving=old['median_s']-new['median_s']
        diag=SimpleNamespace(report=cms.report)
        entries={};refmodal=newmodal=None
        if not args.harmonic_only:
            refmodal=ModalCoupon(model,r0);newmodal=ModalCoupon(model,cms.r)
        for f in [*FREQUENCIES,75000,125000,175000,225000,275000,325000]:
            f=int(f);w=2*np.pi*f
            # Exact original boundary lift and full interior electrical equations.
            kr=(cms.r.T@model.k@cms.r).toarray();bir=(cms.r.T@model.bi).toarray();gr=np.asarray(cms.r.T@model.g)
            ke=kr+bir@di.solve(bir.T)+np.outer(gr,gr)/model.cap;A=ke-w*w*rm.toarray()
            refs=model.solve(f);rows=[]
            for mode in ('S0','A0'):
                lift=prescribed_profile(model,f,mode)
                force=-(model.k@lift+model.bi@(di.solve((model.bi.T@lift).real)+1j*di.solve((model.bi.T@lift).imag))+
                    model.g*(model.g@lift)/model.cap-w*w*(model.m@lift))
                q=np.linalg.solve(A,cms.r.T@force);u=cms.r@q+lift;voltage=model.g@u/model.cap;ref=refs[mode]
                exact_u=ref['mechanical_displacement_m'];res=abs(voltage-ref['voltage_v'])/max(abs(ref['voltage_v']),1e-300)
                # Physical field/strain-charge diagnostics; no fitted scaling.
                charge=cms.original.bi.T@u
                rows.append(dict(frequency_hz=f,mode=mode,voltage_v=voltage,reference_voltage_v=ref['voltage_v'],
                    voltage_error_percent=100*res,displacement_error_percent=100*error(u,exact_u),
                    interior_charge_contribution_error_percent=100*error(charge,model.bi.T@exact_u),held_out=f not in FREQUENCIES))
                if refmodal is not None and f in FREQUENCIES:
                    ar,br=refmodal.coefficients(f,mode),newmodal.coefficients(f,mode)
                    entries[f,mode]=(ar,br)
                    rows[-1]['transient']=compare_voltage(ar,br)
            harmonic.append(dict(depth_m=depth,frequency_hz=f,rows=rows))
            print('coupled CMS',args.candidate,depth,f//1000,'kHz',max(r['voltage_error_percent'] for r in rows),'%',flush=True)
        responses.append(entries)
        records.append(dict(depth_m=depth,configuration=cms.report,component_setup_s=component_setup,candidate_setup_s=setup,
            mass_inverse_relative_error=mass_error,mass_residual=mass_residual,stiffness_relative_error=stiffness_error,
            reference_action=old,reference_configuration=optimized.report,reference_action_relative_error=baseline_error,
            candidate_action=new,component_action_speedup=gain,
            additional_setup_break_even_actions=max(0.,setup-optimized.report['setup_s'])/saving if saving>0 else None,
            first_six_resonance_shift_percent=(100*(newmodal.omega[:6]/refmodal.omega[:6]-1)).tolist() if refmodal else None,
            cfl_gain=refmodal.omega[-1]/newmodal.omega[-1] if refmodal else None,
            rss_bytes=psutil.Process().memory_info().rss))
        save(out/'checkpoint.json',dict(records=records,harmonic=harmonic))
    delta=[]
    for f in [*FREQUENCIES,75000,125000,175000,225000,275000,325000]:
        for mode in ('S0','A0'):
            a=next(t for t in harmonic if t['depth_m']==0 and t['frequency_hz']==f)
            b=next(t for t in harmonic if t['depth_m']>0 and t['frequency_hz']==f)
            ar=next(t for t in a['rows'] if t['mode']==mode);br=next(t for t in b['rows'] if t['mode']==mode)
            ref=br['reference_voltage_v']-ar['reference_voltage_v'];new=br['voltage_v']-ar['voltage_v']
            row=dict(frequency_hz=int(f),mode=mode,voltage_error_percent=100*abs(new-ref)/max(abs(ref),1e-300))
            if responses[0] and f in FREQUENCIES:
                ar0,ar1=responses[0][f,mode];br0,br1=responses[1][f,mode]
                row['transient']=compare_voltage(difference(ar0,br0),difference(ar1,br1))
            delta.append(row)
    save(out/'study.json',dict(candidate=args.candidate,records=records,harmonic=harmonic,defect_voltage=delta,
        wall_s=time.perf_counter()-started,scope='Small 6-mm bonded coupons only; not frozen full-mesh or production validation',
        physical_contact_reduced=False,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
