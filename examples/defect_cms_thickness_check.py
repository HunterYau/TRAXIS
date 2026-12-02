"""All-mode small coupon composition check: retained HP7 + new local CMS."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from scipy import sparse
from examples.defect_coupled_cms_study import coupon,OPTIONS,difference
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save
from traxis.config import Material
from traxis.pzt_contact_coupon_research import base_patches,mesh_from_patches
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_coupled_cms_research import CoupledCMS
from traxis.defect_workload_research import ThicknessSubspace
from traxis.defect_modal_validation import ModalCoupon,compare_voltage


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True);_,body,pm=coupon();patches,count,_=base_patches(pm)
    host=mesh_from_patches(patches,1,[0,.00049375,*np.linspace(.000740625,.001975,5),.003055,.003175],half_y=True,quarter_voltage=True)
    responses=[];records=[];rows=[]
    for depth in (0.,.00049375):
        model=StructuredDefectComponent(recessed_host(host,depth),body,Material(),pm);tick=time.perf_counter()
        cms=CoupledCMS(model,**OPTIONS['response-closed'])
        hp=ThicknessSubspace(model,[dict(lo=.000740625,hi=.001975,degree=7)])
        hostmap=hp.r[cms.hostfree];keep=np.flatnonzero(np.asarray(abs(hostmap).sum(axis=0)).ravel()>0)
        transform=sparse.block_diag([hostmap[:,keep],sparse.eye(cms.basis.nr)],format='csr')
        combined=cms.r@transform
        original=ModalCoupon(model,ThicknessSubspace(model).homogeneous()[0]);previous=ModalCoupon(model,hp.homogeneous()[0]);new=ModalCoupon(model,combined)
        if combined[model.boundary_indices()[-1]].nnz:raise ArithmeticError('Composed basis violates original boundary')
        if new.omega[-1]>original.omega[-1]*(1+1e-10):raise ArithmeticError('Ritz stability inequality failed')
        records.append(dict(depth_m=depth,original=original.report,previous_hp7=previous.report,combined=new.report,
            setup_s=time.perf_counter()-tick,csr_composition_bytes=combined.data.nbytes+combined.indices.nbytes+combined.indptr.nbytes))
        response={}
        for f in FREQUENCIES:
            for mode in ('S0','A0'):
                a,b,c=(obj.coefficients(f,mode) for obj in (original,previous,new));response[f,mode]=(a,b,c)
                rows.append(dict(depth_m=depth,frequency_hz=f,mode=mode,vs_original=compare_voltage(a,c),incremental_vs_hp7=compare_voltage(b,c)))
        responses.append(response);print('HP7 + CMS component',depth,'complete',flush=True)
    delta=[]
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            a0,b0,c0=responses[0][f,mode];a1,b1,c1=responses[1][f,mode]
            a,b,c=difference(a0,a1),difference(b0,b1),difference(c0,c1)
            delta.append(dict(frequency_hz=f,mode=mode,vs_original=compare_voltage(a,c),incremental_vs_hp7=compare_voltage(b,c)))
    save(out/'composition.json',dict(preprocessing=records,total_voltage=rows,defect_voltage=delta,
        performance_scope='Numerical composition verified; combined GPU mass/executor adapter not implemented or timed',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
