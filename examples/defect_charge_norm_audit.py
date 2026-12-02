"""Resolve saved small-component driven-charge norm uncertainty; no stepping."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from examples.defect_cms_port_drive_check import eigensystem
from examples.defect_coupled_cms_study import coupon,OPTIONS,difference
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save
from traxis.defect_component_optimized import StructuredDefectComponent
from traxis.defect_component_transfer_research import recessed_host
from traxis.defect_coupled_cms_research import CoupledCMS
from traxis.defect_workload_research import ThicknessSubspace
from traxis.defect_modal_validation import hann_coefficients
from traxis.stable_modal_norm_research import stable_compare
from traxis.config import Material


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--frequency',type=int,choices=FREQUENCIES)
    p.add_argument('--order',type=int,choices=[12,16],default=16);args=p.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project output required')
    out.mkdir(parents=True,exist_ok=True);host,body,pm=coupon();responses=[]
    for depth in (0.,.00049375):
        model=StructuredDefectComponent(recessed_host(host,depth),body,Material(),pm);cms=CoupledCMS(model,**OPTIONS['response-closed'])
        responses.append((eigensystem(model,ThicknessSubspace(model).homogeneous()[0]),eigensystem(model,cms.r),model.cap))
    rows=[]
    for f in [args.frequency] if args.frequency else FREQUENCIES:
        path=out/f'{f}-order{args.order}.json'
        if path.exists():continue
        tick=time.perf_counter();records={}
        for name in ('mechanical_charge','full_electrode_charge'):
            coeff=[]
            for old,new,cap in responses:
                direct=0. if name=='mechanical_charge' else -cap
                coeff.append([hann_coefficients(s.w,s.observe,s.force,np.zeros_like(s.force),direct,f) for s in (old,new)])
            a=difference(coeff[0][0],coeff[1][0]);b=difference(coeff[0][1],coeff[1][1])
            records[name]=stable_compare(a,b,order=args.order)
            print('stable charge norm',f,name,records[name]['relative_l2_percent'],records[name]['upper_percent'],'%',flush=True)
        save(path,dict(frequency_hz=f,order=args.order,records=records,elapsed_s=time.perf_counter()-tick,
            reference='same full small eigensystems as d617c4d, all eigenmodes retained',full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
