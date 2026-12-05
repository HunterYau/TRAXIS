"""Current 7-mm PZT on 9-mm coupon: analytical all-mode IMEX study."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from examples.defect_current_geometry_time_check import make_coupon
from examples.defect_acceleration_check import save
from examples.defect_complete_temporal_check import discrete_coefficients
from traxis.defect_complete_layout import CompleteDefectivePlate
from traxis.defect_thickness_imex_research import thickness_and_body,ThicknessPZTImplicit
from traxis.defect_modal_validation import hann_coefficients
from traxis.stable_modal_norm_research import stable_compare

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);model=make_coupon();p=CompleteDefectivePlate.from_component(model,driven_ports=(0,));M=p.m.toarray();K=p.stiffness(np.eye(p.n));F=thickness_and_body(p);w,U=eigh((K+K.T)/2,M);g=p.g.toarray()[:,0];force=-g;rows=[];setup=time.perf_counter();fast_min=eigh((F+F.T)/2,M,eigvals_only=True)[0];references={}
    for f in range(50000,300001,50000):
        for total in (False,True):references[f,total]=hann_coefficients(np.sqrt(w),U.T@(-g if total else g),U.T@force,np.zeros(p.n),p.cap[0] if total else 0.,f)
    for requested in (6e-9,10e-9,20e-9,40e-9):
        N=int(np.ceil(350e-6/requested/840))*840;H=350e-6/N
        try:op=ThicknessPZTImplicit(M,K,F,H)
        except ArithmeticError as e:rows.append(dict(requested_H_s=requested,H_s=H,stable=False,error=str(e)));continue
        B=H*H*op.solve(K);load=op.solve(force);metrics=[]
        for f in range(50000,300001,50000):
            for total in (False,True):
                discrete=discrete_coefficients(B,op.mass,load,-g if total else g,H,f,ratio=1)
                if total:discrete.sine[-3:]+=p.cap[0]*np.array([.5,-.25,-.25])
                metric=stable_compare(references[f,total],discrete,target=2e-6,cache=a.output/'norm-cache');metrics.append(dict(frequency_hz=f,observable='terminal_charge' if total else 'motional_charge',metric=metric))
        u=np.random.default_rng(77).normal(size=p.n)*1e-11;old=u.copy();e0=op.energy(old,u);tick=time.perf_counter()
        for _ in range(48):new=op.step(old,u,np.zeros(p.n));old,u=u,new
        elapsed=time.perf_counter()-tick;drift=abs(op.energy(old,u)/e0-1);worst=max(r['metric']['upper_percent'] for r in metrics);rows.append(dict(H_s=H,requested_H_s=requested,steps_if_used=N,stable=True,metrics=metrics,worst_upper_percent=worst,modified_energy_drift=drift,CPU_component_step_s=elapsed/48,configuration=op.report));save(a.output/'qualification.json',dict(rows=rows,n=p.n,fast_generalized_min_eigenvalue=fast_min,scope='Independent 9-mm/7-mm-PZT, all-mode 350-us analytical charge comparison; 48 homogeneous component steps per H, no full plate or full-layout qualification',full_plate_steps=0,RunPod_operations=0));print('THICKNESS/PZT IMEX',H*1e9,'ns, error %',worst,'energy',drift,flush=True)
    p.close()

if __name__=='__main__':main()
