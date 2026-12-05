"""Small coupled-mass projector/source audit; no time integration."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse
from pathlib import Path
import numpy as np
from examples.defect_current_geometry_time_check import make_coupon
from examples.defect_acceleration_check import save

def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);model=make_coupon();free=np.setdiff1d(np.arange(model.nd),model.boundary_indices()[-1]);M=model.m[free][:,free].toarray();fine=np.asarray(abs(model.t[:,free]).sum(axis=0)).ravel()>0;I=np.flatnonzero(fine);C=np.flatnonzero(~fine);force=-model.g[free];accel=np.linalg.solve(M,force);primary=np.zeros_like(accel);primary[I]=np.linalg.solve(M[np.ix_(I,I)],force[I]);riesz=accel.copy();riesz[C]=-np.linalg.solve(M[np.ix_(C,C)],M[np.ix_(C,I)]@accel[I]);relative=lambda x,y:float(np.linalg.norm(x-y)/np.linalg.norm(y));result=dict(free_dofs=len(free),fine_dofs=len(I),coarse_dofs=len(C),force_outside_fine_relative=float(np.linalg.norm(force[C])/np.linalg.norm(force)),cheap_primary_projector_source_closure_error=relative(primary,accel),existing_Riesz_projector_source_closure_error=relative(riesz,accel),decision='A cheap primary-coordinate projector does not preserve the existing LF2 fine-source contract; no replacement or integration change',full_plate_steps=0,component_steps=0,runpod_operations=0);save(a.output/'qualification.json',result);print(result,flush=True)

if __name__=='__main__':main()
