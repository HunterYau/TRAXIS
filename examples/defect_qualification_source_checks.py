"""Manufactured oscillators: endpoint regularity, not a plate experiment."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy import sparse
from traxis.defect_method_qualification import DiscreteBurst,matched_step,compare
from traxis.defect_modal_validation import hann_coefficients
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    if not out.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs only')
    w=2*np.pi*np.array([170000.,410000.,900000.]);g=np.array([.7,.2,.9]);lift=np.array([1e-9,-2e-9,3e-9])
    # k below defines the boundary load only; internal dynamics are the supplied
    # diagonal oscillator pencil. This is a manufactured forcing-order test.
    k=np.diag(w*w)-np.outer(g,g);k[0,1]+=2e10;k[1,0]+=2e10
    model=SimpleNamespace(k=k,m=np.eye(3),g=g,cap=1.,bi=sparse.csr_matrix((3,0)))
    modal=SimpleNamespace(omega=w,modes=np.eye(3),p=sparse.eye(3),model=model,observation=g,
                          di=SimpleNamespace(solve=lambda x:x))
    f0=-(k+np.outer(g,g))@lift;f=150000
    ref=hann_coefficients(w,g,f0,-lift,g@lift,f);rows=[]
    for method in ('fourth','cheb4'):
        for lifted in (False,True):
            errors=[]
            for target in (80e-9,40e-9,20e-9):
                H=matched_step(target);d=DiscreteBurst(modal,H,method,3,mass_lift=lifted)
                with patch('traxis.defect_workload_research.prescribed_profile',return_value=lift):r=d.coefficients(f,'S0')
                error=compare(ref,r);errors.append(error['error_percent'])
                rows.append(dict(method=method,mass_lift=lifted,H_s=H,**error))
            print(method,'mass lift',lifted,'errors',errors,'refinement ratios',np.array(errors[:-1])/errors[1:],flush=True)
    save(out/'source-regularity.json',dict(rows=rows,scope='Manufactured three-oscillator source regularity check',
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))


if __name__=='__main__':main()
