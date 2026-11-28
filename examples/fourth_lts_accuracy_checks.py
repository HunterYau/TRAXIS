"""Source discretization and exact shared-node discrepancies, bounded models."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh,solve_triangular
from scipy.signal import fftconvolve
from examples.component_lts_accuracy import model
from examples.time_workload_component_check import pulse
from examples.fourth_lts_component_study import green,metrics
from traxis.lts_configuration_research import ComponentSpectrum,stabilized_split_step
from traxis.fourth_lts_research import ME4Component
from traxis.discrete_wave_reference import hann_discrete_trace


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    m=model(Path(__file__).resolve().parents[1]);sp=ComponentSpectrum(m.K,m.M,m.fine);A=sp.S;n=len(A)
    load=solve_triangular(sp.L,m.g,lower=True);probe=load/m.C;H0=9.4e-9;z=np.zeros(n)
    B0=sp.matrix(H0,2,0.);e0,U0=eigh(B0);q0=stabilized_split_step(z,z,H0,2,lambda x:A@x,lambda x:A@(x*m.fine),load)
    w0=(probe@U0)*(U0.T@q0);rows=[]
    for family,stages,Hns in (('me4',1,56.4),('cheb4',3,94.)):
        H=Hns*1e-9;c=ME4Component(A,m.fine,H,stages,filter_family=family);q,d=c.lifted(load)
        stride=round(H/H0);assert abs(H/H0-stride)<1e-12
        indices=np.arange(int(350e-6/H)+1);t=indices*H;w=(probe@c.inverse_root@c.vectors)*(c.vectors.T@c.root@q)
        d0,d2=c.source_vectors(load);_,_,k=green(c.B,c.root,c.inverse_root,probe,np.c_[d0,d2],H)
        # Independent direct propagation in the complete weighted eigenbasis.
        from scipy.signal import lfilter
        for f in range(50000,300001,50000):
            s=pulse(f,t,0).real;s2=pulse(f,t,2).real
            current=hann_discrete_trace(c.eigen,w,H,f,indices)+(probe@d)*s
            old=hann_discrete_trace(e0,w0,H0,f,indices*stride)
            analytic=fftconvolve(k[:,0],s)[:len(t)]+fftconvolve(k[:,1],s2)[:len(t)]
            central=np.r_[s[1],s[2:]-2*s[1:-1]+s[:-2],0.]/(H*H)
            direct=fftconvolve(k[:,0],s)[:len(t)]+fftconvolve(k[:,1],central)[:len(t)]
            rows.append(dict(family=family,stages=stages,H_ns=Hns,frequency_hz=f,
                difference_from_original_lts_at_exact_shared_nodes_percent=float(100*np.linalg.norm(current-old)/np.linalg.norm(old)),
                centered_source_vs_analytic_second_derivative_percent=float(100*np.linalg.norm(current-analytic)/np.linalg.norm(analytic)),
                lifting_vs_direct_centered_source_relative=float(np.linalg.norm(current-direct)/np.linalg.norm(direct))))
    # Quantify observation-stride sensitivity for the finest accuracy-grid case.
    H=1.88e-9;B=sp.matrix(H,2,.05);e,U=eigh(B);q=stabilized_split_step(z,z,H,2,lambda x:A@x,lambda x:A@(x*m.fine),load,nu=.05)
    w=(probe@U)*(U.T@q);indices=np.arange(int(350e-6/H)+1);t=indices*H
    value=hann_discrete_trace(e,w,H,300000,indices)
    from examples.gll_mass_temporal_remedies import analytic_trace
    lam,V=eigh(m.K,m.M);ref,_=analytic_trace(lam,V,-m.g[:,None],np.zeros((n,1)),np.ones((1,1)),m.g,np.zeros(1),m.C,300000,t)
    err=value-ref[:,0]
    sampling=dict(all_native_nodes_error_percent=float(100*np.linalg.norm(err)/np.linalg.norm(ref[:,0])),
        every_fifth_native_node_error_percent=float(100*np.linalg.norm(err[::5])/np.linalg.norm(ref[::5,0])),
        qualification='Diagnostic of the metric observation grid; solver and source time steps unchanged')
    # Independent spectral construction of the local filter via symmetric U.
    from traxis.fourth_lts_research import cheb4_coefficients
    from numpy.polynomial.polynomial import polyval
    eigen_checks=[]
    for stages,Hns in ((3,94.),(6,47.)):
        H=Hns*1e-9;c=ME4Component(A,m.fine,H,stages,filter_family='cheb4')
        scale=eigh(A,eigvals_only=True)[-1];U=(c.root*m.fine[None,:])@c.root*scale
        v,Q=eigh((U+U.T)/2);F=(Q*polyval(H*H*v,cheb4_coefficients(stages)))@Q.T
        alt=H*H*A-H**4*A@F@A;actual=c.root@c.B@c.inverse_root
        residual=float(np.linalg.norm(actual-alt)/np.linalg.norm(alt))
        if residual>1e-9:raise ArithmeticError(('independent fourth local filter',residual))
        eigen_checks.append(dict(stages=stages,H_ns=Hns,relative_matrix_difference=residual,
            alternative_minimum=float(eigh(alt,eigvals_only=True)[0]),alternative_maximum=float(eigh(alt,eigvals_only=True)[-1]),
            original_minimum=float(c.eigen[0]),original_maximum=float(c.eigen[-1])))
    (out/'checks.json').write_text(json.dumps(dict(rows=rows,observation_sampling=sampling,independent_filter_spectra=eigen_checks,full_plate_simulations=0),indent=2)+'\n')
    print('worst lifting/direct relative',max(r['lifting_vs_direct_centered_source_relative'] for r in rows),flush=True)
    print('worst curvature change %',max(r['centered_source_vs_analytic_second_derivative_percent'] for r in rows),flush=True)
    print(sampling,flush=True)

if __name__=='__main__':main()
