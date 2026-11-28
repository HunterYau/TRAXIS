"""Single-kernel auxiliary-probe verification on 531 DOFs, not a full plate."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy.linalg import eigh
from scipy.signal import lfilter,hilbert
from scipy.linalg import solve_triangular
from scipy.signal import fftconvolve
from examples.component_lts_accuracy import model
from examples.time_workload_component_check import pulse
from examples.gll_mass_temporal_remedies import analytic_trace
from traxis.time_workload_research import auxiliary_adjoint_probes,reconstruct_fourth_order
from traxis.lts_configuration_research import ComponentSpectrum,stabilized_split_step


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    m=model(Path(__file__).resolve().parents[1]);lam,V=eigh(m.K,m.M);P=m.g/m.C;load=m.g
    adjoint=auxiliary_adjoint_probes(m.K,m.M,P);a=V.T@load;obs=P@V;aux=adjoint@V
    defect=np.linalg.norm(aux-lam*obs)/np.linalg.norm(lam*obs)
    # Current LTS method, same component/source, reconstructed from its exact
    # small effective matrix. Compare only exactly shared clock nodes.
    H0=9.4e-9;spec=ComponentSpectrum(m.K,m.M,m.fine,max_ratio=2);B0=spec.matrix(H0,2)
    ev,Q=eigh(B0);th0=np.arccos(1-ev/2)
    normalized_load=solve_triangular(spec.L,load,lower=True)
    normalized_probe=solve_triangular(spec.L,P,lower=True)
    drive=stabilized_split_step(np.zeros(len(load)),np.zeros(len(load)),H0,2,
        lambda x:spec.S@x,lambda x:spec.S@(x*m.fine),normalized_load)
    weights=(normalized_probe@Q)*(Q.T@drive)/np.sin(th0)
    t0=np.arange(int(np.floor(350e-6/H0))+1)*H0;kernel0=np.empty(len(t0))
    for start in range(0,len(t0),256):
        n=np.arange(start,min(start+256,len(t0)))[:,None];kernel0[start:start+len(n)]=np.sin(n*th0[None])@weights
    baseline={f:fftconvolve(kernel0,pulse(f,t0,0).real)[:len(t0)] for f in range(50000,300001,50000)}
    rows=[];screens=[];saved={}
    for Hns in (9.4,18.8,24.8,37.6,49.6,75.2):
        H=Hns*1e-9;x2=H*H*lam;B=x2-x2*x2/12
        stable=bool(B.min()>0 and B.max()<3.8)
        screens.append(dict(H_ns=Hns,stable=stable,maximum_scaled_eigenvalue=float(B.max()),minimum_scaled_eigenvalue=float(B.min()),
            high_mode_branch_nonmonotone=bool(x2.max()>6)))
        if not stable:continue
        theta=np.arccos(1-B/2);t=np.arange(int(np.floor(350e-6/H))+1)*H
        kernel=np.empty(len(t));aux_kernel=np.empty(len(t))
        for start in range(0,len(t),256):
            n=np.arange(start,min(start+256,len(t)))[:,None]
            impulse=np.sin(n*theta[None])/np.sin(theta)[None]
            kernel[start:start+len(n)]=impulse@(obs*a);aux_kernel[start:start+len(n)]=impulse@(aux*a)
        for f in range(50000,300001,50000):
            tick=time.perf_counter();s=pulse(f,t,0).real;s2=pulse(f,t,2).real
            value=reconstruct_fourth_order(kernel,aux_kernel,s,s2,H)
            direct=np.zeros(len(t))
            for j in range(len(lam)):
                drive=a[j]*(H*H*(1-H*H*lam[j]/12)*s+H**4/12*s2)
                direct+=obs[j]*lfilter([0.,1.],[1.,-2+B[j],1.],drive)
            exact,_=analytic_trace(lam,V,-load[:,None],np.zeros((len(load),1)),np.ones((1,1)),m.g,np.zeros(1),m.C,f,t)
            exact=exact[:,0];equivalence=np.linalg.norm(value-direct)/max(np.linalg.norm(direct),1e-300)
            if equivalence>1e-7:raise ArithmeticError(('auxiliary broadband mismatch',Hns,f,equivalence))
            stride=round(H/H0);shared=None;baseline_error=None
            if abs(H/H0-stride)<1e-12:
                previous=baseline[f][::stride];count=min(len(previous),len(value));previous=previous[:count]
                shared=float(100*np.linalg.norm(value[:count]-previous)/np.linalg.norm(previous))
                baseline_error=float(100*np.linalg.norm(previous-exact[:count])/np.linalg.norm(exact[:count]))
            rows.append(dict(H_ns=Hns,frequency_hz=f,raw_l2_error_percent=float(100*np.linalg.norm(value-exact)/np.linalg.norm(exact)),
                difference_from_current_lts_on_exact_shared_nodes_percent=shared,current_lts_error_percent_on_shared_nodes=baseline_error,
                envelope_l2_error_percent=float(100*np.linalg.norm(abs(hilbert(value))-abs(hilbert(exact)))/np.linalg.norm(abs(hilbert(exact)))),
                pearson=float(np.corrcoef(value,exact)[0,1]),reconstruction_relative_error=float(equivalence),
                component_postprocessing_seconds=time.perf_counter()-tick,
                scope='350 us small bonded component, open receiver, external port-shaped mechanical force; all modes, no phase/amplitude fit'))
            if f==150000 and Hns in (9.4,24.8,49.6):
                key=str(Hns);saved[key+'_t']=t;saved[key+'_optimized']=value;saved[key+'_reference']=exact
        print('fourth-order broadband',Hns,'worst waveform %',max(r['raw_l2_error_percent'] for r in rows if r['H_ns']==Hns),flush=True)
        (out/'broadband.json').write_text(json.dumps(dict(rows=rows,screens=screens,dofs=len(m.K),adjoint_identity_relative_error=float(defect),full_plate_simulations=0),indent=2))
    (out/'broadband.json').write_text(json.dumps(dict(rows=rows,screens=screens,dofs=len(m.K),adjoint_identity_relative_error=float(defect),full_plate_simulations=0),indent=2))
    np.savez_compressed(out/'broadband-waveforms.npz',**saved)


if __name__=='__main__':main()
