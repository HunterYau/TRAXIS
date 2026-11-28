"""Small PZT spectral recurrences and thickness IMEX dispersion, no full plates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.signal import lfilter,hilbert
from traxis.pzt_component_research import body
from traxis.time_workload_research import thickness_dispersion
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Material
from examples.gll_mass_temporal_remedies import analytic_trace


def pulse(f,t,order):
    T=5/f;w=2*np.pi*f;side=w/5;value=np.zeros(len(t),complex)
    for m,coef in [(-2,1/16),(-1,-1/4),(0,3/8),(1,-1/4),(2,1/16)]:
        omega=w+m*side;value+=coef*(1j*omega)**order*np.exp(1j*omega*t)
    value[t>T]=0.
    if order<4:value[np.isclose(t,0.,atol=1e-20,rtol=0)]=0.
    return value


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    c=body(Path(__file__).resolve().parents[1]);i,b=c.interior,c.boundary
    K=c.Kopen[np.ix_(i,i)];M=c.M[np.ix_(i,i)];Kfc=c.Kopen[np.ix_(i,b)];Mfc=c.M[np.ix_(i,b)]
    lam,V=eigh(K,M);obs=c.g[i]@V/c.C;rows=[];saved={}
    for method,Hns in [('leapfrog',4.7),('leapfrog',9.4),('fourth_order',9.4),('fourth_order',18.8),('fourth_order',24.8),('fourth_order',37.6),('fourth_order',49.6),('fourth_order',75.2)]:
        H=Hns*1e-9;B=H*H*lam
        if method=='fourth_order':B=B-B*B/12
        if B.min()<0 or B.max()>=4:
            rows.append(dict(method=method,H_ns=Hns,status='rejected unstable complete component spectrum',maximum_scaled_eigenvalue=float(B.max()),minimum_scaled_eigenvalue=float(B.min())))
            continue
        for f in range(50000,300001,50000):
            tick=time.perf_counter();t=np.arange(int(np.floor(8/f/H))+1)*H;s=pulse(f,t,0);s2=pulse(f,t,2);s4=pulse(f,t,4)
            for mode in ('S0','A0'):
                tick=time.perf_counter()
                wave=fundamental_profile(f,.001,mode,Material());motion=wave.fields(np.array([.0005]))[0][:,0]
                ub=(1e-9*motion[:,None]*np.exp(1j*wave.wavenumber_rad_m*c.mesh.points_m[c.lower,0])).ravel()
                a=-V.T@Kfc@ub;bb=-V.T@Mfc@ub;value=np.zeros(len(t))
                for j in range(len(lam)):
                    force=np.real(a[j]*s+bb[j]*s2);drive=H*H*force
                    if method=='fourth_order':
                        drive=drive*(1-H*H*lam[j]/12)+H**4/12*np.real(a[j]*s2+bb[j]*s4)
                        # Source is zero through third order at burst startup.
                        # Correct the first recurrence value to the Taylor
                        # start, rather than counting a fictitious prehistory.
                        W4=24*(np.pi/(5/f))**4
                        drive[0]=H**4/24*np.real(bb[j]*W4)+H**5/120*np.real(bb[j]*5j*(2*np.pi*f)*W4)
                    value+=obs[j]*lfilter([0.,1.],[1.,-2+B[j],1.],drive)
                value+=np.real((c.g[b]@ub/c.C)*s)
                exact,_=analytic_trace(lam,V,Kfc,Mfc,ub[:,None],c.g[i],c.g[b],c.C,f,t);ref=exact[:,0]
                error=100*np.linalg.norm(value-ref)/np.linalg.norm(ref)
                rows.append(dict(method=method,H_ns=Hns,frequency_hz=f,mode=mode,status='component evaluated',
                    raw_l2_error_percent=float(error),envelope_l2_error_percent=float(100*np.linalg.norm(abs(hilbert(value))-abs(hilbert(ref)))/np.linalg.norm(abs(hilbert(ref)))),
                    pearson=float(np.corrcoef(value,ref)[0,1]),recurrence_steps=len(t)-1,
                    stiffness_actions_per_step=1 if method=='leapfrog' else 2,
                    component_evaluation_seconds=time.perf_counter()-tick,
                    nonmonotone_highest_mode_branch=bool(method=='fourth_order' and H*H*lam[-1]>6),
                    qualification='All-mode small PZT boundary-driven recurrence via lfilter; no full plate or LTS executor'))
                if f==150000 and mode=='A0':
                    key=f'{method}_{Hns}';saved[key+'_t']=t;saved[key+'_voltage']=value;saved[key+'_reference']=ref
        (out/'time-pzt.json').write_text(json.dumps(dict(rows=rows,ordinary_component_cfl_ns=float(2/np.sqrt(lam[-1])*1e9),full_plate_simulations=0),indent=2))
        print(method,Hns,'worst %',max(r['raw_l2_error_percent'] for r in rows if r['method']==method and r['H_ns']==Hns and 'raw_l2_error_percent' in r),flush=True)
    (out/'time-pzt.json').write_text(json.dumps(dict(rows=rows,ordinary_component_cfl_ns=float(2/np.sqrt(lam[-1])*1e9),full_plate_simulations=0),indent=2))
    np.savez_compressed(out/'time-waveforms.npz',**saved)
    # Include all stable/unstable candidates; none is adopted for production.
    dispersion=[thickness_dispersion(5,f,mode,H*1e-9,method) for method in ('leapfrog','fourth_order','directional_imex')
        for H in (9.4,18.8,37.6,75.2,150.4) for f in range(50000,300001,50000) for mode in ('S0','A0')]
    (out/'directional-imex.json').write_text(json.dumps(dict(rows=dispersion,full_plate_simulations=0),indent=2))


if __name__=='__main__':main()
