"""Accuracy-matched integrations of bounded bonded components, never full plates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import psutil
from scipy.linalg import eigh,solve_triangular
from scipy.signal import fftconvolve,hilbert,lfilter
from examples.component_lts_accuracy import model
from examples.time_workload_component_check import pulse
from examples.gll_mass_temporal_remedies import analytic_trace
from traxis.lts_configuration_research import ComponentSpectrum,stabilized_split_step
from traxis.fourth_lts_research import ME4Component,me4_step,me4_horner,source_lift,composition_matrix,multilevel_delta
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Material


def metrics(y,ref,t,f):
    e=y-ref;env=abs(hilbert(y));renv=abs(hilbert(ref));inside=t<=5/f
    windows={str(end):float(100*np.linalg.norm(e[t<=end*1e-6])/max(np.linalg.norm(ref[t<=end*1e-6]),1e-300)) for end in (50,100,200,350)}
    phase=np.sum(y[inside]*np.exp(-2j*np.pi*f*t[inside]));pr=np.sum(ref[inside]*np.exp(-2j*np.pi*f*t[inside]))
    return dict(raw_l2_error_percent=float(100*np.linalg.norm(e)/np.linalg.norm(ref)),
        envelope_l2_error_percent=float(100*np.linalg.norm(env-renv)/np.linalg.norm(renv)),pearson=float(np.corrcoef(y,ref)[0,1]),
        absolute_rms_difference_v=float(np.sqrt(np.mean(e*e))),carrier_phase_difference_deg=float(np.angle(phase/pr,deg=True)),
        cumulative_raw_error_percent=windows,recording_s=float(t[-1]))


def green(B,root,invroot,probe,loads,H,duration=350e-6):
    C=root@B@invroot;defect=np.linalg.norm(C-C.T)/max(np.linalg.norm(C),1e-300)
    if defect>5e-9:raise ArithmeticError(('weighted symmetry',defect))
    e,U=eigh((C+C.T)/2);stable=bool(e[0]>0 and e[-1]<3.8)
    screen=dict(stable=stable,passes_existing_3p8_margin=stable,theoretically_stable=bool(e[0]>0 and e[-1]<4.),minimum_scaled_eigenvalue=float(e[0]),maximum_scaled_eigenvalue=float(e[-1]),weighted_symmetry_residual=float(defect))
    if not stable:return screen,None,None
    theta=np.arccos(1-e/2);weights=((probe@invroot@U)/np.sin(theta))[:,None]*(U.T@root@loads)
    t=np.arange(int(np.floor(duration/H))+1)*H;kernel=np.empty((len(t),loads.shape[1]))
    for start in range(0,len(t),256):
        n=np.arange(start,min(start+256,len(t)))[:,None];kernel[start:start+len(n)]=np.sin(n*theta[None])@weights
    return screen,t,kernel


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('2 GiB host headroom required; predicted peak <0.5 GiB')
    start=time.perf_counter();m=model(Path(__file__).resolve().parents[1]);spec=ComponentSpectrum(m.K,m.M,m.fine,max_ratio=8)
    A=spec.S;n=len(A);I=np.eye(n);zero=np.zeros(n);load=solve_triangular(spec.L,m.g,lower=True);probe=load/m.C
    lam,V=eigh(m.K,m.M);F=-m.g[:,None];Z=np.zeros_like(F);cases=[];rows=[];saved={};boundary=[]
    # Fixed predeclared grid: no score fitting, no changes to the physical model.
    candidates=[('lf2',2,0.,h) for h in (4.7,9.4,18.8)]+[
        ('lf2',p,.05,h) for p in (2,4,8) for h in (9.4,18.8,37.6,56.4)]+[
        ('me4',p,0.,h) for p in (1,2,4,8) for h in (9.4,18.8,37.6,56.4,75.2)]
    def save():
        (out/'component.json').write_text(json.dumps(dict(dofs=n,ordinary_cfl_ns=spec.full_dt*1e9,setup_seconds=setup,
            cases=cases,rows=rows,boundary_rows=boundary,full_plate_simulations=0,runpod_operations=0,
            scope='531 DOF 40x20 mm bonded model, fixed rim, original consistent mass/electrical/tie, 350 us all-mode reference'),indent=2)+'\n')
    setup=time.perf_counter()-start
    for method,p,nu,Hns in candidates:
        tick=time.perf_counter();H=Hns*1e-9;label=f'{method}-p{p}-nu{nu}-H{Hns}'
        if method=='me4':
            comp=ME4Component(A,m.fine,H,p);B=comp.B;root=comp.root;inverse=comp.inverse_root
            d0,d2=comp.source_vectors(load);q,d=source_lift(B,d0,d2,H)
            full=2;local=2*(p-1)
            residual=me4_horner(zero,load,H,p,lambda x:A@x,lambda x:A@(x*m.fine),zero,zero)
            reference=me4_step(zero,load,H,p,lambda x:A@x,lambda x:A@(x*m.fine),zero,zero)
            equivalent=float(np.linalg.norm(residual-reference)/max(np.linalg.norm(reference),1e-300))
        else:
            B=spec.matrix(H,p,nu);root=I;inverse=I;d=np.zeros(n);full=1;local=p-1;equivalent=0.
            q=stabilized_split_step(zero,zero,H,p,lambda x:A@x,lambda x:A@(x*m.fine),load,nu=nu)
        screen,t,k=green(B,root,inverse,probe,q[:,None],H)
        record=dict(label=label,method=method,ratio=p,nu=nu,H_ns=Hns,h_ns=Hns/p,full_actions=full,local_actions=local,
            horner_delta_relative_difference=equivalent,**screen)
        cases.append(record)
        if screen['stable']:
            for f in range(50000,300001,50000):
                src=pulse(f,t,0).real;y=fftconvolve(k[:,0],src)[:len(t)]+(probe@d)*src
                expected,_=analytic_trace(lam,V,F,Z,np.ones((1,1)),m.g,np.zeros(1),m.C,f,t);ref=expected[:,0]
                rows.append(dict(label=label,method=method,ratio=p,H_ns=Hns,frequency_hz=f,**metrics(y,ref,t,f)))
                if f==300000 and Hns in (9.4,37.6,56.4):saved[label+'_t']=t;saved[label+'_value']=y;saved[label+'_reference']=ref
            record['worst_raw_error_percent']=max(r['raw_l2_error_percent'] for r in rows if r['label']==label)
        record['component_verification_wall_s']=time.perf_counter()-tick;save()
        print(label,'stable',screen['stable'],'worst',record.get('worst_raw_error_percent'),flush=True)
    # Independent S0/A0 prescribed-boundary check on selected predeclared cases.
    # Four spatial source columns per mode: Kfc/Mfc times real/imag motion.
    Kfc=solve_triangular(spec.L,m.Kfc,lower=True);Mfc=solve_triangular(spec.L,m.Mfc,lower=True)
    shapes=[];loads=[]
    for f in range(50000,300001,50000):
        for mode in ('S0','A0'):
            wave=fundamental_profile(f,.001,mode,Material());shape=(1e-9*wave.fields(m.xyz_rim[:,2]-.0005)[0]*np.exp(1j*wave.wavenumber_rad_m*m.xyz_rim[:,0])[None]).ravel()
            shapes.append((f,mode,shape));a=-Kfc@shape;b=-Mfc@shape;loads.extend([a.real,-a.imag,b.real,-b.imag])
    L=np.column_stack(loads)
    for Hns,p in ((9.4,1),(37.6,2),(56.4,4)):
        H=Hns*1e-9;c=ME4Component(A,m.fine,H,p);d0,d2=c.source_vectors(L);q,d=source_lift(c.B,d0,d2,H)
        screen,t,k=green(c.B,c.root,c.inverse_root,probe,q,H)
        if not screen['stable']:continue
        for j,(f,mode,shape) in enumerate(shapes):
            s=pulse(f,t,0);s2=pulse(f,t,2);sources=[s.real,s.imag,s2.real,s2.imag]
            y=sum(fftconvolve(k[:,4*j+l],src)[:len(t)]+(probe@d[:,4*j+l])*src for l,src in enumerate(sources))
            y+=np.real(m.gb@shape/m.C*s)
            ref,_=analytic_trace(lam,V,m.Kfc,m.Mfc,shape[:,None],m.g,m.gb,m.C,f,t)
            boundary.append(dict(H_ns=Hns,ratio=p,frequency_hz=f,mode=mode,**metrics(y,ref[:,0],t,f)))
        print('boundary',Hns,p,'worst',max(r['raw_l2_error_percent'] for r in boundary if r['H_ns']==Hns),flush=True);save()
    np.savez_compressed(out/'waveforms.npz',**saved)
    # Small noncommuting toy: naive polynomial composition fails order four;
    # genuine symmetric composition is order four but costs many more actions.
    toy=np.array([[4.,-12.],[-12.,400.]]);fine=np.array([False,True]);sp=ComponentSpectrum(toy,np.eye(2),fine,max_ratio=8);toyrows=[]
    for p in (2,4,8):
        for H in (.025,.05,.1,.1414,.18):
            B=sp.matrix(H,p,.05);naive=B-B@B/12
            T=composition_matrix(toy,fine,H,p,.05)
            toyrows.append(dict(ratio=p,H=H,chebyshev_radius=float(max(abs(np.linalg.eigvals(np.block([[2*np.eye(2)-B,-np.eye(2)],[np.eye(2),np.zeros((2,2))]]))))),
                fourth_composition_radius=float(max(abs(np.linalg.eigvals(T)))),naive_order4_defect_over_H4=float(np.linalg.norm(naive-(H*H*toy-H**4*toy@toy/12))/H**4)))
    # Actual three-scale nested model, kept distinct from TRAXIS physical fixture.
    A3=np.array([[4.,-1.,0.],[-1.,64.,-4.],[0.,-4.,1024.]]);p1=np.array([0.,1.,1.]);p2=np.array([0.,0.,1.]);multi=[]
    for H in (.02,.04,.08,.12):
        for ratios in ((2,2),(4,2)):
            B=-2*multilevel_delta(np.eye(3),H,*ratios,lambda x:A3@x,lambda x:A3@(x*p1[:,None]),lambda x:A3@(x*p2[:,None]),np.zeros((3,3)))
            e=np.linalg.eigvals(B);multi.append(dict(H=H,ratios=ratios,symmetry_residual=float(np.linalg.norm(B-B.T)/np.linalg.norm(B)),minimum=float(e.min().real),maximum=float(e.max().real),stable=bool(max(abs(e.imag))<1e-9 and e.min().real>0 and e.max().real<3.8)))
    (out/'toy.json').write_text(json.dumps(dict(composition=toyrows,multilevel=multi),indent=2)+'\n')

if __name__=='__main__':main()
