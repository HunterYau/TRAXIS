"""Complete spectra and voltage responses of a small bonded component only.

Discrete impulse responses are evaluated spectrally, then convolved with the
exact sampled boundary force. No full plate is constructed or time marched.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from scipy import sparse
from scipy.linalg import eigh,solve_triangular
from scipy.signal import fftconvolve,hilbert
from traxis.config import Plate,Material
from traxis.gpu_tensor import make_layout
from traxis.tensor_hex import make_grid,assemble_tensor
from traxis.quadratic_pzt_sparse import SparseAttachment
from traxis.pzt_receiver import DiskGeometry
from traxis.pzt_component_research import body
from traxis.lts_configuration_research import ComponentSpectrum,stabilized_split_step
from traxis.lamb_profiles import fundamental_profile
from examples.gll_mass_temporal_remedies import analytic_trace


def model(root):
    c=body(root);plate=Plate(.04,.02,.001);layout=make_layout(plate,(4,2,1),2)
    host=assemble_tensor(make_grid(plate,(4,2,1),2),Material());nh=len(host.grid.points_m)
    data=SimpleNamespace(n=c.n,mesh=c.mesh,lower=c.lower,upper=np.flatnonzero(c.mesh.points_m[:,2]>.0005-1e-14),
        report=dict(radius_m=.005,thickness_m=.0005),capacitance_f=c.C,g=c.g,
        scalar_mass=c.assembly.mass[:c.n,:c.n],volume_m3=float(c.assembly.mass[:c.n,:c.n].sum())/c.material.density_kg_m3)
    a=SparseAttachment(data,layout,DiskGeometry((.02,.01),.005,.0005,'top',1),first_dof=3*nh)
    local=a.t.tocoo();rr=[];cc=[];vv=[]
    for component in range(3):
        rr.extend((component*c.n+local.row).tolist());cc.extend(a.indices[a.positions[local.col,component]].tolist());vv.extend(local.data.tolist())
    T=sparse.coo_matrix((vv,(rr,cc)),shape=(3*c.n,a.next_dof)).tocsr()
    K=np.asarray(T.T@(c.Kopen@T.toarray()));M=np.asarray(T.T@(c.M@T.toarray()))
    K[:3*nh,:3*nh]+=host.stiffness.toarray();M[:3*nh,:3*nh]+=np.diag(host.mass_kg)
    xyz=host.grid.points_m;rim=np.flatnonzero((abs(xyz[:,0])<1e-14)|(abs(xyz[:,0]-.04)<1e-14)|(abs(xyz[:,1])<1e-14)|(abs(xyz[:,1]-.02)<1e-14))
    fixed=np.concatenate([rim+k*nh for k in range(3)]);free=np.setdiff1d(np.arange(a.next_dof),fixed)
    fine=np.zeros(a.next_dof,bool);fine[a.indices]=True
    # Entire local host columns surrounding the footprint, not just the top.
    selected=(abs(xyz[:,0]-.02)<=.01+1e-14)&(abs(xyz[:,1]-.01)<=.01+1e-14)
    for component in range(3):fine[component*nh+np.flatnonzero(selected)]=True
    g=np.asarray(T.T@c.g).ravel()
    return SimpleNamespace(K=K[np.ix_(free,free)],M=M[np.ix_(free,free)],Kfc=K[np.ix_(free,fixed)],Mfc=M[np.ix_(free,fixed)],
        g=g[free],gb=g[fixed],C=c.C,fine=fine[free],xyz_rim=xyz[rim],body=c,free=free,fixed=fixed)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    root=Path(__file__).resolve().parents[1];m=model(root);s=ComponentSpectrum(m.K,m.M,m.fine,max_ratio=4)
    lam,V=eigh(s.S);g=solve_triangular(s.L,m.g,lower=True);Kfc=solve_triangular(s.L,m.Kfc,lower=True);Mfc=solve_triangular(s.L,m.Mfc,lower=True)
    shapes=[];forcecols=[]
    for f in range(50000,300001,50000):
        for mode in ('S0','A0'):
            profile=fundamental_profile(f,.001,mode,Material());u=profile.fields(m.xyz_rim[:,2]-.0005)[0]
            shape=(1e-9*u*np.exp(1j*profile.wavenumber_rad_m*m.xyz_rim[:,0])[None]).ravel()
            shapes.append((f,mode,shape));a=-Kfc@shape;b=-Mfc@shape
            forcecols.extend([a.real,-a.imag,b.real,-b.imag])
    F=np.column_stack(forcecols);records=[];screens=[];duration=350e-6
    for Hns,p,nu in [(9.4,2,0.),(12.4,2,0.),(18.8,2,0.),(24.8,2,0.),(37.6,2,0.),(49.6,2,0.),
                     (18.8,4,0.),(37.6,4,0.),(49.6,4,0.),(75.2,4,0.),(24.8,2,.05),(37.6,2,.05),(49.6,2,.05),(75.2,4,.05)]:
        tick=time.perf_counter();H=Hns*1e-9;report=s.screen(H,p,nu);screens.append(report)
        if not report['passes_existing_3p8_margin']:
            print('screen rejected component candidate',Hns,p,nu,report['maximum_scaled_eigenvalue'],flush=True)
            (out/'coupled-lts.json').write_text(json.dumps(dict(dofs=len(m.K),fine_dofs=int(m.fine.sum()),full_component_ordinary_dt_s=s.full_dt,
                screens=screens,rows=records,scope='small 40x20 mm Q2 aluminum + 1-ring/8-sided Q2 PZT, fixed rim, 350 us spectral impulse response',full_plate_simulations=0),indent=2))
            continue
        B=s.matrix(H,p,nu);e,U=eigh(B);e=np.maximum(e,0.);theta=np.arccos(np.clip(1-e/2,-1,1));den=np.sin(theta)
        drive=stabilized_split_step(np.zeros_like(F),np.zeros_like(F),H,p,lambda x:s.S@x,
            lambda x:s.S@(x*m.fine[:,None]),F,nu=nu)
        weight=(g@U)[:,None]*(U.T@drive)/m.C
        steps=int(np.floor(duration/H));t=np.arange(steps+1)*H;kernel=np.empty((len(t),len(forcecols)))
        for first in range(0,len(t),256):
            n=np.arange(first,min(first+256,len(t)))[:,None];waves=np.sin(n*theta[None,:])/den[None,:]
            tiny=abs(den)<1e-9
            if tiny.any():waves[:,tiny]=n
            kernel[first:first+len(n)]=waves@weight
        for j,(f,mode,shape) in enumerate(shapes):
            T=5/f;w=2*np.pi*f;side=w/5;inside=t<=T
            W=np.where(inside,3/8-.5*np.cos(side*t)+.125*np.cos(2*side*t),0.)
            W1=np.where(inside,.5*side*np.sin(side*t)-.25*side*np.sin(2*side*t),0.)
            W2=np.where(inside,.5*side**2*np.cos(side*t)-.5*side**2*np.cos(2*side*t),0.)
            carrier=np.exp(1j*w*t);base=W*carrier;second=(W2+2j*w*W1-w*w*W)*carrier
            sources=[base.real,base.imag,second.real,second.imag]
            value=sum(fftconvolve(kernel[:,4*j+k],src)[:len(t)] for k,src in enumerate(sources))
            value+=np.real(m.gb@shape/m.C*base)
            # Independent exact continuous modal response to the SAME imposed
            # boundary motion, no time/phase/amplitude alignment.
            expected,_=analytic_trace(lam,V,Kfc,Mfc,shape[:,None],g,m.gb,m.C,f,t);ref=expected[:,0]
            pulse=t<=T;phase=np.sum(value[pulse]*np.exp(-1j*w*t[pulse]));phase_ref=np.sum(ref[pulse]*np.exp(-1j*w*t[pulse]))
            row=dict(H_ns=Hns,h_ns=Hns/p,ratio=p,nu=nu,frequency_hz=f,mode=mode,
                raw_l2_error_percent=float(100*np.linalg.norm(value-ref)/np.linalg.norm(ref)),
                pulse_l2_error_percent=float(100*np.linalg.norm(value[pulse]-ref[pulse])/np.linalg.norm(ref[pulse])),
                envelope_l2_error_percent=float(100*np.linalg.norm(abs(hilbert(value))-abs(hilbert(ref)))/np.linalg.norm(abs(hilbert(ref)))),
                pearson=float(np.corrcoef(value,ref)[0,1]),carrier_phase_difference_deg=float(np.angle(phase/phase_ref,deg=True)),
                absolute_rms_error_v=float(np.sqrt(np.mean((value-ref)**2))),recording_s=float(t[-1]))
            records.append(row)
        report['component_evaluation_seconds']=time.perf_counter()-tick
        print('voltage',Hns,p,nu,'worst %',max(r['raw_l2_error_percent'] for r in records if (r['H_ns'],r['ratio'],r['nu'])==(Hns,p,nu)),flush=True)
        (out/'coupled-lts.json').write_text(json.dumps(dict(dofs=len(m.K),fine_dofs=int(m.fine.sum()),full_component_ordinary_dt_s=s.full_dt,
            screens=screens,rows=records,scope='small 40x20 mm Q2 aluminum + 1-ring/8-sided Q2 PZT, fixed rim, 350 us spectral impulse response',full_plate_simulations=0),indent=2))
    # Cheap dense 2-DOF sweep resolves narrow instability windows deliberately.
    A=np.array([[4.,-12.],[-12.,400.]]);toy=ComponentSpectrum(A,np.eye(2),np.array([False,True]),max_ratio=8);sweep=[]
    for ratio in (2,4,8):
        for nu in (0.,.05):
            for H in np.linspace(.01,.19,1201):
                r=toy.screen(float(H),ratio,nu);sweep.append(r)
    (out/'toy-stability.json').write_text(json.dumps(dict(rows=sweep),indent=2))
if __name__=='__main__':main()
