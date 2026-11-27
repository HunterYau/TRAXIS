"""All-mode analytic transient on a SMALL isolated PZT, no time integrator.

Prescribed S0/A0 bottom motion, five-cycle Hann-squared carrier, ideal open
electrode. Dense generalized modes are limited to this small component.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2';os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import psutil
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import splu
from scipy.signal import hilbert
from traxis.spectral_piezoelectric import disk_mesh,assemble,basis
from traxis.spectral_partial import TensorReference
from traxis.spectral_mass_remedies import family
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.quadratic_piezoelectric import electrical_reduction
from traxis.pzt_receiver import DiskGeometry
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Material


def relative(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-300))


def analytic_trace(lam,Phi,Kfc,Mfc,shape,gfree,gfixed,C,f,t):
    omega=np.sqrt(lam);T=5/f;carrier=2*np.pi*f;side=carrier/5
    nu=carrier+side*np.arange(-2,3);coeff=np.array([1/16,-1/4,3/8,-1/4,1/16])
    F=np.stack([Phi.T@((-Kfc+v*v*Mfc)@shape)*c for v,c in zip(nu,coeff)],axis=1)
    denominator=lam[:,None]-nu[None,:]**2
    if np.min(abs(denominator)/np.maximum(lam[:,None],nu[None,:]**2))<1e-8:raise ArithmeticError('Use analytic resonant limit for this component')
    R=F/denominator[:,:,None];probe=(gfree@Phi)/C
    Rv=R*probe[:,None,None];a=Rv.sum(axis=1);b=(Rv*(nu[None,:,None]/omega[:,None,None])).sum(axis=1)
    harmonic=Rv.sum(axis=0)+coeff[:,None]*(gfixed@shape/C)[None,:]
    cT=np.cos(omega*T);sT=np.sin(omega*T)
    qT=np.real((R*(np.exp(1j*nu*T)[None,:,None]-cT[:,None,None]-1j*(nu[None,:,None]/omega[:,None,None])*sT[:,None,None])).sum(axis=1))
    vT=np.real((R*(1j*nu[None,:,None]*np.exp(1j*nu*T)[None,:,None]+omega[:,None,None]*sT[:,None,None]-1j*nu[None,:,None]*cT[:,None,None])).sum(axis=1))
    out=np.empty((len(t),shape.shape[1]))
    for start in range(0,len(t),256):
        time=t[start:start+256];inside=time<=T;block=np.empty((len(time),shape.shape[1]))
        x=time[inside]
        block[inside]=np.real(np.exp(1j*x[:,None]*nu[None,:])@harmonic)-np.cos(x[:,None]*omega)@a.real+np.sin(x[:,None]*omega)@b.imag
        x=time[~inside]-T
        block[~inside]=np.cos(x[:,None]*omega)@(qT*probe[:,None])+np.sin(x[:,None]*omega)@(vT/omega[:,None]*probe[:,None])
        out[start:start+len(time)]=block
    def displacement(time):
        if time<=T:
            phase=np.exp(1j*nu*time)
            q=np.real((R*(phase[None,:,None]-np.cos(omega*time)[:,None,None]-1j*(nu[None,:,None]/omega[:,None,None])*np.sin(omega*time)[:,None,None])).sum(axis=1))
            prescribed=np.real(shape*(coeff@phase))
        else:
            x=time-T;q=qT*np.cos(omega*x)[:,None]+vT/omega[:,None]*np.sin(omega*x)[:,None];prescribed=np.zeros_like(shape.real)
        return Phi@q,prescribed
    energy=.5*np.sum(vT*vT+lam[:,None]*qT*qT,axis=0);drift=np.zeros(shape.shape[1])
    for tau in np.linspace(0,T,17):
        qt=qT*np.cos(omega*tau)[:,None]+vT/omega[:,None]*np.sin(omega*tau)[:,None]
        vt=vT*np.cos(omega*tau)[:,None]-omega[:,None]*qT*np.sin(omega*tau)[:,None]
        et=.5*np.sum(vt*vt+lam[:,None]*qt*qt,axis=0)
        drift=np.maximum(drift,abs(et-energy)/np.maximum(energy,1e-300))
    displacement.tail_energy_j=energy;displacement.tail_energy_relative_drift=drift
    return out,displacement


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if psutil.virtual_memory().available<2*2**30:raise MemoryError('Need 2 GiB component headroom')
    root=Path(__file__).resolve().parents[1];mat=PiezoMaterial.from_profile(read_profile(root/'configs/pzt/nce51-noliac-ver1404.json'))
    mesh=disk_mesh(DiskGeometry((.02,.02),.005,.0005,'top',1),side_cells=4,radial_cells=2,layers=1)
    a=assemble(mesh,mat,quadrature_order=6,max_workspace_mib=512);n=len(mesh.points_m);tensor=TensorReference(mesh,mat)
    choices,_=family(SimpleNamespace(mesh=mesh,n=n,scalar_mass=a.mass[:n,:n],tensor=tensor))
    B,D,lower,upper=electrical_reduction(a,mesh.points_m);lu=splu(D.tocsc())
    effective=a.stiffness.toarray()+B@lu.solve(B.T.toarray())
    fixed=np.concatenate([lower+c*n for c in range(3)]);free=np.setdiff1d(np.arange(3*n),fixed)
    K=effective[np.ix_(free,free)];Kfc=effective[np.ix_(free,fixed)]
    inside=np.setdiff1d(np.arange(n),np.r_[lower,upper]);psi=np.zeros(n);psi[upper]=1.
    psi[inside]=-splu(a.dielectric[inside][:,inside].tocsc()).solve(a.dielectric[inside]@psi)
    g=a.coupling@psi;C=float(psi@a.dielectric@psi)
    _,gradref,_=basis(2,6);grad=tensor.inverse.reshape(-1,216,3,3)@gradref
    ep=np.einsum('eqij,ej->eqi',grad,psi[mesh.hexahedra]);stress=ep@mat.stress_charge[1];mapping=np.array([[0,5,4],[5,1,3],[4,3,2]])
    ge=np.einsum('eqci,eqij,eq->ecj',stress[:,:,mapping],grad,tensor.weight.reshape(-1,216),optimize=True)
    rows=[];baseline={};meta=[];traces={}
    selected=['consistent','gll','xy_gll_z_consistent','xy_consistent_z_gll','xy_quarter_consistent_z_consistent','xy_half_consistent_z_consistent']
    for label in selected:
        tick=time.perf_counter();choice=choices[label];mass=sparse.block_diag([choice.matrix]*3,format='csr')
        M=mass[free][:,free].toarray();Mfc=mass[free][:,fixed].toarray();lam,Phi=eigh(K,M,check_finite=False)
        residual=max(relative(K@Phi[:,i],lam[i]*(M@Phi[:,i])) for i in (0,len(lam)//2,len(lam)-1))
        if lam[0]<=0 or residual>1e-8:raise ArithmeticError((label,residual))
        fmax=float(np.sqrt(lam[-1])/(2*np.pi))
        if label=='consistent':reference_fmax=fmax;reference_modes=(lam,Phi,M)
        l0,v0,m0=reference_modes
        # Small component clamped resonance MAC, not nominal free-disk modes.
        indices=np.arange(min(8,len(lam)));mac=abs(v0[:,indices].T@m0@Phi)**2/np.maximum(np.einsum('ij,ij->j',Phi,m0@Phi),1e-300)[None,:]
        matched=[dict(reference_hz=float(np.sqrt(l0[i])/(2*np.pi)),candidate_hz=float(np.sqrt(lam[np.argmax(mac[j])])/(2*np.pi)),mac=float(np.max(mac[j]))) for j,i in enumerate(indices)]
        for f in range(50000,300001,50000):
            T=5/f;count=max(4097,int(np.ceil(1.6*T*reference_fmax*12))+1)
            if count>160000:raise MemoryError('Analytic sample count exceeds small-test budget')
            t=np.linspace(0,1.6*T,count);shapes=[]
            for mode in ('S0','A0'):
                profile=fundamental_profile(f,.001,mode,Material());motion=profile.fields(np.array([.0005]))[0][:,0]
                shapes.append((1e-9*motion[:,None]*np.exp(1j*profile.wavenumber_rad_m*mesh.points_m[lower,0])).ravel())
            shape=np.column_stack(shapes);v,displacement=analytic_trace(lam,Phi,Kfc,Mfc,shape,g[free],g[fixed],C,f,t)
            if label=='consistent':baseline[f]=(t,v)
            ref=baseline[f][1];pulse=t<=T;tail=~pulse
            for j,mode in enumerate(('S0','A0')):
                peak_index=int(np.argmax(abs(ref[:,j])));peak_time=t[peak_index]
                uf,uc=displacement(peak_time);u=np.empty(3*n);u[free]=uf[:,j];u[fixed]=uc[:,j]
                qe=np.einsum('ecj,ecj->e',ge,u.reshape(3,n)[:,mesh.hexahedra].transpose(1,0,2));q=float(g@u)
                reconstruction=abs(q/C-v[peak_index,j])/max(abs(q/C),1e-300)
                if reconstruction>1e-9:raise ArithmeticError(('modal observation mismatch',label,reconstruction))
                source_band=np.exp(-2j*np.pi*f*t[pulse]);phase_ref=np.sum(ref[pulse,j]*source_band);phase=np.sum(v[pulse,j]*source_band)
                row=dict(variant=label,frequency_hz=f,mode=mode,samples=count,dt_s=float(t[1]-t[0]),
                    raw_l2_error_percent=100*relative(v[:,j],ref[:,j]),pulse_l2_error_percent=100*relative(v[pulse,j],ref[pulse,j]),
                    tail_l2_error_percent=100*relative(v[tail,j],ref[tail,j]),tail_reference_energy_fraction=float(np.linalg.norm(ref[tail,j])**2/np.linalg.norm(ref[:,j])**2),
                    envelope_l2_error_percent=100*relative(abs(hilbert(v[:,j])),abs(hilbert(ref[:,j]))),
                    absolute_rms_error_v=float(np.sqrt(np.mean((v[:,j]-ref[:,j])**2))),
                    reference_peak_v=float(np.max(abs(ref[:,j]))),peak_amplitude_error_percent=float(100*(np.max(abs(v[:,j]))/np.max(abs(ref[:,j]))-1)),
                    carrier_phase_difference_deg=float(np.angle(phase/phase_ref,deg=True)),
                    analytic_free_tail_energy_j=float(displacement.tail_energy_j[j]),
                    analytic_free_tail_energy_relative_drift=float(displacement.tail_energy_relative_drift[j]),
                    pearson=float(np.corrcoef(v[:,j],ref[:,j])[0,1]),cancellation_at_reference_peak_percent=float(100*(1-abs(q)/sum(abs(qe)))),
                    charge_reconstruction_relative=abs(qe.sum()-q)/max(abs(q),1e-300))
                # Integral metric on half the sample grid detects sensitivity
                # to sample density; no interpolation/time shift or truncation.
                row['half_grid_raw_l2_error_percent']=100*relative(v[::2,j],ref[::2,j]);rows.append(row)
            traces[f'{label}_{f}_v']=v;traces[f't_{f}']=t
        meta.append(dict(variant=label,residual=residual,max_mode_frequency_hz=fmax,ordinary_central_difference_limit_s=float(2/np.sqrt(lam[-1])),
            first_modes=matched,seconds=time.perf_counter()-tick))
        print('temporal',label,max(r['raw_l2_error_percent'] for r in rows if r['variant']==label),flush=True)
        (out/'temporal.json').write_text(json.dumps(dict(rows=rows,metadata=meta,body_nodes=n,free_mechanical_dofs=len(free),
            scope='isolated 2-ring/16-sided Q2 receiver, all modes retained; not nominal mesh or a plate',full_plate_simulations=0),indent=2))
        np.savez_compressed(out/'temporal-waveforms.npz',**traces)
if __name__=='__main__':main()
