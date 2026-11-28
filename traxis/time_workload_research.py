"""Separate bounded time-integration research; no production executor edits.

Directional regularization is an independently derived conservative prototype,
not a claimed reproduction of the inaccessible full nme.7393 algorithm.
"""
import numpy as np
from scipy.linalg import cho_factor,cho_solve,eigh
from traxis.directional_spectral_research import thickness_pencil,thickness_rule
from traxis.lamb_profiles import fundamental_profile
from traxis.config import Material
from scipy.signal import fftconvolve


def fourth_order_step(previous,current,H,action,force,force_second):
    """Taylor/modified-equation order four for sufficiently smooth forcing."""
    if not np.isfinite(H) or H<=0 or current.size>2000:raise ValueError('Positive step and small component only')
    if any(x.dtype!=np.dtype('float64') or x.shape!=current.shape for x in (previous,current,force,force_second)):
        raise TypeError('Matching FP64 state and force arrays required')
    residual=force-action(current)
    return 2*current-previous+H*H*residual+H**4/12*(force_second-action(residual))


def auxiliary_adjoint_probes(K,M,probes):
    """A=M^-1 K, so A^T P=K M^-1 P, not M^-1 K P.

    Bounded dense component helper. A production realization can use one exact
    inverse-mass and stiffness action per probe; no preliminary simulation.
    """
    if K.shape!=M.shape or K.shape[0]>1200:raise ValueError('Small matching component matrices required')
    if np.linalg.norm(K-K.T)>1e-12*np.linalg.norm(K) or np.linalg.norm(M-M.T)>1e-12*np.linalg.norm(M):
        raise ValueError('Symmetric physical stiffness and mass required')
    return K@cho_solve(cho_factor(M,lower=True),probes)


def reconstruct_fourth_order(kernel,auxiliary_kernel,source,source_second,H):
    """One discrete Green kernel with an extra A^T-probe trace per channel.

    G_n is the recurrence response to unscaled load at step zero, G_0=0.
    G_n is a polynomial in A, hence G_n A=A G_n. This reconstructs the
    specified zero-prehistory discrete forcing without a second propagation.
    Physical startup/forcing regularity must be handled consistently.
    """
    v=np.asarray(kernel);w=np.asarray(auxiliary_kernel);s=np.asarray(source);s2=np.asarray(source_second)
    if v.shape!=w.shape or v.ndim not in (1,2) or s.ndim!=1 or s2.shape!=s.shape or len(v)!=len(s) or not np.isfinite(H) or H<=0:
        raise ValueError('Matching real kernel/source arrays and positive H required')
    if any(a.dtype!=np.dtype('float64') or not np.isfinite(a).all() for a in (v,w,s,s2)):raise TypeError('Finite FP64 arrays required')
    if np.any(v[0]!=0) or np.any(w[0]!=0):raise ValueError('Zero initial kernel observation required')
    if v.ndim==2:s=s[:,None];s2=s2[:,None]
    def conv(a,b):return fftconvolve(a,b,axes=0)[:len(v)]
    return H*H*conv(v,s)+H**4/12*(conv(v,s2)-conv(w,s))


def thickness_parts(order,k,thickness=.001,material=Material()):
    K,M,z=thickness_pencil(order,k,thickness,material);nodes,w,D=thickness_rule(order);n=len(nodes)
    S=D.T@(w[:,None]*D)*(2/thickness);lam,mu=material.lame
    Kz=np.zeros_like(K);Kz[:n,:n]=mu*S;Kz[n:,n:]=(lam+2*mu)*S
    Kh=np.zeros_like(K);m=w*thickness/2
    Kh[:n,:n]=np.diag((lam+2*mu)*k*k*m);Kh[n:,n:]=np.diag(mu*k*k*m)
    return K,M,Kz,Kh,z


class DirectionalRegularization:
    """Mbar=M+theta*H^2*Kz, theta>=1/2; thickness-only implicit solve.

    K <= 2(Kh+Kz) yields a sufficient horizontal-only stability condition
    H^2 lambda_max(M^-1 Kh) <= 2 when theta=1/2. Assumes actual SPD M;
    coupled constrained PZT systems need a separate assembled proof/solver.
    """
    def __init__(self,K,M,Kz,H,theta=.5):
        if len(K)>600 or not np.isfinite(H) or H<=0 or not np.isfinite(theta) or theta<.5:raise ValueError('Bounded small directional prototype required')
        self.K=K;self.H=H;self.mass=M+theta*H*H*Kz;self.factor=cho_factor(self.mass,lower=True)
    def step(self,old,u,force):return 2*u-old+self.H**2*cho_solve(self.factor,force-self.K@u)


def thickness_dispersion(order,frequency,mode,H,method,material=Material()):
    wave=fundamental_profile(frequency,.001,mode,material);K,M,Kz,Kh,z=thickness_parts(order,wave.wavenumber_rad_m,material=material)
    profile=wave.fields(z)[0][[0,2]].ravel()
    mass=M if method!='directional_imex' else M+.5*H*H*Kz
    eigen,V=eigh(K,mass);overlap=abs(V.conj().T@M@profile)**2/np.real(np.einsum('ij,ij->j',V.conj(),M@V)*np.vdot(profile,M@profile))
    j=int(np.argmax(overlap));b=H*H*eigen
    if method=='fourth_order':b=b-b*b/12
    elif method not in ('leapfrog','directional_imex'):raise ValueError('Unknown time method')
    stable=bool(b.min()>-1e-10 and b.max()<4-1e-10)
    omega=None if not stable else float(np.arccos(np.clip(1-b[j]/2,-1,1))/H)
    # Check the Cauchy inequality used in the directional CFL derivation.
    gap=eigh(2*(Kh+Kz)-K,eigvals_only=True)[0]
    return dict(frequency_hz=frequency,mode=mode,H_ns=H*1e9,method=method,order_z=order,
        minimum_scaled_eigenvalue=float(b.min()),maximum_scaled_eigenvalue=float(b.max()),stable=stable,
        phase_drift_deg_over_350us=None if omega is None else float((omega-2*np.pi*frequency)*350e-6*180/np.pi),
        frequency_error_percent=None if omega is None else float(100*(omega/(2*np.pi*frequency)-1)),
        sufficient_horizontal_dt_ns=float(np.sqrt(2/eigh(Kh,M,eigvals_only=True)[-1])*1e9),
        cauchy_gap_minimum_relative=float(gap/np.linalg.norm(K)),
        qualification='Uniform traction-free SAFE component; not coupled plate/PZT validation')
