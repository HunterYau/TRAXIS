"""Bounded independent consistent-mass dispersion qualification, not a solver.

Fourier/SAFE and Bloch-periodic tensor Galerkin pencils retain all Cartesian
components. Physical analytic profiles identify modes, including folded bands;
the nearest eigenfrequency is never used as a branch identification rule.
"""
from functools import lru_cache
import math,time
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from .config import Material
from .directional_spectral_research import thickness_rule
from .defect_accuracy import research_lamb_profile
from .dispersion import mode_velocity


def basis(nodes,x):
    nodes=np.asarray(nodes);x=np.asarray(x);w=np.array([1/np.prod(nodes[j]-np.delete(nodes,j)) for j in range(len(nodes))])
    D=np.zeros((len(nodes),len(nodes)))
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i!=j:D[i,j]=w[j]/(w[i]*(nodes[i]-nodes[j]))
        D[i,i]=-D[i].sum()
    N=np.empty((len(x),len(nodes)));G=np.empty_like(N)
    for i,q in enumerate(x):
        diff=q-nodes;hit=np.flatnonzero(abs(diff)<2e-14)
        if len(hit):N[i]=0;N[i,hit[0]]=1;G[i]=D[hit[0]]
        else:
            v=w/diff;N[i]=v/v.sum();G[i]=N[i]*(np.sum(N[i]/diff)-1/diff)
    return N,G


@lru_cache(maxsize=128)
def line_forms(order,knots):
    if type(order) is not int or not 2<=order<=10:raise ValueError('Reference polynomial degree 2..10')
    knots=np.asarray(knots,float)
    if len(knots)<2 or np.any(np.diff(knots)<=0):raise ValueError('Increasing physical layer boundaries')
    nodes=thickness_rule(order)[0];q,w=np.polynomial.legendre.leggauss(order+2);N,G=basis(nodes,q);n=order*(len(knots)-1)+1
    M=np.zeros((n,n));K=np.zeros_like(M);C=np.zeros_like(M);z=np.empty(n)
    for e,(a,b) in enumerate(zip(knots[:-1],knots[1:])):
        ids=np.arange(e*order,(e+1)*order+1);h=(b-a)/2;z[ids]=(a+b)/2+h*nodes
        M[np.ix_(ids,ids)]+=N.T@((w*h)[:,None]*N)
        K[np.ix_(ids,ids)]+=G.T@((w/h)[:,None]*G)
        C[np.ix_(ids,ids)]+=G.T@(w[:,None]*N)
    for a in (M,K,C,z):a.setflags(write=False)
    return M,K,C,z


def bloch_line(order,width,k):
    M,K,C,z=line_forms(order,(0.,float(width)));P=np.eye(order+1,order,dtype=complex);P[-1,0]=np.exp(1j*k*width)
    return P.conj().T@M@P,P.conj().T@K@P,P.conj().T@C@P,z[:-1]


def fourier_line(k):return np.ones((1,1)),np.array([[k*k]]),np.array([[-1j*k]]),np.zeros(1)


def pencil(lines,material):
    shape=tuple(len(v[0]) for v in lines);n=int(np.prod(shape))
    if 3*n>1800:raise MemoryError('Dispersion reference is component-sized only (<=1800 DOFs)')
    def product(a):return np.kron(np.kron(a[0],a[1]),a[2])
    mass=material.density_kg_m3*product([v[0] for v in lines]);gradient={}
    for i in range(3):
        for j in range(3):
            a=[v[0] for v in lines]
            if i==j:a[i]=lines[i][1]
            else:a[i]=lines[i][2];a[j]=lines[j][2].conj().T
            gradient[i,j]=product(a)
    lam,mu=material.lame;lap=sum(gradient[i,i] for i in range(3))
    K=np.block([[lam*gradient[i,j]+mu*gradient[j,i]+(mu*lap if i==j else 0) for j in range(3)] for i in range(3)])
    M=np.kron(np.eye(3),mass)
    symmetry=max(np.linalg.norm(K-K.conj().T)/np.linalg.norm(K),np.linalg.norm(M-M.conj().T)/np.linalg.norm(M))
    if symmetry>2e-12:raise ArithmeticError('Hermitian dispersion pencil violated')
    return (K+K.conj().T)/2,M,shape,symmetry


def target_profile(f,thickness,mode,material,k,angle,lines,reference='analytical'):
    xyz=np.stack(np.meshgrid(*(v[3] for v in lines),indexing='ij'),axis=-1).reshape(-1,3);theta=np.deg2rad(angle)
    rotation=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1]])
    if mode.startswith('SH'):
        u=np.zeros((3,len(xyz)),complex);u[1]=1 if mode=='SH0' else np.cos(np.pi*xyz[:,2]/thickness)
    else:
        if reference=='safe':
            from .safe_fundamental_reference import safe_profile
            profile=safe_profile(f,thickness,mode,material)
        else:profile=research_lamb_profile(f,thickness,mode,material)
        u=profile.fields(xyz[:,2]-thickness/2)[0]
    phase=np.exp(1j*k*(xyz[:,0]*np.cos(theta)+xyz[:,1]*np.sin(theta)))
    return (rotation@u*phase).ravel()


def modal_value(f,mode,*,order_xy=2,widths=(.004,.004),order_z=2,z_knots=(0.,.0015,.003175),angle_deg=0.,material=Material(),k=None,fourier=False,reference='analytical'):
    tick=time.perf_counter();thickness=z_knots[-1]-z_knots[0]
    if z_knots[0]!=0:raise ValueError('Reference thickness starts at zero')
    if mode not in ('S0','A0','SH0','A1','SH1'):raise ValueError('Explicit qualified physical branch required')
    if reference not in ('analytical','safe'):raise ValueError('Explicit independently qualified reference')
    if k is None:
        if mode.startswith('SH'):
            squared=(2*np.pi*f/material.bulk_speeds_m_s[1])**2-(np.pi/thickness)**2*(mode=='SH1')
            if squared<=0:raise ValueError('SH1 is evanescent below its thickness cutoff')
            k=np.sqrt(squared)
        elif reference=='safe':
            from .safe_fundamental_reference import safe_profile
            k=safe_profile(f,thickness,mode,material).wavenumber_rad_m
        else:k=research_lamb_profile(f,thickness,mode,material).wavenumber_rad_m
    theta=np.deg2rad(angle_deg);components=k*np.array([np.cos(theta),np.sin(theta)])
    z=line_forms(order_z,tuple(z_knots))
    # On a grid axis, the constant transverse FE subspace is EXACTLY invariant.
    # Reducing it removes redundant constant-y/x copies, not physical modes.
    lines=[fourier_line(float(v)) if fourier or abs(v)<1e-12 else bloch_line(order_xy,float(width),float(v)) for v,width in zip(components,widths)]+[z]
    K,M,shape,symmetry=pencil(lines,material);profile_vector=target_profile(f,thickness,mode,material,k,angle_deg,lines,reference)
    mass_reference=M@profile_vector;norm=float(np.vdot(profile_vector,mass_reference).real)
    # A strict majority of mass overlap identifies a unique eigenvector even
    # without computing far-away eigenvectors: their TOTAL weight is smaller.
    # Fall back to the full spectrum if that mathematical certificate fails.
    eigen,V=eigh(K,M,check_finite=False,driver='gvx',subset_by_value=((.5*2*np.pi*f)**2,(1.5*2*np.pi*f)**2))
    overlap=abs(V.conj().T@mass_reference)**2/norm
    complete=False
    if overlap.max(initial=0)<=.5:
        eigen,V=eigh(K,M,check_finite=False,driver='gvd');overlap=abs(V.conj().T@mass_reference)**2/norm;complete=True
    j=int(np.argmax(overlap));value=float(eigen[j])
    if value<=0 or not np.isfinite(value):raise ArithmeticError('Nonpositive selected elastic mode')
    r=np.linalg.norm(K@V[:,j]-value*(M@V[:,j]));vnorm=np.linalg.norm(V[:,j])
    action_residual=float(r/(np.linalg.norm(K@V[:,j])+value*np.linalg.norm(M@V[:,j])))
    residual=float(r/((np.linalg.norm(K)+value*np.linalg.norm(M))*vnorm))
    if residual>2e-12 or (abs(overlap.sum()-1)>1e-9 if complete else overlap.sum()>1+1e-9):raise ArithmeticError('Eigenpair backward error or mass completeness failed')
    omega=np.sqrt(value);others=np.delete(overlap,j)
    omitted=max(0.,1-float(overlap.sum()))
    return dict(mode=mode,frequency_hz=float(f),k_rad_m=float(k),numerical_frequency_hz=float(omega/(2*np.pi)),relative_frequency_error=float(omega/(2*np.pi*f)-1),profile_overlap=float(overlap[j]),next_overlap=float(max(others.max(initial=0),omitted)),omitted_profile_weight_bound=omitted,full_spectrum=complete,eigen_residual=residual,eigen_action_residual=action_residual,hermitian_residual=float(symmetry),dofs=len(K),work_array_bytes=K.nbytes+M.nbytes+V.nbytes,component_wall_s=time.perf_counter()-tick,inside_first_cell_BZ=bool(np.max(abs(components)*widths)<np.pi),shape=list(shape),fourier_in_plane=fourier)


def fixed_frequency(f,mode,*,distance_m=.2,**kwargs):
    center=modal_value(f,mode,**kwargs);k0=center['k_rad_m'];evaluations=[center];cache={k0:center}
    def residual(k):
        if float(k) in cache:row=cache[float(k)]
        else:
            row=modal_value(f,mode,k=float(k),**kwargs);evaluations.append(row);cache[float(k)]=row
        if row['profile_overlap']<.5 or row['profile_overlap']-row['next_overlap']<.15:raise ArithmeticError('Physical branch identification is insufficient')
        return row['numerical_frequency_hz']/f-1
    error=center['relative_frequency_error']
    if abs(error)<1e-12:k=k0
    else:
        z=kwargs.get('z_knots',(0.,.0015,.003175));m=kwargs.get('material',Material())
        if mode.startswith('SH'):cg=m.bulk_speeds_m_s[1]**2*k0/(2*np.pi*f)
        elif kwargs.get('reference')=='safe':
            from .safe_fundamental_reference import safe_profile
            df=f*.0005;cg=4*np.pi*df/(safe_profile(f+df,z[-1]-z[0],mode,m).wavenumber_rad_m-safe_profile(f-df,z[-1]-z[0],mode,m).wavenumber_rad_m)
        else:cg=mode_velocity(f,z[-1]-z[0],mode,m).group_m_s
        step=-2*np.pi*f*error/cg
        lo,hi=sorted((k0,k0+1.2*step))
        bracketed=lo>0 and residual(lo)*residual(hi)<0
        if not bracketed:
            for span in (.02,.1,.3,.6):
                lo,hi=k0*(1-span),k0*(1+span)
                if residual(lo)*residual(hi)<0:break
            else:raise ArithmeticError('No unique local physical-frequency bracket')
        k=brentq(residual,lo,hi,xtol=1e-10,rtol=2e-12)
    delta=k-k0;phase=delta*distance_m
    return dict(center,continuum_k_rad_m=k0,numerical_k_rad_m=float(k),delta_k_rad_m=float(delta),phase_error_rad=float(phase),phase_error_deg=float(phase*180/np.pi),unit_phasor_difference_percent=float(200*abs(np.sin(phase/2))),phase_error_bound_percent=float(100*abs(phase)),distance_m=distance_m,minimum_profile_overlap=min(r['profile_overlap'] for r in evaluations),eigenproblem_evaluations=len(evaluations),total_component_s=sum(r['component_wall_s'] for r in evaluations))
