"""Evanescent (non-propagating) Lamb decay lengths for near-field exclusion.

Opt-in modal diagnostics only; never imported by solver or convergence code.

The consistent-Galerkin SAFE stiffness for a Fourier in-plane factor
exp(i k x) is exactly quadratic in k: K(k) = K0 + k K1 + k^2 K2. At a fixed
real omega the quadratic eigenproblem (K0 - omega^2 M + k K1 + k^2 K2) v = 0
returns propagating (real k) AND evanescent/complex branches. The smallest
nonzero |Im k| sets the slowest-decaying near field e^{-|Im k| d}.

Complex roots are independently checked against the analytical
Rayleigh-Lamb symmetric/antisymmetric determinants (no SAFE ingredients).
The margin rule d = ln(1/epsilon)/min|Im k| is a declared engineering
criterion: it bounds the evanescent amplitude ratio relative to its value at
the scatterer edge, NOT the absolute near-field amplitude (unknown a priori).
"""
from functools import lru_cache
import numpy as np
from scipy.linalg import eig
from .config import Material


def _quadratic_safe(thickness,material,order,layers):
    from .spatial_dispersion_reference import line_forms,fourier_line,pencil
    z=line_forms(order,tuple(np.linspace(0,thickness,layers+1)))
    def stiffness(k):return pencil([fourier_line(k),fourier_line(0.),z],material)
    K0,M,_,_=stiffness(0.);Kp,_,_,_=stiffness(1.);Km,_,_,_=stiffness(-1.)
    K2=(Kp+Km)/2-K0;K1=(Kp-Km)/2
    # Exactness of the quadratic decomposition is verified, not assumed.
    K3,_,_,_=stiffness(2.7);check=np.linalg.norm(K0+2.7*K1+2.7**2*K2-K3)/np.linalg.norm(K3)
    if check>1e-12:raise ArithmeticError('SAFE stiffness is not exactly quadratic in k')
    return K0,K1,K2,M,float(check)


def rayleigh_lamb_residual(k,f,thickness,material=Material()):
    """Relative residual of the better-satisfied analytical determinant.

    Symmetric:  (q^2-k^2)^2 cos(ph) sin(qh) + 4 k^2 p q sin(ph) cos(qh)
    Antisymm.:  (q^2-k^2)^2 sin(ph) cos(qh) + 4 k^2 p q cos(ph) sin(qh)
    with p^2=w^2/cL^2-k^2, q^2=w^2/cT^2-k^2, h=thickness/2. Both forms are
    even in p and q, so the square-root branch does not matter.
    """
    cl,ct=material.bulk_speeds_m_s;w=2*np.pi*f;h=thickness/2;k=complex(k)
    p=np.sqrt(w*w/cl**2-k*k+0j);q=np.sqrt(w*w/ct**2-k*k+0j);a=(q*q-k*k)**2;b=4*k*k*p*q
    out=[]
    for first,second in ((np.cos(p*h)*np.sin(q*h),np.sin(p*h)*np.cos(q*h)),(np.sin(p*h)*np.cos(q*h),np.cos(p*h)*np.sin(q*h))):
        scale=abs(a*first)+abs(b*second)
        out.append(abs(a*first+b*second)/max(scale,1e-300))
    return float(min(out)),('symmetric','antisymmetric')[int(np.argmin(out))]


@lru_cache(maxsize=256)
def lamb_wavenumbers(f,thickness=.003175,material=Material(),order=5,layers=6):
    """All SAFE Lamb (sagittal + SH) roots at real frequency f, sorted by |Im k|."""
    if not (1e3<=f<=2e6) or not (2e-4<=thickness<=.05):raise ValueError('Component-sized frequency/thickness required')
    K0,K1,K2,M,check=_quadratic_safe(thickness,material,order,layers);n=len(M);w=2*np.pi*f
    # Nondimensionalize k = kappa/thickness and normalize: raw ||K0||/||K2||
    # spans ~1e9, which silently loses roots in an unscaled companion form.
    s=1/thickness;A0=K0-w*w*M;A1=K1*s;A2=K2*s*s;scale=max(np.linalg.norm(A0),np.linalg.norm(A1),np.linalg.norm(A2));A0,A1,A2=A0/scale,A1/scale,A2/scale
    A=np.block([[np.zeros((n,n)),np.eye(n)],[-A0,-A1]]);B=np.block([[np.eye(n),np.zeros((n,n))],[np.zeros((n,n)),A2]])
    values=eig(A,B,right=False,check_finite=True);values=values[np.isfinite(values)]*s
    # Only physically meaningful low-order roots: discretization-spurious roots
    # at |k| >> elements' resolution are discarded explicitly and counted.
    limit=.25*np.pi*order*layers/thickness;kept=values[abs(values)<limit]
    return dict(roots=kept[np.argsort(abs(kept.imag))],discarded_high_wavenumber_roots=int(len(values)-len(kept)),resolution_limit_rad_m=float(limit),quadratic_check=check,dofs=n)


def slowest_evanescent(f,thickness=.003175,material=Material(),*,order=5,layers=6,propagating_tolerance=1e-6,verify=True):
    """Least-attenuated non-propagating root (smallest |Im k| above tolerance)."""
    roots=lamb_wavenumbers(float(f),float(thickness),material,order,layers)['roots'];scale=2*np.pi*f/material.bulk_speeds_m_s[1]
    propagating=roots[abs(roots.imag)<=propagating_tolerance*scale];evanescent=roots[abs(roots.imag)>propagating_tolerance*scale]
    if not len(evanescent):raise ArithmeticError('No evanescent root found')
    j=int(np.argmin(abs(evanescent.imag)));k=complex(evanescent[j]);result=dict(frequency_hz=float(f),thickness_m=float(thickness),k_complex_rad_m=[k.real,k.imag],
        decay_rate_np_m=float(abs(k.imag)),decay_length_m=float(1/abs(k.imag)),propagating_k_rad_m=sorted(set(np.round(abs(propagating.real),6).tolist())),order=order,layers=layers)
    if verify:
        residual,family=rayleigh_lamb_residual(k,f,thickness,material)
        # SH evanescent roots satisfy q h = n pi/2, not the sagittal determinant.
        ct=material.bulk_speeds_m_s[1];qd=np.sqrt((2*np.pi*f/ct)**2-k*k+0j)*thickness
        result.update(rayleigh_lamb_relative_residual=residual,rayleigh_lamb_family=family,sh_relative_residual=float(abs(np.sin(qd))/(abs(np.sin(qd))+abs(np.cos(qd)))))
    return result


def exclusion_margin(frequencies,thicknesses=(.003175,),material=Material(),*,epsilon=1e-3,**kwargs):
    """Conservative margin: worst (slowest) decay over the band and thicknesses."""
    rows=[slowest_evanescent(float(f),float(h),material,**kwargs) for f in frequencies for h in thicknesses];worst=min(rows,key=lambda r:r['decay_rate_np_m'])
    return dict(margin_m=float(np.log(1/epsilon)/worst['decay_rate_np_m']),epsilon=epsilon,worst=worst,rows=rows,
        criterion='Evanescent amplitude reduced to epsilon of its scatterer-edge value at the slowest decay in the band; absolute near-field strength is not bounded by this rule')
