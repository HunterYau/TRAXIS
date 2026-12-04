"""Sufficient consistent-mass CFL bound for the frozen curved Q2 component.

Only stability verification changes. No bound is used as a simulated mass,
stiffness or constitutive approximation. Arbitrary linear ties are supported.
"""
import time
import numpy as np
from scipy.linalg import eigvalsh
from .recess_hex import lagrange_values
from .defect_component_optimized import isotropic_tensor


def reference_gradient_limit(quadrature=6):
    x,w=np.polynomial.legendre.leggauss(quadrature);n,d=lagrange_values(2,x)
    mass=n.T@(w[:,None]*n);stiffness=d.T@(w[:,None]*d)
    return float(3*eigvalsh(stiffness,mass)[-1])*(1+1e-10)


def geometry_energy_bound(points,elements,C,density,quadrature=6,batch=32):
    x,_=np.polynomial.legendre.leggauss(quadrature);n,d=lagrange_values(2,x)
    grad=np.stack([np.einsum('ai,bj,ck->abcijk',d,n,n),np.einsum('ai,bj,ck->abcijk',n,d,n),
                   np.einsum('ai,bj,ck->abcijk',n,n,d)],axis=3).reshape(-1,3,27)
    cmax=float(np.linalg.eigvalsh(C)[-1])*(1+1e-10);ref=reference_gradient_limit(quadrature)
    maximum=0.;min_det=float('inf');max_ratio=0.;min_singular=float('inf')
    for first in range(0,len(elements),batch):
        ids=elements[first:first+batch]
        J=np.einsum('qai,eij->eqaj',grad,points[ids]);det=np.linalg.det(J)
        s=np.linalg.svd(J,compute_uv=False)[...,-1]
        if det.min()<=0 or s.min()<=0:raise ArithmeticError('Invalid quadrature geometry for stability proof')
        ratio=det.max(axis=1)/det.min(axis=1)
        lam=2*cmax/density*ref*ratio/(s.min(axis=1)**2)
        maximum=max(maximum,float(lam.max()));min_det=min(min_det,float(det.min()))
        max_ratio=max(max_ratio,float(ratio.max()));min_singular=min(min_singular,float(s.min()))
    return dict(lambda_upper_s2=maximum,min_sampled_detJ=min_det,max_detJ_ratio=max_ratio,
                min_sampled_singular_J=min_singular,reference_gradient_eigenvalue_upper=ref,
                engineering_strain_norm_factor=2.,elastic_eigenvalue_upper_pa=cmax)


def frozen_stability(model):
    tick=time.perf_counter();c,e,eps=model.pzt_material.stress_charge
    cD=c+e.T@np.linalg.solve(eps,e)
    host=geometry_energy_bound(model.host.points_m,model.host.hexahedra,isotropic_tensor(model.host_material),
                               model.host_material.density_kg_m3,model.host_tensor.quadrature)
    pzt=geometry_energy_bound(model.body.points_m,model.body.hexahedra,cD,model.pzt_material.density_kg_m3,
                              model.body_tensor.quadrature)
    upper=max(host['lambda_upper_s2'],pzt['lambda_upper_s2'])*(1+1e-10)
    return dict(lambda_upper_s2=upper,uniform_LF2_sufficient_cutoff_s=2/np.sqrt(upper),
        host=host,pzt=pzt,seconds=time.perf_counter()-tick,
        proof='K_e <= 2 lambda_max(cD) detJmax ||J^-1||max^2 Kref; M_e >= rho detJmin Mref; assemble by original maps',
        mappings='Any unchanged linear mechanical contact constraints, not only signed unit maps',
        reduction='Full-rank Galerkin congruence cannot increase the maximum generalized eigenvalue',
        cap='Original constrained electrical Schur is bounded by pointwise cD energy',
        mass_used_for_simulation='Original full consistent mass; bound only',
        theoretical_cutoff='H^2 lambda < 4 for unchanged uniform LF2',
        maximum_step_claimed=False,precision='FP64')
