"""Independent bounded thickness/PZT-implicit regularization experiment.

Mbar=M+H^2 Kfast/4, Mbar*delta2(u)=-H^2 K u+H^2 f. The exact
consistent M and physical K are retained. This is a second-order time method,
not the unavailable full algorithm of Methenni et al. nme.7393. No mass lumping.
"""
import time
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor,cho_solve,eigh
from .defect_component_optimized import isotropic_tensor

def thickness_and_body(plate):
    host=plate.host_tensor;H=sparse.csr_matrix((3*host.n,3*host.n));C=isotropic_tensor(plate.host_material)
    for r in host.regions:
        blocks=r.constitutive_blocks(C,np.zeros((3,6)),np.zeros((3,3)))['stiffness'];a=sparse.kron(blocks[3],r.line[3]).tocoo();ids=np.concatenate([r.grid+j*host.n for j in range(3)]).ravel();H+=sparse.coo_matrix((a.data,(ids[a.row],ids[a.col])),shape=H.shape).tocsr()
    out=plate.hmap.T@H@plate.hmap;body=plate.body_tensor.assemble(*plate.pzt_material.stress_charge,plate.pzt_material.density_kg_m3)
    for t in plate.maps:out+=t.T@body.stiffness@t
    electrical=plate.stiffness(np.eye(plate.n))-plate.k.toarray()
    return out.toarray()+electrical

class ThicknessPZTImplicit:
    def __init__(self,M,K,fast,H):
        if len(M)>1800 or H<=0:raise ValueError('Bounded independent component only')
        tick=time.perf_counter();self.M=M;self.K=K;self.fast=fast;self.H=H;self.mass=M+H*H/4*fast;self.factor=cho_factor(self.mass,lower=True);values=eigh((K+K.T)/2,self.mass,eigvals_only=True);self.score=float(H*H*values[-1])
        if values[0]<=0 or self.score>=4:raise ArithmeticError('Complete coupled IMEX pencil outside theoretical stable interval')
        self.report=dict(n=len(M),H_s=H,score=self.score,threshold=4.,setup_s=time.perf_counter()-tick,full_consistent_mass=True,physical_stiffness_unchanged=True,FP64=True,second_order=True,factor_bytes=self.mass.nbytes)
    def solve(self,f):return cho_solve(self.factor,f)
    def step(self,old,u,force):return 2*u-old+self.H*self.H*self.solve(force-self.K@u)
    def energy(self,old,u):
        v=(u-old)/self.H
        return float(.5*v@self.mass@v+.5*old@self.K@u)

def regular_implicit_tensor(axes,material,H,component):
    """Exact separable BULK inverse; coupled patch exceptions remain separate."""
    from .defect_capacitance_mass import TensorReference
    from .defect_extruded_optimization import _line_forms
    from scipy.linalg import cho_factor,cho_solve
    if component not in (0,1,2) or H<=0:raise ValueError('Positive step and Cartesian component')
    ref=TensorReference(axes,material.density_kg_m3);lam,mu=material.lame;Z=_line_forms(axes[2],6);a=lam+2*mu if component==2 else mu
    ref.mass[2]=Z[0]+H*H*a/(4*material.density_kg_m3)*Z[3];ref.factors[2]=cho_factor(ref.mass[2],lower=True)
    # Exact all-mode fast diagonalization of the shifted thickness family.
    # This is not a reduced thickness model: every generalized eigenvector stays.
    values,V=eigh(Z[3],Z[0]);ref.inverses[2]=(V/(1+H*H*a/(4*material.density_kg_m3)*values))@V.T;ref.fast_diagonalization=dict(all_modes_retained=len(values),minimum_shifted_eigenvalue=float(np.min(1+H*H*a/(4*material.density_kg_m3)*values)));return ref

class BoundedImplicitGPU:
    """Persistent native GPU benchmark for <=1800-DOF independent models only."""
    def __init__(self,M,K,fast,H,*,method='imex'):
        import cupy as cp
        from .defect_accelerated_gpu import SparseAction
        from .defect_native_dgemm import NativeDgemm
        if len(M)>1800 or method not in ('imex','fourth'):raise ValueError('Component-only implicit benchmark')
        self.cp=cp;self.n=len(M);self.H=H;self.method=method;self.closed=False;self.mass=M+H*H/4*fast if method=='imex' else M;self.K=K;self.inverse=cp.asarray(cho_solve(cho_factor(self.mass,lower=True),np.eye(self.n)),order='F');self.mechanical=SparseAction(sparse.csr_matrix(K));self.force=cp.empty((self.n,1),dtype=cp.float64,order='F');self.a=cp.empty_like(self.force);self.b=cp.empty_like(self.force);self.plan=NativeDgemm(self.inverse,self.force,self.a);self.second=NativeDgemm(self.inverse,self.force,self.b);self.update=cp.ElementwiseKernel('float64 old,float64 u,float64 a,float64 b,float64 H2,float64 H4','float64 y','y=(u+u-old)-H2*a+H4*b;','bounded_imex_fourth64')
    def apply(self,old,u,out):
        self.mechanical.apply(u,self.force);self.plan.solve()
        if self.method=='fourth':self.mechanical.apply(self.a,self.force);self.second.solve()
        else:self.b.fill(0.)
        self.update(old,u,self.a,self.b,self.H*self.H,self.H**4/12 if self.method=='fourth' else 0.,out)
    def bind_stream(self,s):self.plan.bind_stream(s);self.second.bind_stream(s)
    def close(self):
        if not self.closed:self.plan.close();self.second.close();self.mechanical.close();self.closed=True
