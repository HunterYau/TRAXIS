"""Causal state realization of a local PZT dynamic Schur complement.

Every interior coordinate of the supplied basis is retained. Fixed-interface
diagonalization is orthogonal in its identity modal mass; no damping, poles,
residues, interface forces or charge terms are fitted. Original CMS is retained.
"""
import time
from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import LinearOperator


class CausalPZTPort:
    def __init__(self,k,g,cap,contact_dofs,*,surface_mass=None):
        tick=time.perf_counter();k=np.asarray(k);self.nb=contact_dofs;self.cap=cap
        if k.dtype!=np.float64 or k.shape[0]>2200 or k.shape[0]!=k.shape[1]:raise ValueError('Bounded FP64 PZT block required')
        if np.linalg.norm(k-k.T)>2e-12*np.linalg.norm(k):raise ValueError('Symmetric reciprocal port required')
        self.lam,self.phi=eigh(k[self.nb:,self.nb:]);self.nr=len(self.lam)
        if self.lam.min()<=0:raise ValueError('Positive fixed-interface spectrum required')
        self.kbb=k[:self.nb,:self.nb].copy();self.c=k[:self.nb,self.nb:]@self.phi
        self.surface_mass=np.zeros((self.nb,self.nb)) if surface_mass is None else np.asarray(surface_mass)
        if self.surface_mass.shape!=(self.nb,self.nb):raise ValueError('Physical contact mass Schur has the wrong shape')
        self.g=np.r_[g[:self.nb],self.phi.T@g[self.nb:]]
        self.report=dict(preprocessing_s=time.perf_counter()-tick,all_supplied_internal_modes_retained=True,
            state_dimension=self.nr,contact_dofs=self.nb,causal=True,history_truncated=False,
            stiffness_storage_bytes=self.kbb.nbytes+self.c.nbytes+self.lam.nbytes,
            original_stiffness_bytes=k.nbytes,fp64=True)

    def force(self,ub,eta):
        return self.kbb@ub+self.c@eta,self.c.T@ub+self.lam.reshape((-1,)+(1,)*(eta.ndim-1))*eta

    def central_step(self,old,eta,ub,dt,force=None):
        """Exact original central-difference recurrence, with current interface."""
        return 2*eta-old-dt*dt*(self.lam*eta+self.c.T@ub)+(0. if force is None else dt*dt*force)

    def dynamic_schur(self,frequency):
        den=self.lam-(2*np.pi*frequency)**2
        if min(abs(den)/self.lam)<1e-10:raise ArithmeticError('Frequency is on a retained internal pole')
        return self.kbb-(2*np.pi*frequency)**2*self.surface_mass-(self.c/den[None,:])@self.c.T

    def frequency_voltage_row(self,frequency):
        den=self.lam-(2*np.pi*frequency)**2
        if min(abs(den)/self.lam)<1e-10:raise ArithmeticError('Frequency is on a retained internal pole')
        return (self.g[:self.nb]-(self.g[self.nb:]/den)@self.c.T)/self.cap


class CausalCondensedComponent:
    """Same coupled CMS ODE, optimized local dynamic realization; no new model."""
    def __init__(self,reference):
        tick=time.perf_counter();self.reference=reference;self.n=reference.n;self.host_dofs=reference.host_dofs
        self.port=CausalPZTPort(reference.basis.open_k,reference.basis.g,reference.basis.cap,reference.basis.nb,surface_mass=reference.basis.surface_mass)
        self.mass=reference.mass;self.hk=reference.hk;self.hm=reference.hm;self.contact=reference.contact
        # Keep the exact coordinate product factored. Explicitly forming
        # R_original @ Phi costs billions of scalar operations on the frozen
        # fine body but is unnecessary for stepping, loads or voltage.
        def rotate(x,transpose=False):
            phi=self.port.phi.T if transpose else self.port.phi
            return np.concatenate([x[:self.host_dofs],phi@x[self.host_dofs:]])
        self.coordinate_rotation=rotate
        def forward(x):return reference.r@rotate(x)
        def adjoint(x):return rotate(reference.r.T@x,True)
        self.r=LinearOperator((reference.r.shape[0],self.n),matvec=forward,matmat=forward,rmatvec=adjoint,rmatmat=adjoint,dtype=float)
        self.g=np.r_[np.asarray(self.contact.T@self.port.g[:self.port.nb]),self.port.g[self.port.nb:]]
        self.cap=reference.basis.cap;self.report=dict(reference.report,dynamic_port=self.port.report,
            preprocessing_s=reference.report['preprocessing_s']+time.perf_counter()-tick,
            approximation_added_by_condensation=False,full_modal_history=True,physical_projection='Exact factored product, materialized only on request')
        self.basis=SimpleNamespace(nr=self.port.nr)

    def stiffness(self,x):
        nh=self.host_dofs;ub=self.contact@x[:nh];fb,fi=self.port.force(ub,x[nh:])
        return np.concatenate([self.hk@x[:nh]+self.contact.T@fb,fi])

    def action(self,x):return self.mass.solve(self.stiffness(x))

    def fused_lf2(self,previous,current,H,ratio,load,source,time_s):
        """Published LF2 auxiliary substeps fused only in the closed modal region.

        P selects all identity-mass internal modal coordinates. Every host
        reaction is accumulated with its exact triangular substep weight.
        Host force is solved ONCE after accumulation; no boundary is frozen.
        Input load is acceleration, as in the existing lf2_step routine.
        """
        from .local_time import lf2_step
        if type(ratio) is not int or not 1<=ratio<=16 or not np.isfinite(H) or H<=0:raise ValueError('Existing LF2 ratio/step limits')
        nh=self.host_dofs;p=self.port
        if ratio!=1 and np.any(np.asarray(load)[:nh]!=0):raise ValueError('This fused LTS adapter preserves the fine-only source contract')
        ub=self.contact@current[:nh];wm=-p.c.T@ub;h=H/ratio
        old=2*current[nh:];v=old+h*h*(wm+load[nh:]*source(time_s)-p.lam*current[nh:])
        weighted=ratio*current[nh:]
        for j in range(1,ratio):
            weighted=weighted+(ratio-j)*v
            newer=2*v-old+h*h*(2*wm+load[nh:]*(source(time_s+j*h)+source(time_s-j*h))-p.lam*v)
            old,v=v,newer
        physical=H*H*(self.hk@current[:nh]+self.contact.T@(p.kbb@ub))+h*h*(self.contact.T@(p.c@weighted))
        result=np.empty_like(current);rhs=np.r_[physical,np.zeros(p.nr)]
        result[:nh]=2*current[:nh]-previous[:nh]-self.mass.solve(rhs)[:nh]
        if ratio==1:result[:nh]+=H*H*load[:nh]*source(time_s)
        result[nh:]=v-previous[nh:]
        return result

    def matrices(self):
        nh=self.host_dofs;p=self.port
        upper=self.hk+self.contact.T@sparse.csr_matrix(p.kbb)@self.contact
        cross=self.contact.T@sparse.csr_matrix(p.c)
        k=sparse.bmat([[upper,cross],[cross.T,sparse.diags(p.lam)]],format='csc')
        mass=self.reference.matrices()[1]  # unchanged block-diagonal mass
        return k,mass
