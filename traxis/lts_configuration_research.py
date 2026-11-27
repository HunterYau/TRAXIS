"""Separate bounded component LTS research; production algorithms untouched."""
import math
from functools import lru_cache
import numpy as np
from numpy.polynomial import Chebyshev,Polynomial
from scipy.linalg import cholesky,solve_triangular,eigvalsh,eigh


def assemble_rayleigh_bound(local_uppers):
    """If Ke <= Ue Me, congruence/assembly implies K <= max(Ue) M.

    Includes exact shared-interface mass: do not apply to inconsistent/lumped
    replacement masses unless the individual form inequalities are re-proved.
    """
    upper=np.asarray(local_uppers,dtype=float)
    if upper.size==0 or not np.isfinite(upper).all() or np.any(upper<=0):raise ValueError('Positive finite local bounds required')
    U=float(upper.max())*(1+1e-10)
    return dict(eigenvalue_upper_s2=U,ordinary_lf_dt_s=2/math.sqrt(U),
        qualification='assembled PSD stiffness/SPD mass form bound; not an LTS effective-operator certificate')


def dense_element_upper(A):
    """Complete small symmetric eigendecomposition + reconstruction enclosure.

    Q Lambda Q^T <= lambda_max*(1+||Q^T Q-I||)*I. Add ||A-Q Lambda Q^T||
    and a roundoff cushion. This is not directed-rounding interval arithmetic.
    """
    A=np.asarray(A)
    if A.shape[0]>900 or A.shape[0]!=A.shape[1]:raise MemoryError('Element enclosure only')
    if np.linalg.norm(A-A.T)>1e-12*np.linalg.norm(A):raise ValueError('Symmetric element required')
    A=(A+A.T)/2;values,Q=eigh(A);residual=A-(Q*values)@Q.T
    error=max(np.linalg.norm(residual,ord=np.inf),np.linalg.norm(residual,ord=1))
    orth=np.linalg.norm(Q.T@Q-np.eye(len(A)),ord=np.inf)
    upper=float(values[-1]*(1+orth)+error+1e-10*np.linalg.norm(A,ord=np.inf))
    return dict(upper_s2=upper,largest_eigenvalue_s2=float(values[-1]),reconstruction_bound_s2=float(error),orthogonality_bound=float(orth))


@lru_cache(maxsize=64)
def recurrence_constants(p,nu):
    """Immutable ratios depend on p/nu only, never on frequency or timestep."""
    delta=1+nu/(p*p);T=Chebyshev.basis(p);omega=float(2*T.deriv()(delta)/T(delta))
    beta=tuple(float(Chebyshev.basis(k-1)(delta)/Chebyshev.basis(k+1)(delta)) for k in range(1,p))
    half=tuple(float(Chebyshev.basis(k)(delta)/Chebyshev.basis(k+1)(delta)) for k in range(1,p))
    return delta,omega,beta,half


def stabilized_split_step(previous,current,H,p,action,local_action,force,*,nu=0.):
    """Published LF-LTS(nu), coarse sampled split-LFC forcing, delta form.

    Delta variables eliminate the redundant initial AP action. At nu=0 this
    equals the existing split_lf2_step. One full + (p-1) local actions; p=2
    specializes to the same algebraic polynomial, with separate opt-in nu.
    """
    if not math.isfinite(H) or H<=0 or type(p) is not int or not 1<=p<=16 or not 0<=nu<=.5:
        raise ValueError('Positive H, ratio 1..16, stabilization 0..0.5 required')
    residual=force-action(current)
    if p==1:return 2*current-previous+H*H*residual
    delta,omega,betas,halves=recurrence_constants(p,nu)
    if p==2:
        c=(2*delta*delta-1)/(16*delta*delta)
        return 2*current-previous+H*H*residual-c*H**4*local_action(residual)
    older=current*0.;v=H*H/(omega*delta)*residual
    for k in range(1,p):
        beta=betas[k-1];half=halves[k-1]
        nxt=(1+beta)*v-beta*older+2*H*H/omega*half*(residual-local_action(v))
        older,v=v,nxt
    return 2*current-previous+2*v


def polynomial(p,nu=0.):
    """Pp(x)=2[1-Tp(delta-x/omega)/Tp(delta)], Pp(0)=0,Pp'(0)=1."""
    if type(p) is not int or not 1<=p<=16 or not 0<=nu<=.5:raise ValueError('Invalid LTS ratio/stabilization')
    T=Chebyshev.basis(p);delta=1+nu/p**2;omega=2*T.deriv()(delta)/T(delta)
    result=2*(Polynomial([1.])-T.convert(kind=Polynomial)(Polynomial([delta,-1/omega]))/T(delta))
    result.coef[0]=0.
    if abs(result.coef[1]-1)>1e-11:raise ArithmeticError('Consistency derivative lost')
    return result


class ComponentSpectrum:
    """Dense spectra strictly limited to small components; no large model path."""
    def __init__(self,K,M,fine,max_dofs=1200,max_ratio=8):
        n=K.shape[0]
        if K.shape!=(n,n) or M.shape!=K.shape or n>max_dofs:raise MemoryError('Dense component size limit')
        self.K=np.asarray(K);self.M=np.asarray(M);self.fine=np.asarray(fine,dtype=bool)
        P=np.diag(self.fine.astype(float))
        if np.linalg.norm(P@M-M@P)>1e-12*np.linalg.norm(M):raise ValueError('Fine projector splits a coupled mass block')
        self.L=cholesky(M,lower=True);S=solve_triangular(self.L,K,lower=True)
        S=solve_triangular(self.L,S.T,lower=True).T;self.S=(S+S.T)/2
        self.scale=float(eigvalsh(self.S,subset_by_index=[n-1,n-1])[0]);S0=self.S/self.scale
        self.powers=[S0]
        for _ in range(max_ratio-1):self.powers.append(self.powers[-1][:,self.fine]@S0[self.fine])
        self.full_dt=2/np.sqrt(self.scale)
    def matrix(self,H,p,nu=0.):
        coeff=polynomial(p,nu).coef;theta=H*H*self.scale
        B=sum(coeff[k]*theta**k*self.powers[k-1] for k in range(1,p+1))
        return (B+B.T)/2
    def screen(self,H,p,nu=0.,threshold=3.8):
        B=self.matrix(H,p,nu);n=len(B)
        lo=float(eigvalsh(B,subset_by_index=[0,0])[0]);hi=float(eigvalsh(B,subset_by_index=[n-1,n-1])[0])
        tolerance=1e-11*max(1.,np.linalg.norm(B,ord=np.inf))
        return dict(H_s=H,h_s=H/p,ratio=p,nu=nu,minimum_scaled_eigenvalue=lo,
            maximum_scaled_eigenvalue=hi,theoretically_stable=lo>=-tolerance and hi<4-1e-9,
            passes_existing_3p8_margin=lo>=-tolerance and hi<threshold,
            full_actions_per_step=1,local_actions_per_step=p-1,
            qualification='complete dense small-component spectrum only; not a production certificate')
