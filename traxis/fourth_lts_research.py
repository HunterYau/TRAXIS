"""Bounded component research only; no production integrator imports or edits.

ME-LTS4 follows Diaz/Grote (2009), Algorithm 4.1, in cancellation-safe delta
variables. The forced extension and discrete source lifting are derived here.
The composition is a separate Yoshida construction, not a claimed published
Chebyshev-LTS4 algorithm. All dense builders are capped at 650 unknowns.
"""
import math
from functools import lru_cache
import numpy as np
from numpy.polynomial import Polynomial
from numpy.polynomial import Chebyshev
from scipy.linalg import eigh
from traxis.lts_configuration_research import stabilized_split_step


def _check(x,H,p):
    if x.dtype!=np.dtype('float64') or x.shape[0]>650:
        raise TypeError('Bounded FP64 components only')
    if not np.isfinite(H) or H==0 or type(p) is not int or not 1<=p<=8:
        raise ValueError('Finite nonzero step, integer ratio 1..8 required')


def me4_delta(current,H,p,action,local_action,force,force_second):
    """Even displacement delta through H. Source even Taylor through order two.

    r=f-Au; a=Ar; c=-A(I-P)r. v''=r-APv+t^2(c+f'')/2.
    Initial Taylor delta h^2 r/2+h^4(f''-Ar)/24, followed by
    fourth-order ME local steps. This equals Algorithm 4.1 when f=0.
    Two full + (2p-1) local actions (p>1); p=1 two full only.
    """
    _check(current,H,p)
    if any(a.shape!=current.shape or a.dtype!=current.dtype for a in (force,force_second)):
        raise TypeError('Matching FP64 sources required')
    r=force-action(current);ar=action(r)
    if p==1:return H*H*r/2+H**4/24*(force_second-ar)
    c=-ar+local_action(r)+force_second;h=H/p
    older=np.zeros_like(current);v=h*h*r/2+h**4/24*(force_second-ar)
    for j in range(1,p):
        residual=r-local_action(v)+(j*h)**2*c/2
        newer=2*v-older+h*h*residual+h**4/12*(c-local_action(residual))
        older,v=v,newer
    return v


def me4_step(previous,current,H,p,action,local_action,force,force_second):
    return 2*current-previous+2*me4_delta(current,H,p,action,local_action,force,force_second)


@lru_cache(maxsize=8)
def me4_coefficients(p):
    """D2=H^4 sum c_j [(H/p)^2 AP]^j, degree 2(p-1).

    Exact scalar recurrence of the published even-ODE algorithm; not fitted
    coefficients. Horner application saves one local action versus delta form.
    """
    if type(p) is not int or not 1<=p<=8:raise ValueError('Ratio 1..8')
    X=Polynomial([0.,1.]);old=Polynomial([0.]);v=Polynomial([1/24])
    for j in range(1,p):
        old,v=v,(2-X+X*X/12)*v-old+j*j/2+1/12-j*j*X/24
    return tuple((2*v/p**4).coef)


def me4_horner(previous,current,H,p,action,local_action,force,force_second):
    """Algebraically equivalent to me4_step, using 2+2(p-1) actions."""
    _check(current,H,p);r=force-action(current);base=force_second-action(r)
    coeff=me4_coefficients(p);v=coeff[-1]*base
    for c in coeff[-2::-1]:v=(H/p)**2*local_action(v)+c*base
    return 2*current-previous+H*H*r+H**4*v


@lru_cache(maxsize=56)
def cheb4_coefficients(stages,nu=.05):
    """Independent fourth-order local filter, not published LF-LTS(nu).

    b=a[1-Ts(delta-x/omega)/Ts(delta)], omega=6Ts''/Ts',
    a=omega*Ts/Ts'. Then b=x-x^2/12+O(x^3). Return -b[k+2]
    so B=H^2 A-H^4 polynomial(H^2 AP) A^2. Two full+(s-2)
    local actions. A B symmetric; coupled stability must be checked separately.
    """
    if type(stages) is not int or not 2<=stages<=8 or not 0<=nu<=.5:raise ValueError('Stages 2..8, nu 0..0.5')
    T=Chebyshev.basis(stages);delta=1+nu/stages**2
    omega=float(6*T.deriv(2)(delta)/T.deriv()(delta));amp=float(omega*T(delta)/T.deriv()(delta))
    b=amp*(Polynomial([1.])-T.convert(kind=Polynomial)(Polynomial([delta,-1/omega]))/T(delta))
    if abs(b.coef[1]-1)>1e-11 or abs(b.coef[2]+1/12)>1e-11:raise ArithmeticError('Fourth-order moments lost')
    coeff=-b.coef[2:];coeff[0]=1/12
    return tuple(coeff)


def cheb4_step(previous,current,H,stages,action,local_action,force,force_second,nu=.05):
    _check(current,H,stages);r=force-action(current);base=force_second-action(r)
    coeff=cheb4_coefficients(stages,nu);v=coeff[-1]*base
    for c in coeff[-2::-1]:v=H*H*local_action(v)+c*base
    return 2*current-previous+H*H*r+H**4*v


def source_lift(B,d0,d2,H):
    """Exact lifting of d0*s+d2*central_second(s), not analytic s''.

    If u=w+d*s, d=d2/H^2, then w[n+1]-2w[n]+w[n-1]+Bw[n]
    =q*s[n], q=d0-B*d. Requires no static solve, inverses or fitted phase.
    Since d2=O(H^4), replacing analytic s'' by its centered difference keeps
    fourth-order consistency for sufficiently smooth forcing/startup.
    """
    d=d2/(H*H)
    return d0-B@d,d


class ME4Component:
    def __init__(self,A,fine,H,p,*,filter_family='me4',nu=.05):
        A=np.asarray(A);_check(A,H,p);n=len(A)
        if A.shape!=(n,n) or np.linalg.norm(A-A.T)>1e-12*np.linalg.norm(A):
            raise ValueError('Symmetric mass-normalized physical operator required')
        self.A=A;self.fine=np.asarray(fine,dtype=bool);self.H=H;self.p=p
        if self.fine.shape!=(n,):raise ValueError('Matching mass-closed projector required')
        self.action=lambda x:A@x
        self.local=lambda x:A@(x*self.fine.reshape((-1,)+(1,)*(x.ndim-1)))
        I=np.eye(n);zero=np.zeros_like(I)
        self.coeff=me4_coefficients(p) if filter_family=='me4' else cheb4_coefficients(p,nu)
        self.local_scale=(H/p)**2 if filter_family=='me4' else H*H
        if filter_family not in ('me4','cheb4'):raise ValueError('Unknown local filter')
        coeff=self.coeff;base=A@A;v=coeff[-1]*base
        for c in coeff[-2::-1]:v=self.local_scale*self.local(v)+c*base
        self.B=H*H*A-H**4*v
        # B is generally not symmetric. A B is symmetric, as in the paper.
        lam,U=eigh(A)
        if lam[0]<=0:raise ValueError('This bounded verifier requires SPD A; no rigid-mode elimination is inferred')
        self.root=(U*np.sqrt(lam/lam[-1]))@U.T
        self.inverse_root=(U/np.sqrt(lam/lam[-1]))@U.T
        C=self.root@self.B@self.inverse_root
        self.symmetry_residual=float(np.linalg.norm(C-C.T)/max(np.linalg.norm(C),1e-300))
        if self.symmetry_residual>5e-9:raise ArithmeticError('Weighted symmetry lost')
        self.eigen,self.vectors=eigh((C+C.T)/2)
        self.theoretically_stable=bool(self.eigen[0]>0 and self.eigen[-1]<4.)
        self.passes_existing_3p8_margin=bool(self.eigen[0]>0 and self.eigen[-1]<3.8)
        self.stable=self.passes_existing_3p8_margin  # compatibility alias for these research drivers

    def source_vectors(self,load):
        def curvature(x):
            v=self.coeff[-1]*x
            for c in self.coeff[-2::-1]:v=self.local_scale*self.local(v)+c*x
            return self.H**4*v
        d2=curvature(load);d0=self.H**2*load-curvature(self.action(load))
        return d0,d2

    def lifted(self,load):
        return source_lift(self.B,*self.source_vectors(load),self.H)


def multilevel_delta(current,H,p1,p2,action,level1,level2,force,nu=0.):
    """Nested second-order even-ODE recurrence; component research only.

    P2 subset P1, both must be mass-closed. This is NOT ME-LTS4.
    One full, p1-1 level-one and p1*(p2-1) level-two nonzero actions.
    nu optionally stabilizes the inner recurrence; no general proof claimed.
    """
    _check(current,H,p1);_check(current,H,p2)
    r=force-action(current);h=H/p1;zero=np.zeros_like(current)
    def inner(old,u):
        return stabilized_split_step(old,u,abs(h),p2,level1,level2,r,nu=nu)
    older=zero;v=.5*inner(zero,zero)
    for _ in range(1,p1):older,v=v,inner(older,v)
    return v


def yoshida_chebyshev_step(q,v,t,H,p,action,local_action,source,nu=.05):
    """Fourth-order symmetric composition of even-step LF-LTS Verlet maps.

    Six residual calls per unmerged step. Negative internal stage is mandatory.
    This construction does not inherit the base method's stability theorem.
    Source callbacks must be defined at all internal (including negative) times.
    """
    _check(q,H,p)
    a=1/(2-2**(1/3));coeff=(a,1-2*a,a)
    def residual(x,time,h):
        # Extract the same filtered residual as the second-order LTS update.
        return stabilized_split_step(2*x,x,abs(h),p,action,local_action,source(time),nu=nu)/(h*h)
    for c in coeff:
        h=c*H;v=v+h/2*residual(q,t,h);q=q+h*v;t=t+h
        v=v+h/2*residual(q,t,h)
    return q,v,t


def composition_matrix(A,fine,H,p,nu=.05):
    n=len(A);I=np.eye(n);z=np.zeros_like(I);P=np.asarray(fine)[:,None]
    q,v,_=yoshida_chebyshev_step(np.c_[I,z],np.c_[z,I],0.,H,p,
        lambda x:A@x,lambda x:A@(x*P),lambda t:np.zeros((n,2*n)),nu)
    return np.r_[q,v]


def yoshida_multilevel_step(q,v,t,H,p1,p2,action,level1,level2,source):
    """Symmetric composition of the nested even-ODE Verlet map; research only."""
    _check(q,H,p1);a=1/(2-2**(1/3))
    def r(x,time,h):return 2*multilevel_delta(x,h,p1,p2,action,level1,level2,source(time))/(h*h)
    for c in (a,1-2*a,a):
        h=c*H;v=v+h/2*r(q,t,h);q=q+h*v;t=t+h;v=v+h/2*r(q,t,h)
    return q,v,t
