"""Independent consistent Galerkin SAFE fundamental reference beyond cutoff.

The two lowest sagittal symmetry branches and the next antisymmetric branch
are identified. Other branches are not falsely called S0/A0.
This reference does not broaden the production analytical solver's guard.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from .config import Material


def parity_map(n,mode):
    cols=[]
    for axis,sign in ((0,1 if mode=='S0' else -1),(2,-1 if mode=='S0' else 1)):
        for j in range((n+1)//2):
            partner=n-1-j
            if j==partner and sign<0:continue
            col=np.zeros(3*n);col[axis*n+j]=1
            if j!=partner:col[axis*n+partner]=sign;col/=np.sqrt(2)
            cols.append(col)
    return np.array(cols).T


def safe_pair(k,thickness,mode,material,order,layers):
    # Import lazily: spatial qualification may itself request this reference.
    from .spatial_dispersion_reference import line_forms,fourier_line,pencil
    z=line_forms(order,tuple(np.linspace(0,thickness,layers+1)));K,M,_,_=pencil([fourier_line(k),fourier_line(0),z],material)
    P=parity_map(len(z[0]),mode);index=1 if mode=='A1' else 0
    values,V=eigh(P.T@K@P,P.T@M@P,subset_by_index=(index,index),check_finite=False)
    if values[0]<=0:raise ArithmeticError('Nonpositive fundamental SAFE eigenvalue')
    return np.sqrt(values[0])/(2*np.pi),(P@V[:,0]).reshape(3,-1),z[3]


@dataclass(frozen=True)
class SafeProfile:
    frequency_hz:float
    thickness_m:float
    mode:str
    wavenumber_rad_m:float
    coordinates:np.ndarray
    displacement:np.ndarray
    order:int
    layers:int

    def fields(self,centered_z):
        from .spatial_dispersion_reference import basis
        from .tensor_hex import line_rule
        a=np.atleast_1d(centered_z)+self.thickness_m/2;h=self.thickness_m/self.layers
        if np.any(a< -1e-12) or np.any(a>self.thickness_m+1e-12):raise ValueError('Point outside thickness')
        e=np.clip((a/h).astype(int),0,self.layers-1);result=np.empty((3,len(a)),complex)
        for layer in np.unique(e):
            ids=np.flatnonzero(e==layer);N,_=basis(line_rule(self.order)[0],2*(a[ids]/h-layer)-1)
            result[:,ids]=self.displacement[:,layer*self.order:(layer+1)*self.order+1]@N.T
        return (result,)


@lru_cache(maxsize=512)
def safe_profile(f,thickness,mode,material=Material(),order=5,layers=4):
    if mode not in ('S0','A0','A1') or not 1e3<=f<=1e6:raise ValueError('Bounded sagittal SAFE reference, 1 kHz..1 MHz')
    if order not in (4,5) or not 2<=layers<=12:raise ValueError('Independent consistent reference degree4/5, 2..12 layers')
    cl,ct=material.bulk_speeds_m_s;lo=2*np.pi*f/cl*(1e-5 if mode=='A1' else .1);hi=2*np.pi*f/ct*8
    def residual(k):return safe_pair(k,thickness,mode,material,order,layers)[0]/f-1
    if residual(lo)>=0 or residual(hi)<=0:raise ArithmeticError('SAFE branch cannot be bracketed')
    k=brentq(residual,lo,hi,xtol=1e-9,rtol=2e-12);frequency,u,z=safe_pair(k,thickness,mode,material,order,layers)
    if abs(frequency/f-1)>1e-8:raise ArithmeticError('SAFE frequency inversion residual')
    # Normalize only the eigenvector used for mode matching, never waveforms.
    u/=np.linalg.norm(u)
    u.setflags(write=False)
    return SafeProfile(f,thickness,mode,float(k),z,u,order,layers)
