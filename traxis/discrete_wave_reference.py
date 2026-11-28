"""All-mode analytic forced recurrence on bounded components, not a solver.

Allows temporal error comparisons on shared native-node observation clocks,
without executing every fine recurrence step or omitting any physical modes.
"""
import numpy as np


def hann_discrete_trace(eigen,weights,H,frequency,indices):
    """Exact zero-prehistory recurrence response to five-cycle Hann^2*cos.

    q[n+1]-2q[n]+q[n-1]+eigen*q[n]=weights*s(nH).
    Source is zero outside [0,5/f]. Output real, all supplied modes retained.
    No interpolated time, alignment, amplitude fitting, or reduced basis.
    """
    eigen=np.asarray(eigen);weights=np.asarray(weights);indices=np.asarray(indices)
    if len(eigen)>650 or eigen.dtype!=np.float64 or weights.dtype!=np.float64:
        raise TypeError('Bounded FP64 spectra required')
    if np.any(eigen<=0) or np.any(eigen>=4):raise ValueError('Stable component spectrum required')
    theta=np.arccos(1-eigen/2);st=np.sin(theta);T=5/frequency
    nu=2*np.pi*frequency*(1+np.arange(-2,3)/5);coeff=np.array([1/16,-1/4,3/8,-1/4,1/16])
    denom=eigen[:,None]-4*np.sin(nu[None]*H/2)**2
    if np.min(abs(denom)/np.maximum(eigen[:,None],4*np.sin(nu[None]*H/2)**2))<1e-10:
        raise ArithmeticError('Near-resonant discrete limit needs separate evaluation')
    R=weights[:,None]*coeff/denom;sumR=R.sum(axis=1);sinR=(R*np.sin(nu[None]*H)/st[:,None]).sum(axis=1)
    last=int(np.floor(T/H))+1
    def modal(n):return (R*(np.exp(1j*nu*n*H)[None]-np.cos(theta*n)[:,None]-1j*np.sin(theta*n)[:,None]*np.sin(nu[None]*H)/st[:,None])).sum(axis=1)
    q=modal(last).real;prev=modal(last-1).real;tail=(q*np.cos(theta)-prev)/st
    result=np.empty(len(indices))
    for first in range(0,len(indices),256):
        n=indices[first:first+256];inside=n<=last;y=np.empty(len(n))
        k=n[inside];y[inside]=(np.exp(1j*k[:,None]*H*nu[None])@R.sum(axis=0)).real-np.cos(k[:,None]*theta[None])@sumR+np.sin(k[:,None]*theta[None])@sinR.imag
        k=n[~inside]-last;y[~inside]=np.cos(k[:,None]*theta[None])@q+np.sin(k[:,None]*theta[None])@tail
        result[first:first+len(n)]=y
    return result
