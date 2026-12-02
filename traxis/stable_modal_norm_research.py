"""Positive-weight norms of finite modal series; no wave solver changes.

Common equal-frequency terms are collected algebraically before evaluating
differences. Discarded verification-series tails have explicit L1/L2 bounds;
they are NOT dropped from the physical model. Composite Gauss integration is
bounded using the exact derivative bound for a finite exponential series.
FP bounds assume absolute sin/cos error <= 16 eps max(1, |argument|), checked
independently in component tests. This is numerical certification, not formal
interval arithmetic or a bound on errors in the supplied eigensystem.
"""
import math,time,hashlib,json
from pathlib import Path
import numpy as np
from scipy.special import gammaln
from numpy.polynomial.legendre import leggauss


def collect(w,s,c):
    w=np.asarray(w,float);s=np.asarray(s,complex);c=np.asarray(c,complex)
    if np.any(w<0) or not np.isfinite(w).all() or not np.isfinite(s).all() or not np.isfinite(c).all():raise ValueError('Finite positive-frequency series required')
    original=float(np.sum(abs(s)+abs(c)));values,ids=np.unique(w,return_inverse=True)
    a=np.zeros(len(values),complex);b=a.copy();np.add.at(a,ids,s);np.add.at(b,ids,c)
    keep=(abs(a)+abs(b))>0
    return values[keep],a[keep],b[keep],original


def positive_norm(w,s,c,duration,*,relative_target=1e-6,absolute_goal=None,order=16,max_samples=2000000):
    tick=time.perf_counter();w,s,c,original=collect(w,s,c)
    if not len(w):return dict(norm=0.,absolute_uncertainty=16*np.finfo(float).eps*original*np.sqrt(duration),samples=0)
    rng=np.random.default_rng(419);pilot=rng.uniform(0,duration,97)
    sample=np.sin(pilot[:,None]*w)@s+np.cos(pilot[:,None]*w)@c
    scale=max(float(np.sqrt(duration*np.mean(abs(sample)**2))),1e-300)
    goal=relative_target*scale if absolute_goal is None else absolute_goal;amplitudes=abs(s)+abs(c)
    tail=np.cumsum(amplitudes[::-1])[::-1]
    removable=np.flatnonzero(np.sqrt(duration)*tail<=goal*.1)
    cut=int(removable[0]) if len(removable) else len(w)
    cut=max(1,cut);tail_bound=float(np.sqrt(duration)*amplitudes[cut:].sum())
    w,s,c=w[:cut],s[:cut],c[:cut];amp=float(np.sum(abs(s)+abs(c)));omega=float(w.max())
    # Composite GL error <= T * C_p * h^(2p) * (2 omega)^(2p) * amp^2.
    logC=4*gammaln(order+1)-math.log(2*order+1)-3*gammaln(2*order+1)
    log_budget=2*math.log(max(goal*.1,1e-300))
    h=math.exp((log_budget-math.log(duration)-logC-2*math.log(max(amp,1e-300)))/(2*order))/(2*max(omega,1.))
    intervals=max(1,int(np.ceil(duration/h)));h=duration/intervals
    if intervals*order>max_samples:raise MemoryError(f'Norm verification needs {intervals*order} samples, above bounded component budget')
    nodes,weights=leggauss(order);partial=[];eps=np.finfo(float).eps
    # Stream at most 32 time nodes so CPU workspace stays bounded at fine N.
    total=intervals*order
    for start in range(0,total,32):
        ids=np.arange(start,min(total,start+32));t=(ids//order+.5+.5*nodes[ids%order])*h
        value=np.sin(t[:,None]*w)@s+np.cos(t[:,None]*w)@c
        partial.append(float(np.sum(abs(value)**2*weights[ids%order])*.5*h))
    energy=math.fsum(partial)
    gl_error=math.exp(math.log(duration)+logC+2*math.log(max(amp,1e-300))+2*order*math.log(max(2*omega*h,1e-300)))
    eval_bound=eps*(32+4*len(w)+16*max(1.,omega*duration))*amp*np.sqrt(duration)
    coefficient_bound=16*eps*original*np.sqrt(duration)
    positive_sum_bound=(32+len(partial))*eps*energy
    lower=np.sqrt(max(energy-gl_error-positive_sum_bound,0.));upper=np.sqrt(energy+gl_error+positive_sum_bound)
    uncertainty=max(np.sqrt(energy)-lower,upper-np.sqrt(energy))+eval_bound+coefficient_bound+tail_bound
    return dict(norm=float(np.sqrt(energy)),absolute_uncertainty=float(uncertainty),tail_bound=tail_bound,
        quadrature_squared_norm_bound=gl_error,floating_norm_bound=float(eval_bound+coefficient_bound),
        retained_terms=len(w),input_terms=len(amplitudes),max_frequency_hz=omega/(2*np.pi),samples=total,
        workspace_bound_bytes=32*len(w)*8*4,elapsed_s=time.perf_counter()-tick,order=order)


def segments(record,recording=350e-6):
    T=record.duration_s;w=record.natural_omega;b=record.natural_sine
    return [(record.omega,record.sine,record.cosine,T),
        (w,b*(np.cos(w*T)-1),b*np.sin(w*T),recording-T)]


def stable_compare(reference,candidate,*,target=1e-6,order=16,cache=None):
    denominator=[];numerator=[]
    def norm(*args,**kwargs):
        if cache is None:return positive_norm(*args,**kwargs)
        h=hashlib.sha256(Path(__file__).read_bytes())
        for a in args:h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
        h.update(json.dumps(kwargs,sort_keys=True).encode());folder=Path(cache);folder.mkdir(parents=True,exist_ok=True)
        path=folder/(h.hexdigest()+'.json')
        if path.exists():return dict(json.loads(path.read_bytes()),cache_reused=True)
        result=positive_norm(*args,**kwargs);path.write_bytes((json.dumps(result)+'\n').encode());return result
    pairs=list(zip(segments(reference),segments(candidate)))
    for a,b in pairs:
        denominator.append(norm(*a,relative_target=target,order=order))
    d=float(np.linalg.norm([r['norm'] for r in denominator]))
    for a,b in pairs:
        w=np.r_[a[0],b[0]];s=np.r_[-a[1],b[1]];c=np.r_[-a[2],b[2]]
        numerator.append(norm(w,s,c,a[3],absolute_goal=target*d/2,order=order))
    norm=lambda rows:float(np.linalg.norm([r['norm'] for r in rows]))
    uncertainty=lambda rows:float(np.linalg.norm([r['absolute_uncertainty'] for r in rows]))
    d,n=norm(denominator),norm(numerator);de,ne=uncertainty(denominator),uncertainty(numerator)
    if d<=de:raise ArithmeticError('Reference norm is unresolved')
    return dict(relative_l2_percent=100*n/d,lower_percent=100*max(0.,n-ne)/(d+de),upper_percent=100*(n+ne)/(d-de),
        reference_norm=d,reference_norm_uncertainty=de,error_norm=n,error_norm_uncertainty=ne,
        denominator_segments=denominator,numerator_segments=numerator,
        finite_FP64_series_only=True,underlying_eigensystem_error_included=False)
