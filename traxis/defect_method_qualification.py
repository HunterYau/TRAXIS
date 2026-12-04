"""Independent bounded-component qualification; never a production executor.

Continuous reference retains all eigenmodes. Discrete trajectories are solved
analytically, including startup and burst removal, without marching a plate.
No waveform gain, time, phase, or polarity is fitted. Dense work is capped.
"""
from types import SimpleNamespace
import time
import hashlib
import numpy as np
from scipy.linalg import eigh, cholesky, solve_triangular
from .defect_modal_validation import norm_squared
from .fourth_lts_research import cheb4_coefficients


def segments(record, recording=350e-6):
    if hasattr(record, 'off_sine'):
        return [(record.omega, record.sine, record.cosine, record.duration_s),
                (record.off_omega, record.off_sine, record.off_cosine,
                 recording-record.duration_s)]
    w, b, T = record.natural_omega, record.natural_sine, record.duration_s
    return [(record.omega, record.sine, record.cosine, T),
            (w, b*(np.cos(w*T)-1), b*np.sin(w*T), recording-T)]


def difference(a, b):
    """Recessed minus intact, including each body's different free spectrum."""
    sa, sb = segments(a), segments(b)
    values = []
    for x, y in zip(sa, sb):
        if x[3] != y[3]:
            raise ValueError('Identical physical source duration required')
        values.append((np.r_[x[0], y[0]], np.r_[-x[1], y[1]],
                       np.r_[-x[2], y[2]], x[3]))
    x, y = values
    return SimpleNamespace(omega=x[0], sine=x[1], cosine=x[2], duration_s=x[3],
                           off_omega=y[0], off_sine=y[1], off_cosine=y[2])


_norm_cache={}


def bounded_norm(w,s,c,T,goal=None):
    """Bound tiny verification terms by sqrt(T)*sum(|s|+|c|).

    This changes only norm evaluation, never the simulated or reduced model.
    Original series are saved in full. The finite-series FP64 allowance and
    ALL omitted verification contributions enter the reported upper bound.
    """
    w=np.asarray(w);s=np.asarray(s);c=np.asarray(c)
    from .stable_modal_norm_research import collect
    w,s,c,_=collect(w,s,c)
    if not len(w):return 0.,0.,0
    if goal is None:
        t=np.random.default_rng(905).uniform(0,T,97)
        estimate=np.sqrt(T*np.mean(abs(np.sin(t[:,None]*w)@s+np.cos(t[:,None]*w)@c)**2))
        goal=max(estimate*2e-6,1e-100)
    key=hashlib.sha256()
    for v in (w,s,c,np.array([T,goal])):key.update(v.tobytes())
    key=key.hexdigest()
    if key in _norm_cache:return _norm_cache[key]
    amp=abs(s)+abs(c);order=np.argsort(amp);sums=np.cumsum(amp[order])*np.sqrt(T)
    remove=int(np.searchsorted(sums,goal/4,side='right'))
    keep=order[remove:];tail=float(sums[remove-1]) if remove else 0.
    val,noise=norm_squared(w[keep],s[keep],c[keep],T)
    norm=np.sqrt(val)
    numerical=max(norm-np.sqrt(max(val-noise,0)),np.sqrt(val+noise)-norm)
    result=float(norm),float(tail+numerical),len(keep)
    _norm_cache[key]=result
    return result


def compare(a, b, recording=350e-6):
    """Analytic full-record raw complex L2, with a numerical error allowance.

    The allowance is FP64 norm-evaluation uncertainty, not physical or modal
    truncation error: every mode of both bounded models is included.
    """
    denominator = numerator = de = ne = 0.
    retained=[]
    for x, y in zip(segments(a, recording), segments(b, recording)):
        if x[3] != y[3]:
            raise ValueError('Matching recording segments required')
        v,e,n0=bounded_norm(*x)
        w,f,n1=bounded_norm(np.r_[x[0], y[0]], np.r_[-x[1], y[1]],
                            np.r_[-x[2], y[2]], x[3],goal=v*2e-6)
        denominator += v*v; de += e*e; numerator += w*w; ne += f*f
        retained.append([n0,n1])
    denominator=np.sqrt(denominator);numerator=np.sqrt(numerator);de=np.sqrt(de);ne=np.sqrt(ne)
    if denominator <= de:
        raise ArithmeticError('Reference voltage norm unresolved')
    return dict(error_percent=float(100*numerator/denominator),
                upper_percent=float(100*(numerator+ne)/(denominator-de)),
                lower_percent=float(100*max(numerator-ne, 0)/(denominator+de)),
                reference_l2_v_sqrt_s=float(denominator),
                absolute_error_l2_v_sqrt_s=float(numerator),
                all_modes_included_or_bounded=True, retained_verification_terms=retained,
                recording_s=recording)


def waveform(record, t):
    t = np.asarray(t); out = np.zeros(len(t), complex)
    for i, (w, s, c, T) in enumerate(segments(record)):
        mask = t <= record.duration_s if i == 0 else t > record.duration_s
        ts = t[mask] if i == 0 else t[mask]-record.duration_s
        ids = np.flatnonzero(mask)
        for start in range(0, len(ts), 128):
            times = ts[start:start+128, None]*w
            out[ids[start:start+128]] = np.sin(times)@s+np.cos(times)@c
    return out


class DiscreteBurst:
    """All-mode solution of the existing LF2/fourth/Chebyshev recurrences.

    Whole-component Chebyshev (P=I) is used deliberately. This does not assume
    a nodal mask commutes with consistent mass or claim a regional-LTS pass.
    The direct executor still applies sparse physical M^-1 K, not this matrix.
    """
    def __init__(self, modal, H, method='fourth', stages=3, nu=.05, mass_lift=True):
        tick = time.perf_counter(); n = len(modal.omega)
        if not 0 < n <= 1600 or not np.isfinite(H) or H <= 0:
            raise ValueError('Positive bounded component study only')
        if method not in ('lf2', 'fourth', 'cheb4'):
            raise ValueError('Unknown method')
        self.modal=modal; self.H=H; self.method=method; self.stages=stages;self.mass_lift=mass_lift
        z=(H*modal.omega)**2
        if method=='lf2': self.curvature=np.zeros(n)
        else:
            coeff=(1/12,) if method=='fourth' else cheb4_coefficients(stages, nu)
            self.curvature=np.polynomial.polynomial.polyval(z, coeff)
        self.b=z-z*z*self.curvature
        self.stable=bool(self.b.min()>0 and self.b.max()<4)
        self.report=dict(H_s=H,method=method,stages=stages if method=='cheb4' else None,
            effective_min=float(self.b.min()),effective_max=float(self.b.max()),
            stable=self.stable,preprocessing_s=time.perf_counter()-tick,
            full_operator_calls=1 if method=='lf2' else (2 if method=='fourth' else stages),
            exact_boundary_mass_lift=mass_lift,
            region='whole component; no invalid consistent-mass nodal mask')
        if not self.stable: return
        self.theta=2*np.arcsin(np.sqrt(self.b)/2)
        self.w=self.theta/H

    def coefficients(self, f, mode):
        from .defect_workload_research import prescribed_profile
        if not self.stable: raise ArithmeticError('Unstable recurrence rejected')
        m=self.modal; model=m.model; H=self.H; T=5/f
        if abs(T/H-round(T/H))>1e-6:
            raise ValueError('Burst removal must lie on the integration grid')
        lift=prescribed_profile(model,f,mode)
        bi=model.bi.T@lift
        ku=model.k@lift+model.bi@(m.di.solve(bi.real)+1j*m.di.solve(bi.imag))+model.g*(model.g@lift)/model.cap
        f0=m.modes.T@(-m.p.T@ku); f2=m.modes.T@(-m.p.T@(model.m@lift))
        nu=2*np.pi*f*np.array([1.,1.2,.8]); amp=np.array([.5,-.25,-.25])
        direct=model.g@lift/model.cap
        if self.mass_lift:
            # q=w+f2*s: w''+A*w=(f0-A*f2)*s. This exact, time-independent
            # coordinate lift removes s'' from the prescribed-motion forcing.
            # Unlike s'', Hann-sine s has continuous first/second derivatives
            # at burst removal. Fourth-order accuracy is then attainable.
            force=(f0-m.omega**2*f2)[:,None]*amp
            direct+=m.observation@f2
        else:force=(f0[:,None]-f2[:,None]*nu**2)*amp
        rhs=(H**2-H**4*self.curvature[:,None]*(m.omega[:,None]**2+nu**2))*force
        den=self.b[:,None]-4*np.sin(nu*H/2)**2
        if np.min(abs(den)/np.maximum(self.b[:,None],1e-300))<1e-10:
            raise ArithmeticError('Near-exact numerical resonance needs a separate expression')
        weight=rhs/den
        # Taylor startup from zero displacement/velocity, including boundary
        # acceleration forcing. Zero previous displacement is NOT sufficient.
        first=H**3/6*(force@nu)
        if self.method!='lf2':
            first-=H**5/120*((force@nu)*m.omega**2+force@(nu**3))
        natural=(first-weight@np.sin(nu*H))/np.sin(self.theta)
        obs=m.observation; natural=natural*obs
        carrier=(obs[:,None]*weight).sum(axis=0)+direct*amp
        # At T the physical burst and all its sine components vanish. Its
        # recurrence particular solution must be removed without resetting q.
        qN=natural*np.sin(self.w*T)
        qprev=natural*np.sin(self.w*(T-H))+(obs[:,None]*weight)@np.sin(nu*(T-H))
        off_sine=(qN*np.cos(self.theta)-qprev)/np.sin(self.theta)
        return SimpleNamespace(omega=np.r_[self.w,nu],sine=np.r_[natural,carrier],
            cosine=np.zeros(len(natural)+3,complex),duration_s=T,
            off_omega=self.w,off_sine=off_sine,off_cosine=qN)


def matched_step(target):
    """All six five-cycle burst lengths and 350 us lie exactly on this grid."""
    return 100e-6/(60*np.ceil(100e-6/(60*target)))


def cpu_step_cost(op, method='lf2', stages=3, repeats=3, steps=128):
    """Measured sparse-operator, changing-state homogeneous recurrence cost.

    Uses small normalized initial motion. No dense propagator or modal-time
    shortcut is used for the timing. Source/record-copy costs are excluded and
    identified as such in reports. No plate can be supplied.
    """
    from .time_workload_research import fourth_order_step
    if op.n>1600: raise ValueError('Bounded component only')
    H=1e-11; coeff=cheb4_coefficients(stages) if method=='cheb4' else None
    rng=np.random.default_rng(134); start=rng.normal(size=op.n)*1e-18
    samples=[]
    for repeat in range(repeats+1):
        old=start.copy();u=start.copy();zero=np.zeros_like(u);tick=time.perf_counter()
        for _ in range(steps):
            if method=='lf2':new=2*u-old-H*H*op.action(u)
            elif method=='fourth':new=fourth_order_step(old,u,H,op.action,zero,zero)
            else:
                r=-op.action(u);base=-op.action(r);v=coeff[-1]*base
                for c in coeff[-2::-1]:v=H*H*op.action(v)+c*base
                new=2*u-old+H*H*r+H**4*v
            old,u=u,new
        elapsed=time.perf_counter()-tick
        if not np.isfinite(u).all():raise ArithmeticError('Benchmark state diverged')
        if repeat:samples.append(elapsed/steps)
    return dict(step_median_s=float(np.median(samples)),samples_s=samples,
        benchmark_steps=steps,benchmark_H_s=H,source_and_output_copy_included=False,
        changing_state=True,backend='CPU two BLAS threads; sparse exact actions')


def bytes_owned(value, seen=None):
    """Numerical resident storage, excluding shared original physical model."""
    from scipy import sparse
    seen=set() if seen is None else seen
    if id(value) in seen:return 0
    seen.add(id(value))
    if isinstance(value,np.ndarray):return value.nbytes
    if sparse.issparse(value):return value.data.nbytes+value.indices.nbytes+value.indptr.nbytes
    if isinstance(value,dict):return sum(bytes_owned(v,seen) for v in value.values())
    if isinstance(value,(list,tuple)):return sum(bytes_owned(v,seen) for v in value)
    if hasattr(value,'__dict__'):
        return sum(bytes_owned(v,seen) for k,v in vars(value).items()
                   if k not in ('model','original','mesh'))
    return 0
