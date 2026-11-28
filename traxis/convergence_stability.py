"""Per-mesh analytic bounds and GPU-resident weighted Ritz screening.

M is the LTS2 metric, K the fourth-order metric. No global dense matrix,
square root or dense consistent-mass factor is constructed. Ritz screens
are numerical evidence, explicitly not rigorous global upper certificates.
"""
import numpy as np
from traxis.fourth_lts_research import cheb4_coefficients


def analytic_screen(H,upper,method,stages=3):
    x=float(H*H*upper)
    if x<=0 or not np.isfinite(x):raise ValueError('Positive finite stability bound required')
    if method=='lts2':
        # A-H^2 APA/16 >= A-H^2 A^2/16. Upper B<=H^2 A.
        positive=x<16.;maximum=x
    elif method=='plain4':positive=x<12.;maximum=3. if x>=6 else x-x*x/12
    elif method=='cheb4' and stages==3:
        c=cheb4_coefficients(3);gamma=-c[1]
        # In the A metric, C=X-X^2/12+gamma X U X, 0<=U<=X.
        # Thus C>=X-X^2/12 and C<=b3(X) by congruence.
        positive=x<12.;poly=np.polynomial.Polynomial([0.,1.,-1/12,gamma])
        critical=[r.real for r in poly.deriv().roots() if abs(r.imag)<1e-12 and 0<r.real<x]
        maximum=max(float(poly(v)) for v in [0.,x,*critical])
    else:raise ValueError('Full-plate verified profiles are LTS2, plain4, degree-three Chebyshev4')
    return dict(accepted=bool(positive and maximum<3.8),positivity_proven_by_local_form_bound=bool(positive),
        scaled_full_upper=x,upper_of_effective_spectrum=maximum,threshold=3.8,theoretical_limit=4.,
        method='assembled-form inequality with roundoff-enclosed element upper',interval_arithmetic=False)


def weighted_ritz(xp,apply,metric,n,*,ncv=16,cycles=20,tol=1e-7,seed=1,need_minimum=False,progress=lambda **k:None):
    """Thick restarted, twice-reorthogonalized weighted subspace iteration.

    Three n-by-ncv FP64 bases, GPU-resident. End-point residuals are computed
    in the actual metric, not in an inappropriate Euclidean norm.
    """
    if not 3<=ncv<=64 or ncv>n or cycles<1:raise ValueError('Bounded basis size required')
    Q=xp.empty((n,ncv),dtype=xp.float64,order='F');MQ=xp.empty_like(Q);BQ=xp.empty_like(Q)
    def number(x):return float(x.item()) if hasattr(x,'item') else float(x)
    # Initialization only: avoid adding a cuRAND dependency to the solver stack.
    random=np.random.default_rng(seed);retained=[xp.asarray(random.standard_normal(n),dtype=xp.float64)]
    products=0
    for cycle in range(cycles):
        k=0
        def append(v):
            nonlocal k
            v=v.copy();mv=metric(v)
            for _ in range(2):
                if k:
                    c=Q[:,:k].T@mv;v-=Q[:,:k]@c;mv-=MQ[:,:k]@c
            norm2=number(xp.dot(v,mv))
            if not np.isfinite(norm2) or norm2<=1e-26:return False
            norm=np.sqrt(norm2);Q[:,k]=v/norm;MQ[:,k]=mv/norm;k+=1;return True
        for v in retained:append(v)
        j=0
        while k<ncv:
            if j>=k:
                if not append(xp.asarray(random.standard_normal(n),dtype=xp.float64)):raise ArithmeticError('Metric has no usable subspace')
            BQ[:,j]=apply(Q[:,j]);products+=1;append(BQ[:,j]);j+=1
        while j<k:BQ[:,j]=apply(Q[:,j]);products+=1;j+=1
        T=xp.asnumpy(MQ[:,:k].T@BQ[:,:k]) if xp.__name__=='cupy' else MQ[:,:k].T@BQ[:,:k]
        symmetry=np.linalg.norm(T-T.T)/max(np.linalg.norm(T),1e-300)
        if symmetry>1e-7:raise ArithmeticError('Wrong stability metric or lost operator symmetry')
        values,V=np.linalg.eigh((T+T.T)/2);ends=[]
        for index in ((0,-1) if need_minimum else (-1,)):
            vector=xp.asarray(V[:,index]);u=Q[:,:k]@vector;r=BQ[:,:k]@vector-values[index]*u
            residual=np.sqrt(max(0.,number(xp.dot(r,metric(r)))))
            ends.append(dict(value=float(values[index]),residual=float(residual)))
        progress(phase='weighted_stability',cycle=cycle+1,operator_evaluations=products,ritz=ends,weighted_symmetry_relative=symmetry)
        if all(e['residual']<=tol*max(1.,abs(e['value'])) for e in ends):
            return dict(endpoints=ends,operator_evaluations=products,cycles=cycle+1,weighted_symmetry_relative=symmetry,
                basis_bytes=3*n*ncv*8,converged=True)
        retained=[Q[:,:k]@xp.asarray(V[:,-1])]
        if need_minimum:retained.append(Q[:,:k]@xp.asarray(V[:,0]))
    raise ArithmeticError('Weighted stability iteration did not converge; no propagation authorized')


def verify(system,op,bound,*,allow_numerical_positivity=False,ncv=16,cycles=20,progress=lambda **k:None):
    import cupy as cp
    report=analytic_screen(op.H,bound['upper_s2'],op.method,op.stages)
    if report['accepted']:return dict(report,verification='analytic per-mesh upper',formal_global_ritz_bound=None)
    positive=report['positivity_proven_by_local_form_bound']
    if not positive and not allow_numerical_positivity:raise ArithmeticError('Step lacks a positivity bound; use a smaller selectable time step')
    n=len(system.mass_diagonal);reserve=(3*n*ncv+12*n)*8
    if reserve>.8*cp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Stability basis exceeds actual free VRAM')
    storage=system.stiffness.storage
    def apply(x):out=cp.empty_like(x);op.apply(x,out);return out
    def metric(x):
        out=cp.empty_like(x)
        if op.method!='lts2':storage._launch(x,out,1.,0.)
        else:
            cp.multiply(storage.diagonal,x,out=out)
            for patch in storage.device_patches:out[patch.ids]=patch.mass_action(x[patch.ids])
        return out
    checks=[]
    for seed in (2718,3141):
        checks.append(weighted_ritz(cp,apply,metric,n,ncv=min(ncv,n),cycles=cycles,seed=seed,need_minimum=not positive,progress=progress))
    maxima=[r['endpoints'][-1] for r in checks]
    if max(v['value'] for v in maxima)-min(v['value'] for v in maxima)>1e-5:raise ArithmeticError('Independent stability starts disagree')
    if max(v['value']+v['residual'] for v in maxima)>=3.8:raise ArithmeticError('Actual effective operator fails preserved 3.8 margin')
    if not positive and any(r['endpoints'][0]['value']-r['endpoints'][0]['residual']<-1e-8 for r in checks):raise ArithmeticError('Experimental lower stability endpoint is unresolved or negative')
    return dict(report,accepted=True,verification='two-start GPU weighted Ritz screen',metric='M' if op.method=='lts2' else 'K seminorm on deformational modes',
        checks=checks,formal_global_ritz_bound=False,numerical_only_positivity=not positive,
        rigid_mode_qualification='K metric excludes exact rigid modes; no positive-energy certification of arbitrary rigid-mode drift')
