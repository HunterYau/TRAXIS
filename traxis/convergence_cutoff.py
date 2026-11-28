"""Separate theoretical-limit screen; reference 3.8 checker is unchanged.

Analytic enclosures are sufficient proofs under their form assumptions.
Restarted Ritz results are numerical screens, not global upper certificates.
No time-step changes or propagation are performed by this module.
"""
import numpy as np
from scipy.linalg import eigh
from traxis.convergence_stability import analytic_screen

LIMIT=4.0


def analytic_cutoff(H,upper,method,stages=3):
    report=analytic_screen(H,upper,method,stages)
    effective_upper=report.pop('upper_of_effective_spectrum');full_upper=report.pop('scaled_full_upper')
    accepted=bool(report['positivity_proven_by_local_form_bound'] and effective_upper<LIMIT)
    return dict(report,threshold=LIMIT,accepted=accepted,analytic_effective_upper=effective_upper,full_operator_scaled_bound=full_upper,
        checked=True,decision='accepted' if accepted else 'needs_numerical_screen')


def weighted_cutoff_ritz(xp,apply,metric,n,*,ncv=16,cycles=120,relative_tolerance=1e-4,
                         seed=2718,need_minimum=False,progress=lambda **k:None):
    """Weighted thick-restart Arnoldi/Rayleigh-Ritz, with true residuals.

    The threshold is exactly 4. Residual accuracy tightens near that boundary;
    it is not a replacement 3.8 safety margin. An observed Rayleigh violation
    stops immediately, without waiting for eigenpair convergence.
    """
    if not 3<=ncv<=min(n,64) or cycles<1 or not 0<relative_tolerance<=1e-2:raise ValueError('Invalid bounded eigenscreen settings')
    Q=xp.empty((n,ncv),dtype=xp.float64,order='F');MQ=xp.empty_like(Q);BQ=xp.empty_like(Q)
    def number(x):return float(x.item()) if hasattr(x,'item') else float(x)
    def host(x):return xp.asnumpy(x) if xp.__name__=='cupy' else np.asarray(x)
    rng=np.random.default_rng(seed);retained=[xp.asarray(rng.standard_normal(n),dtype=xp.float64)]
    evaluations=0;negative_roundoff=64*np.finfo(float).eps*LIMIT
    for cycle in range(cycles):
        k=0
        def append(vector):
            nonlocal k
            v=vector.copy();mv=metric(v);initial=number(xp.dot(v,mv))
            if not np.isfinite(initial) or initial < -negative_roundoff:raise ArithmeticError('Invalid or indefinite stability metric')
            for _ in range(2):
                if k:
                    c=Q[:,:k].T@mv;v-=Q[:,:k]@c;mv=metric(v)
            norm2=number(xp.dot(v,mv))
            if not np.isfinite(norm2) or norm2 < -negative_roundoff:raise ArithmeticError('Invalid stability basis norm')
            if norm2<=max(np.finfo(float).tiny,1e-24*max(initial,np.finfo(float).tiny)):return False
            scale=np.sqrt(norm2);Q[:,k]=v/scale;MQ[:,k]=mv/scale;k+=1;return True
        for vector in retained:
            if k<ncv:append(vector)
        j=0
        while k<ncv:
            if j>=k:
                if not append(xp.asarray(rng.standard_normal(n),dtype=xp.float64)):raise ArithmeticError('No independent positive-metric direction')
            BQ[:,j]=apply(Q[:,j]);evaluations+=1;append(BQ[:,j]);j+=1
        while j<k:BQ[:,j]=apply(Q[:,j]);evaluations+=1;j+=1
        T=host(MQ[:,:k].T@BQ[:,:k]);G=host(Q[:,:k].T@MQ[:,:k])
        symmetry=float(np.linalg.norm(T-T.T)/max(np.linalg.norm(T),np.finfo(float).tiny))
        orthogonality=float(np.linalg.norm(G-np.eye(k)))
        if not np.isfinite(T).all() or not np.isfinite(G).all() or symmetry>1e-7 or orthogonality>1e-7:
            raise ArithmeticError('Stability operator is not self-adjoint in the selected metric, or basis orthogonality was lost')
        values,V=eigh((T+T.T)/2,(G+G.T)/2,check_finite=True);ends=[]
        for index in ((0,-1) if need_minimum else (-1,)):
            u=Q[:,:k]@xp.asarray(V[:,index]);bu=apply(u);evaluations+=1;mu=metric(u)
            theta=number(xp.dot(u,metric(bu)))/number(xp.dot(u,mu))
            residual_vector=bu-theta*u;norm2=number(xp.dot(residual_vector,metric(residual_vector)))
            if not np.isfinite(theta) or not np.isfinite(norm2) or norm2 < -negative_roundoff:raise ArithmeticError('Nonfinite or indefinite true residual')
            ends.append(dict(value=theta,residual=float(np.sqrt(max(0.,norm2)))))
        high=ends[-1];low=ends[0] if need_minimum else None
        if high['value']>=LIMIT:decision='limit_exceeded' if high['value']>LIMIT else 'boundary'
        elif low is not None and low['value'] < -negative_roundoff:decision='negative_mode'
        else:decision='iterating'
        result=dict(endpoints=ends,cycles=cycle+1,operator_evaluations=evaluations,weighted_symmetry_relative=symmetry,
            weighted_orthogonality_error=orthogonality,basis_bytes=3*n*ncv*8,seed=seed,decision=decision,converged=False,
            threshold=LIMIT,residual_is_global_upper_bound=False)
        progress(phase='theoretical_stability',**result)
        if decision!='iterating':return result
        gap=LIMIT-high['value'];target=min(relative_tolerance*max(1.,abs(high['value'])),.1*gap)
        high_ok=high['value']+high['residual']<LIMIT and high['residual']<=target
        low_ok=low is None or (low['value']-low['residual']>=-negative_roundoff and low['residual']<=relative_tolerance*max(1.,abs(low['value'])))
        if high_ok and low_ok and (cycle>=2 or ncv==n):return dict(result,decision='accepted',converged=True)
        # Retaining several extremal vectors improves clustered-spectrum restart.
        keep=list(range(max(0,k-min(4,ncv-1)),k))
        if need_minimum:keep=list(dict.fromkeys([0,1,*keep]))[:ncv-1]
        retained=[Q[:,:k]@xp.asarray(V[:,index]) for index in keep]
    return dict(result,decision='unresolved',reason='Iteration budget reached before resolving the theoretical boundary')


def combine_checks(checks,positivity_proven):
    """Two-start agreement uses measured residuals, not a fixed 1e-5 rule."""
    base=dict(accepted=False,checked=True,threshold=LIMIT,checks=checks,formal_global_ritz_bound=False,
        maximum_estimated_score=max((c['endpoints'][-1]['value'] for c in checks),default=None))
    for check in checks:
        if check['decision'] in ('limit_exceeded','boundary','negative_mode'):
            return dict(base,decision=check['decision'],error='Effective stability spectrum reaches/exceeds 4 or has a negative mode')
    if len(checks)!=2 or any(c['decision']!='accepted' for c in checks):return dict(base,decision='unresolved',error='Stability estimate unresolved; requested time steps are unchanged')
    maxima=[c['endpoints'][-1] for c in checks];difference=abs(maxima[0]['value']-maxima[1]['value'])
    if any(not c.get('converged') for c in checks) or any(not np.isfinite([r['value'],r['residual']]).all() or r['residual']<0 for r in maxima):
        return dict(base,decision='unresolved',error='Invalid or unconverged eigenpair receipt')
    if any(r['value']>=LIMIT for r in maxima):return dict(base,decision='limit_exceeded',error='Observed stability score reaches/exceeds 4')
    if any(r['value']+r['residual']>=LIMIT for r in maxima):return dict(base,decision='unresolved',error='Numerical uncertainty crosses the theoretical boundary')
    agreement=sum(r['residual'] for r in maxima)+64*np.finfo(float).eps*max(1.,*[abs(r['value']) for r in maxima])
    if difference>agreement:return dict(base,decision='unresolved',error='Independent largest-mode estimates disagree beyond their residuals')
    return dict(base,accepted=True,decision='accepted',
        numerical_residual_envelope=max(r['value']+r['residual'] for r in maxima),positivity_proven_by_local_form_bound=positivity_proven,
        verification='two-start weighted numerical screen; not a certified global eigenvalue enclosure')


def verify(system,op,bound,*,ncv=16,cycles=120,relative_tolerance=1e-4,progress=lambda **k:None,xp=None):
    if xp is None:
        import cupy as xp
    fine=xp.asnumpy(op.fine) if xp.__name__=='cupy' else np.asarray(op.fine)
    for patch in system.body_patches:
        if not fine[patch.indices].all():raise ValueError('Fine partition splits a consistent-mass support')
    storage=system.stiffness.storage;n=len(system.mass_diagonal)
    # Validate actual AP action on all output rows before relying on symmetry.
    probe=xp.asarray(np.random.default_rng(814).standard_normal(n))*op.fine
    full=xp.empty(n,dtype=xp.float64);local=xp.empty_like(full)
    op.actions.full_into(probe,full);op.actions.local_into(probe,local)
    relative=float((xp.linalg.norm(full-local)/max(float(xp.linalg.norm(full).item()),1e-300)).item())
    if relative>1e-10 or not np.isfinite(relative):raise ArithmeticError('Local action does not equal A P; stability polynomial is invalid')
    del probe,full,local
    report=analytic_cutoff(op.H,bound['upper_s2'],op.method,op.stages)
    if report['accepted']:return dict(report,verification='analytic assembled-form bound',local_action_relative=relative,formal_interval_certificate=False)
    positive=report['positivity_proven_by_local_form_bound'];reserve=(3*n*ncv+16*n)*8
    if xp.__name__=='cupy' and reserve>.8*xp.cuda.runtime.memGetInfo()[0]:raise MemoryError('Stability basis exceeds actual free VRAM')
    def apply(x):
        out=xp.empty_like(x);op.apply(x,out);return out
    def metric(x):
        out=xp.empty_like(x)
        if op.method!='lts2':storage._launch(x,out,1.,0.)
        else:
            xp.multiply(storage.diagonal,x,out=out)
            for patch in storage.device_patches:out[patch.ids]=patch.mass_action(x[patch.ids])
        return out
    checks=[]
    for seed in (2718,3141):
        check=weighted_cutoff_ritz(xp,apply,metric,n,ncv=min(ncv,n),cycles=cycles,relative_tolerance=relative_tolerance,
            seed=seed,need_minimum=not positive,progress=progress);checks.append(check)
        if check['decision'] in ('limit_exceeded','boundary','negative_mode'):break
    decision=combine_checks(checks,positive)
    return dict(report,**{k:v for k,v in decision.items() if k not in report},accepted=decision['accepted'],decision=decision['decision'],
        local_action_relative=relative,metric='M' if op.method=='lts2' else 'K seminorm; exact rigid modes excluded')
