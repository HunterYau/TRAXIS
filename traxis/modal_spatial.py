"""Data-discovered numerical branches on actual nonuniform sample locations.

Unlike fixed-polarization filtering, wavenumbers AND measured polarization are
free parameters. Analytical profiles label results afterward; they do not set
the numerical branch. Plane-wave, aperture and direction limitations remain.
"""
import time,itertools
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import hankel2
from .config import Material
from .modal_arrival import spatial_weights,polarization,spatial_spectrum,dictionary


def exponentials(x,k,origin=None):
    x=np.asarray(x);origin=x.mean() if origin is None else origin
    return np.exp(-1j*np.outer(x-origin,np.ravel(np.array([k,-np.asarray(k)]).T)))


def basis_matrices(x,k,origin=None,cylindrical_origins=None):
    if cylindrical_origins is None:return [exponentials(x,k,origin)]*3
    center=np.mean(x) if origin is None else origin;result=[[] for _ in range(3)]
    for value in k:
        for source in cylindrical_origins:
            distance=abs(x-source);reference=abs(center-source)
            if min(distance)<1e-6:raise ValueError('Cylinder source lies inside the fitted aperture')
            for c in range(3):
                degree=1 if c==0 else 0
                result[c].append(hankel2(degree,value*distance)/hankel2(degree,value*reference))
    return [np.column_stack(r) for r in result]


def evaluate(E,a):return np.column_stack([E[c]@a[:,c] for c in range(3)])


def hc3_wavenumber_covariance(x,y,k,a,E,cylindrical_origins):
    """Heteroskedasticity-robust covariance including all complex amplitudes.

    Spatial quadrature weights are NOT assumed inverse noise variances. The
    full real nuisance Jacobian is essential; k-only OLS understates errors.
    """
    w=np.sqrt(spatial_weights(x));scale=max(np.linalg.norm(y*w[:,None]),1e-300);columns=[]
    def realvec(v):
        v=v*w[:,None]/scale;return np.r_[v.real.ravel(),v.imag.ravel()]
    for i in range(len(k)):
        h=max(1e-4,abs(k[i])*1e-6);lo=np.array(k);hi=lo.copy();lo[i]-=h;hi[i]+=h
        columns.append(realvec((evaluate(basis_matrices(x,hi,cylindrical_origins=cylindrical_origins),a)-evaluate(basis_matrices(x,lo,cylindrical_origins=cylindrical_origins),a))/(2*h)))
    for j in range(2*len(k)):
        for c in range(3):
            v=np.zeros_like(y);v[:,c]=E[c][:,j]*scale;columns.extend([realvec(v),realvec(1j*v)])
    J=np.column_stack(columns);inverse=np.linalg.pinv(J.T@J,rcond=1e-12);leverage=np.sum((J@inverse)*J,axis=1)
    residual=realvec(evaluate(E,a)-y)/np.maximum(1-leverage,.05)
    covariance=inverse@((J.T*residual**2)@J)@inverse
    return covariance[:len(k),:len(k)]


def _fit(x,y,starts,max_k,cylindrical_origins=None):
    w=np.sqrt(spatial_weights(x));b=y*w[:,None];norm=max(np.linalg.norm(b),1e-300);trials=[]
    def solve(k,all=False):
        E=basis_matrices(x,k,cylindrical_origins=cylindrical_origins);a=np.column_stack([np.linalg.lstsq(E[c]*w[:,None],b[:,c],rcond=1e-10)[0] for c in range(3)]);r=(evaluate(E,a)-y)*w[:,None]
        return (E,a,r) if all else np.r_[r.real.ravel(),r.imag.ravel()]/norm
    for k in starts:
        fit=least_squares(solve,np.clip(k,5.001,max_k-.001),bounds=(np.full(len(k),5.),np.full(len(k),max_k)),max_nfev=50,ftol=2e-9,xtol=2e-9,gtol=2e-9)
        E,a,r=solve(fit.x,True);order=np.argsort(fit.x);k=fit.x[order];ids=np.ravel(np.c_[2*order,2*order+1]);a=a[ids];E=[v[:,ids] for v in E]
        rss=np.linalg.norm(r)**2/norm**2;J=fit.jac[:,order];gram=J.T@J;cov=hc3_wavenumber_covariance(x,y,k,a,E,cylindrical_origins)
        trials.append(dict(k=k,coeff=a,residual=float(np.sqrt(rss)),E=E,ci=1.96*np.sqrt(np.diag(cov)),jacobian_condition=float(np.linalg.cond(gram))))
    trials.sort(key=lambda v:v['residual']);return trials,b,norm


def fit_numerical_branches(x,y,f,*,warm=None,global_search=True,max_k=2400.,cross_validate=True,material=Material(),thickness=.003175,cylindrical_origins=None):
    start=time.perf_counter();x=np.asarray(x,float);y=np.asarray(y,complex)
    spatial_weights(x)
    if y.shape!=(len(x),3) or not np.isfinite(y).all():raise ValueError('Finite actual vector spectrum required')
    if np.linalg.norm(y)<1e-290:return dict(status='no_signal',frequency_hz=float(f),elapsed_s=time.perf_counter()-start)
    starts=[]
    if warm is not None:starts.append(np.asarray(warm))
    if global_search or not starts:
        grid=np.linspace(5.,max_k,121);choices=[]
        for mode in ('S0','A0'):
            score=spatial_spectrum(x,y,f,grid,mode=mode,thickness=thickness,material=material);ids,_=find_peaks(score);ids=np.r_[ids,0,len(grid)-1];ids=ids[np.argsort(score[ids])[::-1]]
            p=[]
            for j in ids:
                if not p or min(abs(grid[j]-v) for v in p)>np.pi/np.ptp(x):p.append(grid[j])
                if len(p)==2:break
            choices.append(p)
        starts.extend([s,a] for s,a in itertools.product(*choices) if abs(s-a)>20)
        if not starts:starts=[[max_k/5,max_k/2]]
    trials,b,norm=_fit(x,y,starts,max_k,cylindrical_origins);r=trials[0];E=r['E'];a=r['coeff'];w=spatial_weights(x);condition=max(float(np.linalg.cond(v*np.sqrt(w[:,None]))) for v in E)
    # No branch is labelled from k being close to an analytical dispersion curve.
    mac=np.zeros((2,2));powers=[]
    for i in range(2):
        powers.append(float(np.linalg.norm(evaluate([v[:,2*i:2*i+2] for v in E],a[2*i:2*i+2])*np.sqrt(w[:,None]))**2/norm**2))
        for j,mode in enumerate(('S0','A0')):
            strength=0.;weighted=0.
            for direction,row in ((0,2*i),(180,2*i+1)):
                weight=float(np.linalg.norm(a[row])**2);p=polarization(f,mode,thickness,material,float(direction))
                if cylindrical_origins is not None:
                    distance=abs(x.mean()-cylindrical_origins[direction//180]);p=p.copy();p[0]*=-1j*hankel2(1,r['k'][i]*distance)/hankel2(0,r['k'][i]*distance);p/=np.linalg.norm(p)
                weighted+=abs(np.vdot(p,a[row]))**2;strength+=weight
            mac[i,j]=min(1.,weighted/max(strength,1e-300))
    scores=[mac[0,0]+mac[1,1],mac[1,0]+mac[0,1]];assignment=np.array([0,1]) if scores[0]>=scores[1] else np.array([1,0]);mapping={m:int(i) for m,i in zip(('S0','A0'),assignment)}
    ambiguity=abs(scores[0]-scores[1])<.2
    bic=[];n=6*len(x);rss=max(r['residual']**2,np.finfo(float).eps**2);full=n*np.log(rss/n)+26*np.log(n)
    for i in range(2):
        keep=[j for j in range(4) if j//2!=i];EE=[v[:,keep]*np.sqrt(w[:,None]) for v in E];aa=np.column_stack([np.linalg.lstsq(EE[c],b[:,c],rcond=None)[0] for c in range(3)]);err=np.linalg.norm(evaluate(EE,aa)-b)**2/norm**2
        bic.append(float(n*np.log(max(err,np.finfo(float).eps**2)/n)+13*np.log(n)-full))
    alias=any(v['residual']<r['residual']*1.05+1e-4 and np.max(abs(v['k']-r['k']))>np.pi/np.ptp(x) for v in trials[1:]);cv=None
    if cross_validate:
        held=np.arange(len(x))%4==1;train=~held
        rr,_,_=_fit(x[train],y[train],[r['k']],max_k,cylindrical_origins);rr=rr[0]
        prediction=evaluate(basis_matrices(x,rr['k'],origin=x[train].mean(),cylindrical_origins=cylindrical_origins),rr['coeff']);cv=float(np.linalg.norm(prediction[held]-y[held])/max(np.linalg.norm(y[held]),1e-300))
    flags=[]
    if condition>30 or r['jacobian_condition']>1e8:flags.append('ill_conditioned')
    if r['residual']>.2 or (cv is not None and cv>.25):flags.append('spatial_model_mismatch')
    if alias:flags.append('nonunique_wavenumbers')
    if ambiguity:flags.append('modal_label_ambiguous')
    if np.any((r['k']<5.1)|(r['k']>max_k-.1)):flags.append('wavenumber_search_boundary')
    modes={}
    for mode,i in mapping.items():
        present=bool(powers[i]>1e-3 and bic[i]>10);identified=present and mac[i,0 if mode=='S0' else 1]>.90 and not ambiguity
        modes[mode]=dict(branch_index=i,k_rad_m=float(r['k'][i]),conditional_95_k_halfwidth_rad_m=float(r['ci'][i]),polarization_mac=float(mac[i,0 if mode=='S0' else 1]),
            power_fraction=powers[i],bic_improvement=bic[i],present=present,identified=identified,forward_coefficient=a[2*i],backward_coefficient=a[2*i+1],
            status='conditional_mode' if identified and not flags else 'unresolved' if present else 'weak_or_absent')
    output=dict(status='conditional_numerical_branches' if not flags else 'unresolved',frequency_hz=float(f),k_rad_m=r['k'].tolist(),modes=modes,
        coefficients=a,polarization_mac=mac.tolist(),flags=flags,condition_number=condition,residual_fraction=r['residual'],heldout_residual_fraction=cv,
        propagation_model='cylindrical Hankel H1/H0' if cylindrical_origins is not None else 'plane waves',cylindrical_origins=cylindrical_origins,
        aperture_m=float(np.ptp(x)),rayleigh_resolution_rad_m=float(2*np.pi/np.ptp(x)),elapsed_s=time.perf_counter()-start,
        uncertainty_scope='HC3 full real nuisance-amplitude Jacobian; conditional independent-point errors only. Deterministic model bias and correlated residuals require separate qualification')
    present=[i for i in range(2) if powers[i]>1e-3 and bic[i]>10]
    if len(present)==1:
        # An absent branch has an unidentifiable k. Its singular nuisance
        # Hessian must not veto an otherwise identifiable physical mode.
        # Select/refit the nested one-branch model, not simply ignore the flag.
        active=present[0];single,_,norm=_fit(x,y,[[r['k'][active]],[r['k'][1-active]]],max_k,cylindrical_origins);s=single[0]
        E=s['E'];a=s['coeff'];condition=max(float(np.linalg.cond(v*np.sqrt(w[:,None]))) for v in E);score=[]
        for m in ('S0','A0'):
            strength=0.;overlap=0.
            for direction,row in ((0,0),(180,1)):
                p=polarization(f,m,thickness,material,float(direction)).copy()
                if cylindrical_origins is not None:
                    distance=abs(x.mean()-cylindrical_origins[direction//180]);p[0]*=-1j*hankel2(1,s['k'][0]*distance)/hankel2(0,s['k'][0]*distance);p/=np.linalg.norm(p)
                strength+=np.linalg.norm(a[row])**2;overlap+=abs(np.vdot(p,a[row]))**2
            score.append(float(min(1.,overlap/max(strength,1e-300))))
        label=('S0','A0')[int(np.argmax(score))];single_flags=[]
        if condition>30:single_flags.append('ill_conditioned')
        if s['residual']>.2:single_flags.append('spatial_model_mismatch')
        if s['k'][0]<5.1 or s['k'][0]>max_k-.1:single_flags.append('wavenumber_search_boundary')
        if max(score)<.90 or abs(score[0]-score[1])<.1:single_flags.append('modal_label_ambiguous')
        if len(single)>1 and single[1]['residual']<s['residual']*1.05+1e-4 and abs(single[1]['k'][0]-s['k'][0])>np.pi/np.ptp(x):single_flags.append('nonunique_wavenumbers')
        cv=None
        if cross_validate:
            held=np.arange(len(x))%4==1;train=~held;rr,_,_=_fit(x[train],y[train],[[s['k'][0]]],max_k,cylindrical_origins);rr=rr[0]
            prediction=evaluate(basis_matrices(x,rr['k'],origin=x[train].mean(),cylindrical_origins=cylindrical_origins),rr['coeff']);cv=float(np.linalg.norm(prediction[held]-y[held])/max(np.linalg.norm(y[held]),1e-300))
            if cv>.25:single_flags.append('spatial_model_mismatch')
        for m in ('S0','A0'):
            item=output['modes'][m]
            if m==label:
                item.update(k_rad_m=float(s['k'][0]),conditional_95_k_halfwidth_rad_m=float(s['ci'][0]),polarization_mac=max(score),present=True,identified=not single_flags,
                    forward_coefficient=a[0],backward_coefficient=a[1],status='conditional_mode' if not single_flags else 'unresolved')
            else:item.update(present=False if 'modal_label_ambiguous' not in single_flags else None,identified=False,forward_coefficient=np.zeros(3,complex),backward_coefficient=np.zeros(3,complex),status='weak_or_absent' if 'modal_label_ambiguous' not in single_flags else 'unknown_mode_content')
        coefficients=np.zeros_like(output['coefficients']);coefficients[2*active:2*active+2]=a;output['coefficients']=coefficients;output['k_rad_m'][active]=float(s['k'][0]);output['modes'][label]['branch_index']=active
        output.update(status='conditional_single_branch' if not single_flags else 'unresolved',flags=single_flags,condition_number=condition,residual_fraction=s['residual'],heldout_residual_fraction=cv,
            selected_branch_count=1,model_selection='Second branch failed BIC/power presence checks; nested one-branch model explicitly refitted',elapsed_s=time.perf_counter()-start)
    else:output['selected_branch_count']=2
    return output


def directional_scan(xy,y,f,k_grid,angles,*,mode,material=Material(),thickness=.003175):
    """Direct nonuniform 2D beam spectrum. Equal sensor weights, no fake grid."""
    xy=np.asarray(xy);y=np.asarray(y);xy=xy-xy.mean(axis=0);result=[]
    for angle in angles:
        n=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))]);p=polarization(f,mode,thickness,material,float(angle));project=y@p.conj()
        score=abs(np.exp(1j*np.outer(k_grid,xy@n))@project/len(xy))**2
        result.append(score)
    return np.asarray(result)


def adaptive_fk_projection(x,y,f,k_grid=None):
    """Independent data-peak NUDFT filter + joint inverse, no nonlinear k fit.

    Frequency-dependent peaks determine filter centers, not analytical k.
    This bounded local variant is not claimed to reproduce a published WRF
    implementation. Nonorthogonal spectral-frame leakage is reported.
    """
    grid=np.linspace(5.,2400.,600) if k_grid is None else np.asarray(k_grid);ks=[]
    for mode in ('S0','A0'):
        score=spatial_spectrum(x,y,f,grid,mode=mode);ks.append(float(grid[np.argmax(score)]))
    D=dictionary(x,f,ks);w=np.repeat(np.sqrt(spatial_weights(x)),3);a=np.linalg.lstsq(D*w[:,None],y.ravel()*w,rcond=1e-10)[0]
    components=[(D[:,2*j:2*j+2]@a[2*j:2*j+2]).reshape(-1,3) for j in range(2)]
    residual=float(np.linalg.norm((components[0]+components[1]-y)*np.sqrt(spatial_weights(x))[:,None])/max(np.linalg.norm(y*np.sqrt(spatial_weights(x))[:,None]),1e-300))
    return dict(k_rad_m=ks,coefficients=a,components=components,residual_fraction=residual,condition_number=float(np.linalg.cond(D*w[:,None])),
        interpretation='Data-adaptive finite-aperture NUDFT peak projection; spectral coefficients are not orthogonal mode energies')
