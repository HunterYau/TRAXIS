"""Adaptive-window, multi-origin S0/A0 separation and path-attributed timing.

Opt-in postprocessing diagnostics. NEVER imported by solver, convergence,
stability or primary-metric code; nothing here alters stored waveforms.

Conventions (inherited from ``modal_arrival``): SI/FP64, NumPy rfft uses
exp(+i omega t), hence outgoing waves exp(-i k x) / H^(2)(k r).

Key design rules
- Time windows are chosen from the recorded aperture energy itself (no
  analytical arrival, no cross-mesh information unless explicitly the
  declared COMMON variant, which uses both meshes symmetrically).
- Propagation origins are declared physical locations (sources/scatterers),
  never fitted to improve agreement. Wavenumbers are free numerical unknowns;
  analytical polarization only labels fitted branches afterwards.
- Envelopes use zero-padded analytic signals: an FFT Hilbert transform on the
  raw record is circular, so late energy wraps onto early times.
- Path labels (direct/converted/reflected) are hypotheses tested against
  measured timings with stated tolerances; ambiguity is reported, not resolved
  by choosing the nearest prediction.
"""
import time
import numpy as np
from scipy.fft import next_fast_len
from scipy.optimize import least_squares
from scipy.signal import hilbert,find_peaks
from scipy.special import hankel2
from .config import Material
from .modal_arrival import spatial_weights,polarization,spatial_spectrum,subsample_peak,group_delay


# --------------------------------------------------------------- envelopes
def analytic_signal(y,axis=0):
    """Analytic signal with >=2x zero padding (no circular wraparound)."""
    y=np.asarray(y,float);n=y.shape[axis];m=next_fast_len(2*n)
    return np.take(hilbert(y,N=m,axis=axis),np.arange(n),axis=axis)


def analytic_envelope(y,axis=0):return np.abs(analytic_signal(y,axis))


def packets(t,y,*,interval=None,relative_height=.1,envelope=None):
    """All separated envelope packets (subsample peaks), strongest first.

    A packet is a local maximum >= relative_height*max that is separated from
    stronger maxima by a dip below half of the smaller peak. Clipped packets at
    the analysis-interval boundary are retained and flagged.
    """
    t=np.asarray(t,float);e=analytic_envelope(y) if envelope is None else np.asarray(envelope,float)
    mask=np.ones(len(t),bool) if interval is None else (t>=interval[0])&(t<=interval[1]);ids=np.flatnonzero(mask)
    if len(ids)<5 or e[ids].max()<=0:return []
    top=float(e[ids].max());local,_=find_peaks(e[ids],height=relative_height*top,prominence=.5*relative_height*top);local=ids[local]
    edge=[j for j in (ids[0],ids[-1]) if e[j]>=relative_height*top];result=[]
    for j in sorted(set(local.tolist()+edge),key=lambda j:-e[j]):
        # Keep only peaks separated from every stronger kept peak by a real dip.
        if any(e[min(j,q['index']):max(j,q['index'])+1].min()>.5*min(e[j],e[q['index']]) for q in result):continue
        peak=subsample_peak(t,e,interval=(t[max(j-1,ids[0])],t[min(j+1,ids[-1])])) if j not in (ids[0],ids[-1]) else dict(status='boundary_peak',time_s=float(t[j]))
        half=.5*e[j];lo=j;hi=j
        while lo>ids[0] and e[lo-1]>half:lo-=1
        while hi<ids[-1] and e[hi+1]>half:hi+=1
        slo=j;shi=j
        while slo>ids[0] and e[slo-1]>.1*e[j]:slo-=1
        while shi<ids[-1] and e[shi+1]>.1*e[j]:shi+=1
        result.append(dict(index=int(j),time_s=float(peak['time_s']),relative_amplitude=float(e[j]/top),amplitude=float(e[j]),fwhm_s=float(t[hi]-t[lo]),support_s=[float(t[slo]),float(t[shi])],
            clipped=bool(j in (ids[0],ids[-1]) or lo==ids[0] or hi==ids[-1]),status=peak['status']))
    return result


# ----------------------------------------------------------------- windows
def aperture_energy(t,fields):
    """Normalized total envelope energy of all points/components vs time."""
    f=np.asarray(fields,float).reshape(len(t),-1);e=np.sum(analytic_envelope(f,axis=0)**2,axis=1);return e/max(e.max(),1e-300)


def end_taper_window(t,end_s,taper_s):
    """1 until end-taper, cosine^2 to 0 at end. The record starts quiescent,
    so no leading taper is applied (it would distort early S0 arrivals)."""
    t=np.asarray(t,float);w=np.zeros(len(t));w[t<=end_s-taper_s]=1.;ramp=(t>end_s-taper_s)&(t<end_s)
    w[ramp]=np.cos(.5*np.pi*(t[ramp]-(end_s-taper_s))/taper_s)**2;return w


def quiet_gap_window(t,energies,*,taper_s,main_level=.1,tolerance=1.5,floor=2e-4):
    """Data-driven window end inside the first quiet gap after the main arrivals.

    ``energies``: one normalized curve (independent window) or several curves
    (COMMON window; criterion = pointwise max, so every mesh is quiet).
    Steps: global peak -> first drop below main_level -> search until energy
    again reaches main_level -> taper-span maximum M(end) -> EARLIEST end with
    M <= tolerance*min(M)+floor. No analytical arrival time is used.
    """
    t=np.asarray(t,float);E=np.max(np.atleast_2d(energies),axis=0);dt=t[1]-t[0];j0=int(np.argmax(E))
    below=np.flatnonzero(E[j0:]<main_level)
    if not len(below):return dict(status='no_quiet_gap',end_s=None)
    drop=j0+int(below[0]);rise=np.flatnonzero(E[drop:]>=main_level);stop=drop+int(rise[0]) if len(rise) else len(t)-1
    span=max(1,int(round(taper_s/dt)));candidates=np.arange(drop+span,stop+1)
    if not len(candidates):return dict(status='gap_shorter_than_taper',end_s=None,gap_s=[float(t[drop]),float(t[stop])])
    from scipy.ndimage import maximum_filter1d
    running=maximum_filter1d(E,size=span+1,origin=span//2)  # max over [i-span, i]
    M=running[candidates];target=tolerance*M.min()+floor;choice=int(candidates[np.flatnonzero(M<=target)[0]])
    w=end_taper_window(t,t[choice],taper_s);inside=float(np.sum(E*w)/max(np.sum(E[:choice+1]),1e-300))
    return dict(status='quiet_gap',end_s=float(t[choice]),taper_s=float(taper_s),taper_max_relative_energy=float(running[choice]),gap_s=[float(t[drop]),float(t[stop])],
        gap_minimum_taper_energy=float(M.min()),main_level=main_level,retained_energy_fraction_before_end=inside,curves=len(np.atleast_2d(energies)),
        definition='Earliest end whose taper span is within tolerance of the quietest span in the first post-arrival gap')


# --------------------------------------------------------- spatial fitting
class Origin(tuple):
    """(kind, position_m, direction): kind 'plane'|'cylindrical'; direction +1 forward (+x), -1 backward."""
    def __new__(cls,kind,position=None,direction=1,label=''):
        if kind not in ('plane','cylindrical') or direction not in (1,-1):raise ValueError('Declared plane/cylindrical origin and direction +/-1 required')
        if kind=='cylindrical' and position is None:raise ValueError('Cylindrical origin needs a physical position')
        o=super().__new__(cls,(kind,None if position is None else float(position),int(direction)));o.label=label or f'{kind}{"" if position is None else f"@{position:.4f}"}{"+" if direction>0 else "-"}';return o


def _atom(x,k,origin,center):
    kind,position,direction=origin
    if kind=='plane':v=np.exp(-1j*direction*k*(x-center));return (v,v,v)
    r=direction*(x-position);r0=direction*(center-position)
    if np.any(r<=0) or r0<=0:raise ValueError('Cylindrical origin must lie behind the aperture for its declared direction')
    h1=hankel2(1,k*r)/hankel2(1,k*r0);h0=hankel2(0,k*r)/hankel2(0,k*r0);return (h1,h1,h0)


def branch_basis(x,k,origins,center):
    cols=([],[],[])
    for kk in np.atleast_1d(k):
        for o in origins:
            for c,v in enumerate(_atom(x,float(kk),o,center)):cols[c].append(v)
    return [np.column_stack(c) for c in cols]


def evaluate(E,a):return np.column_stack([E[c]@a[:,c] for c in range(3)])


def expected_polarization(f,mode,origin,k,center,thickness,material):
    kind,position,direction=origin;p=polarization(float(f),mode,thickness,material,0. if direction>0 else 180.).copy()
    if kind=='cylindrical':
        r=direction*(center-position);p[0]*=-1j*hankel2(1,k*r)/hankel2(0,k*r);p/=np.linalg.norm(p)
    return p


def _hc3(x,y,k,a,origins,center,w):
    scale=max(np.linalg.norm(y*w[:,None]),1e-300);cols=[]
    def vec(v):v=v*w[:,None]/scale;return np.r_[v.real.ravel(),v.imag.ravel()]
    for i in range(len(k)):
        h=max(1e-4,abs(k[i])*1e-6);lo=np.array(k,float);hi=lo.copy();lo[i]-=h;hi[i]+=h
        cols.append(vec((evaluate(branch_basis(x,hi,origins,center),a)-evaluate(branch_basis(x,lo,origins,center),a))/(2*h)))
    E=branch_basis(x,k,origins,center)
    for j in range(E[0].shape[1]):
        for c in range(3):
            v=np.zeros_like(y);v[:,c]=E[c][:,j]*scale;cols.extend([vec(v),vec(1j*v)])
    J=np.column_stack(cols);inv=np.linalg.pinv(J.T@J,rcond=1e-12);lev=np.sum((J@inv)*J,axis=1)
    res=vec(evaluate(E,a)-y)/np.maximum(1-lev,.05);cov=inv@((J.T*res**2)@J)@inv
    return 1.96*np.sqrt(np.maximum(np.diag(cov)[:len(k)],0))


def _varpro(x,y,starts,origins,max_k):
    center=float(x.mean());w=np.sqrt(spatial_weights(x));b=y*w[:,None];norm=max(np.linalg.norm(b),1e-300);trials=[]
    def solve(k,full=False):
        E=branch_basis(x,k,origins,center);a=np.column_stack([np.linalg.lstsq(E[c]*w[:,None],b[:,c],rcond=1e-10)[0] for c in range(3)]);r=(evaluate(E,a)-y)*w[:,None]
        return (E,a,r) if full else np.r_[r.real.ravel(),r.imag.ravel()]/norm
    for s in starts:
        s=np.clip(np.asarray(s,float),5.001,max_k-.001);fit=least_squares(solve,s,bounds=(np.full(len(s),5.),np.full(len(s),max_k)),max_nfev=60,ftol=2e-9,xtol=2e-9,gtol=2e-9)
        order=np.argsort(fit.x);k=fit.x[order];E,a,r=solve(k,True)
        trials.append(dict(k=k,a=a,E=E,residual=float(np.linalg.norm(r)/norm)))
    trials.sort(key=lambda v:v['residual']);return trials,w,norm,center


def _labels(f,k,a,origins,center,thickness,material):
    no=len(origins);mac=np.zeros((len(k),2))
    for i,kk in enumerate(k):
        for j,mode in enumerate(('S0','A0')):
            weight=overlap=0.
            for q,o in enumerate(origins):
                v=a[i*no+q];p=expected_polarization(f,mode,o,kk,center,thickness,material);weight+=np.linalg.norm(v)**2;overlap+=abs(np.vdot(p,v))**2
            mac[i,j]=min(1.,overlap/max(weight,1e-300))
    return mac


def fit_branches(x,y,f,origins,*,warm=None,global_search=True,max_k=2400.,cross_validate=True,thickness=.003175,material=Material(),
                 residual_limit=.20,heldout_limit=.25,condition_limit=30.,mac_limit=.90,bic_limit=10.,power_limit=1e-3):
    """Free-k, free-vector two-branch fit with arbitrary declared origins.

    Each branch k has one free complex 3-vector per declared origin. With
    origins [forward, backward] this is the same estimator as
    ``modal_spatial.fit_numerical_branches`` (regression-tested); additional
    forward origins model e.g. transmitted + defect-scattered spreading.
    Gates are identical to the earlier qualified estimator.
    """
    tick=time.perf_counter();x=np.asarray(x,float);y=np.asarray(y,complex);origins=[o if isinstance(o,Origin) else Origin(*o) for o in origins];no=len(origins)
    if y.shape!=(len(x),3) or not np.isfinite(y).all():raise ValueError('Finite (point,3) spectrum at actual coordinates required')
    if np.linalg.norm(y)<1e-290:return dict(status='no_signal',frequency_hz=float(f))
    starts=[] if warm is None else [np.asarray(warm,float)]
    if global_search or not starts:
        grid=np.linspace(5.,max_k,121);choice=[]
        for mode in ('S0','A0'):
            score=spatial_spectrum(x,y,f,grid,mode=mode,thickness=thickness,material=material);ids,_=find_peaks(score);ids=np.r_[ids,0,len(grid)-1];ids=ids[np.argsort(score[ids])[::-1]];p=[]
            for j in ids:
                if not p or min(abs(grid[j]-v) for v in p)>np.pi/np.ptp(x):p.append(grid[j])
                if len(p)==2:break
            choice.append(p)
        starts+=[[s,q] for s in choice[0] for q in choice[1] if abs(s-q)>20] or [[max_k/5,max_k/2]]
    trials,w,norm,center=_varpro(x,y,starts,origins,max_k);best=trials[0];k=best['k'];a=best['a'];E=best['E']
    if not global_search and (best['residual']>residual_limit or abs(best['k'][1]-best['k'][0])<np.pi/np.ptp(x)):
        # A stale/degenerate warm start must not decide the branch: fall back to the global scan.
        return fit_branches(x,y,f,origins,warm=None,global_search=True,max_k=max_k,cross_validate=cross_validate,thickness=thickness,material=material,residual_limit=residual_limit,
            heldout_limit=heldout_limit,condition_limit=condition_limit,mac_limit=mac_limit,bic_limit=bic_limit,power_limit=power_limit)
    n=6*len(x);rss=max(best['residual']**2,np.finfo(float).eps**2)
    full_bic=n*np.log(rss/n)+(2+12*no)*np.log(n);bic=[];power=[]
    for i in range(2):
        keep=[j for j in range(2*no) if j//no!=i];sub=[v[:,keep]*w[:,None] for v in E];b=y*w[:,None]
        aa=np.column_stack([np.linalg.lstsq(sub[c],b[:,c],rcond=None)[0] for c in range(3)]);err=np.linalg.norm(evaluate(sub,aa)-b)**2/norm**2
        bic.append(float(n*np.log(max(err,np.finfo(float).eps**2)/n)+(1+6*no)*np.log(n)-full_bic))
        cols=list(range(i*no,(i+1)*no));power.append(float(np.linalg.norm(evaluate([v[:,cols] for v in E],a[cols])*w[:,None])**2/norm**2))
    present=[i for i in range(2) if power[i]>power_limit and bic[i]>bic_limit]
    if len(present)==2 and abs(k[1]-k[0])<2*np.pi/np.ptp(x):
        # Branches closer than the Rayleigh resolution are not separately identifiable;
        # near-cancelling coefficients would otherwise dominate reconstructed spectra.
        present=[int(np.argmax(power))]
    if len(present)==1:
        # Nested single-branch model (an absent branch has an unidentifiable k).
        active=present[0];single,w,norm,center=_varpro(x,y,[[k[active]],[k[1-active]]],origins,max_k);s=single[0];kk=s['k'];aa=s['a'];EE=s['E']
        res=s['residual'];alias=len(single)>1 and single[1]['residual']<res*1.05+1e-4 and abs(single[1]['k'][0]-kk[0])>np.pi/np.ptp(x)
        branches=[(kk,aa,EE,res,alias)];count=1
    else:
        alias=any(v['residual']<best['residual']*1.05+1e-4 and np.max(abs(v['k']-k))>np.pi/np.ptp(x) for v in trials[1:]);branches=[(k,a,E,best['residual'],alias)];count=2
    kk,aa,EE,res,alias=branches[0];condition=max(float(np.linalg.cond(v*w[:,None])) for v in EE);ci=_hc3(x,y,kk,aa,origins,center,w);mac=_labels(f,kk,aa,origins,center,thickness,material)
    if count==2:
        s=[mac[0,0]+mac[1,1],mac[1,0]+mac[0,1]];order=[0,1] if s[0]>=s[1] else [1,0];ambiguous=abs(s[0]-s[1])<.2;mapping={'S0':order[0],'A0':order[1]}
    else:
        label=('S0','A0')[int(np.argmax(mac[0]))];ambiguous=max(mac[0])<mac_limit or abs(mac[0,0]-mac[0,1])<.1;mapping={label:0}
    cv=None
    if cross_validate:
        held=np.arange(len(x))%4==1;train=~held;rr,_,_,c2=_varpro(x[train],y[train],[kk],origins,max_k);rr=rr[0]
        pred=evaluate(branch_basis(x,rr['k'],origins,c2),rr['a']);cv=float(np.linalg.norm(pred[held]-y[held])/max(np.linalg.norm(y[held]),1e-300))
    flags=[]
    if condition>condition_limit:flags.append('ill_conditioned')
    if res>residual_limit or (cv is not None and cv>heldout_limit):flags.append('spatial_model_mismatch')
    if alias:flags.append('nonunique_wavenumbers')
    if ambiguous:flags.append('modal_label_ambiguous')
    if np.any((kk<5.1)|(kk>max_k-.1)):flags.append('wavenumber_search_boundary')
    modes={}
    for m in ('S0','A0'):
        if m in mapping:
            i=mapping[m];j=0 if m=='S0' else 1;ident=mac[i,j]>mac_limit and not ambiguous
            modes[m]=dict(branch_index=i,k_rad_m=float(kk[i]),conditional_95_k_halfwidth_rad_m=float(ci[i]),polarization_mac=float(mac[i,j]),
                power_fraction=power[i] if count==2 else float(1-res**2),bic_improvement=bic[i] if count==2 else bic[present[0]],present=True,identified=ident,
                coefficients=aa[i*no:(i+1)*no],status='conditional_mode' if ident and not flags else 'unresolved')
        else:modes[m]=dict(present=False,identified=False,status='weak_or_absent' if 'modal_label_ambiguous' not in flags else 'unknown_mode_content',coefficients=np.zeros((no,3),complex),k_rad_m=None)
    return dict(status=('conditional_two_branch' if count==2 else 'conditional_single_branch') if not flags else 'unresolved',frequency_hz=float(f),k_rad_m=kk.tolist(),modes=modes,
        selected_branch_count=count,flags=flags,residual_fraction=float(res),heldout_residual_fraction=cv,condition_number=condition,polarization_mac=mac.tolist(),
        origins=[(o[0],o[1],o[2]) for o in origins],origin_labels=[o.label for o in origins],center_m=center,aperture_m=float(np.ptp(x)),points=len(x),elapsed_s=time.perf_counter()-tick)


def mode_field(row,x,mode,origins,*,direction=None,component=None):
    """Fitted modal field at actual points x for one mode (optionally one direction)."""
    v=row['modes'][mode]
    if not v['present']:return np.zeros((len(x),3),complex) if component is None else np.zeros(len(x),complex)
    origins=[o if isinstance(o,Origin) else Origin(*o) for o in origins];keep=[q for q,o in enumerate(origins) if direction is None or o[2]==direction]
    E=branch_basis(np.asarray(x,float),[v['k_rad_m']],[origins[q] for q in keep],row['center_m']);u=evaluate(E,np.asarray(v['coefficients'])[keep])
    return u if component is None else u[:,component]


# ------------------------------------------------------ band separation
def separate(t,x,fields,fc,window,origins,*,reference_x_m,band=(.6,1.4),edge_taper=.2,global_stride=8,fit_kwargs=None):
    """Bin-wise fits over the actual FFT bins; analysis-only modal histories.

    Products per mode: model forward/backward spectra at reference_x_m, and
    POINT-RETAINING histories at every x (data minus all other fitted
    components), used for spatial tracking so that local data, not only the
    smooth model, determine each point's packet time.
    """
    from scipy.signal.windows import tukey
    t=np.asarray(t,float);x=np.asarray(x,float);n=len(t);freq=np.fft.rfftfreq(n,t[1]-t[0]);origins=[o if isinstance(o,Origin) else Origin(*o) for o in origins]
    if not x.min()<=reference_x_m<=x.max():raise ValueError('Reference must be inside the actual aperture (no extrapolation)')
    U=np.fft.rfft(np.asarray(fields)*window[:,None,None],axis=0);ids=np.flatnonzero((freq>=band[0]*fc)&(freq<=band[1]*fc));taper=tukey(len(ids),edge_taper)
    floor=max(float(np.max(np.linalg.norm(U[ids],axis=(1,2))))*1e-12,1e-290);rows=[];warm=None
    comp={'S0':0,'A0':2};spec={(m,d):np.zeros(len(freq),complex) for m in comp for d in (1,-1)};point={m:np.zeros((len(freq),len(x)),complex) for m in comp}
    valid={m:np.zeros(len(freq),bool) for m in comp};kk={m:np.full(len(freq),np.nan) for m in comp};kci={m:np.full(len(freq),np.nan) for m in comp}
    for jj,j in enumerate(ids):
        if np.linalg.norm(U[j])<floor:continue
        r=fit_branches(x,U[j],float(freq[j]),origins,warm=warm,global_search=(jj%global_stride==0) or warm is None,**(fit_kwargs or {}))
        if 'modes' not in r:continue
        warm=r['k_rad_m'] if len(r['k_rad_m'])==2 and r['status']!='unresolved' else None  # never chain a single-branch or failed fit
        total={m:mode_field(r,x,m,origins) for m in comp}
        for m,c in comp.items():
            v=r['modes'][m]
            if v['present']:
                for d in (1,-1):spec[m,d][j]=mode_field(r,[reference_x_m],m,origins,direction=d,component=c)[0]*taper[jj]
                other=sum(total[q] for q in comp if q!=m);point[m][j]=(U[j][:,c]-other[:,c])*taper[jj]
                kk[m][j]=v['k_rad_m'];kci[m][j]=v['conditional_95_k_halfwidth_rad_m']
            valid[m][j]=v['status']=='conditional_mode'
        rows.append(r)
    out={}
    for m in comp:
        power=abs(spec[m,1])**2;fraction=float(np.sum(power[valid[m]])/max(power.sum(),1e-300))
        out[m]=dict(forward_spectrum=spec[m,1],backward_spectrum=spec[m,-1],forward_history=np.fft.irfft(spec[m,1],n=n),backward_history=np.fft.irfft(spec[m,-1],n=n),
            point_histories=np.fft.irfft(point[m],n=n,axis=0),qualified_spectral_energy_fraction=fraction,valid_bins=valid[m],k_rad_m=kk[m],k_ci_rad_m=kci[m])
    return dict(modes=out,rows=rows,frequency_hz=freq,band_bins=ids,reference_x_m=float(reference_x_m),
        transformations=dict(window='end_taper_window',frequency_band=[band[0]*fc,band[1]*fc],frequency_tukey_alpha=edge_taper,no_alignment=True,not_used_for_primary_convergence=True))


def numerical_group_velocity(freq,k,ci,valid,fc,*,band=(.85,1.15)):
    """Local weighted quadratic k(f) fit around fc from qualified bins only."""
    sel=valid&np.isfinite(k)&(freq>=band[0]*fc)&(freq<=band[1]*fc)
    if sel.sum()<5 or np.ptp(freq[sel])<.15*fc:return dict(status='insufficient_qualified_band',group_velocity_m_s=None)
    f=freq[sel];kk=k[sel];s=np.maximum(ci[sel]/1.96,1e-6);X=np.c_[np.ones(len(f)),(f-fc)/fc,((f-fc)/fc)**2];W=1/s**2
    A=X.T@(W[:,None]*X);beta=np.linalg.solve(A,X.T@(W*kk));res=kk-X@beta;chi=float(np.sum(W*res**2)/max(len(f)-3,1))
    cov=np.linalg.inv(A)*max(chi,1.);dk=beta[1]/fc;sd=np.sqrt(cov[1,1])/fc
    if dk<=0:return dict(status='nonpositive_slope',group_velocity_m_s=None)
    cg=2*np.pi/dk;return dict(status='conditional_numerical_group_velocity',group_velocity_m_s=float(cg),one_sigma_m_s=float(cg*sd/dk),k_at_fc_rad_m=float(beta[0]),
        phase_velocity_m_s=float(2*np.pi*fc/beta[0]),bins=int(sel.sum()),reduced_chi2=chi,definition='2*pi/(dk/df) at fc from qualified numerical bins; no analytical k used')


def track_packets(t,x,histories,*,interval,reference_x_m):
    """Theil-Sen envelope-peak track across actual points -> arrival at reference."""
    from scipy.stats import theilslopes
    times=[];xs=[]
    for i in range(len(x)):
        p=packets(t,histories[:,i],interval=interval)
        if p and not p[0]['clipped'] and p[0]['status']=='interior_peak':times.append(p[0]['time_s']);xs.append(x[i])
    if len(xs)<6 or np.ptp(xs)<.5*np.ptp(x):return dict(status='insufficient_track',arrival_s=None)
    xs=np.array(xs);times=np.array(times);slope,intercept,lo,hi=theilslopes(times,xs);res=times-(slope*xs+intercept)
    return dict(status='conditional_track',arrival_s=float(intercept+slope*reference_x_m),speed_m_s=float(1/slope) if slope>0 else None,slope_95_s_m=[float(lo),float(hi)],
        residual_rms_s=float(np.sqrt(np.mean(res**2))),points=len(xs),definition='Strongest-packet envelope peaks on point-retaining modal histories; same separation, different estimator')


# ------------------------------------------------------- path attribution
def path_hypotheses(anchor,velocity,segments,label,kind):
    """Arrival = anchor + sum(L_i/c_i). segments: [(length_m, velocity_key)].
    velocity: key -> (c_m_s, one_sigma_m_s). anchor: (t_s, one_sigma_s)."""
    t=anchor[0];var=anchor[1]**2
    for L,key in segments:
        c,s=velocity[key];t+=L/c;var+=(L*s/c**2)**2
    return dict(label=label,kind=kind,time_s=float(t),one_sigma_s=float(np.sqrt(var)),segments=[(float(L),k) for L,k in segments])


def attribute(packets_,hypotheses,*,minimum_tolerance_s,sigma_multiple=3.):
    """Assign each packet to a hypothesis only if it is the UNIQUE match.

    tolerance_h = max(sigma_multiple*sigma_h, minimum_tolerance_s). If two
    hypotheses accept the same packet, the packet is 'ambiguous'. Each
    hypothesis can explain at most one packet (closest); others stay
    'unattributed'. Nothing is shifted to fit.
    """
    out=[]
    for p in packets_:
        match=[h for h in hypotheses if abs(p['time_s']-h['time_s'])<=max(sigma_multiple*h['one_sigma_s'],minimum_tolerance_s)]
        inside=[h for h in hypotheses if abs(p['time_s']-h['time_s'])<=.5*p.get('fwhm_s',0.)]
        # Two predicted paths inside one packet's half-maximum support: the packet may be
        # a merger (e.g. long low-frequency bursts); its peak is not a single-path arrival.
        status='overlapping_paths' if len(inside)>1 and match else 'attributed' if len(match)==1 else 'ambiguous' if match else 'unattributed'
        if status=='overlapping_paths':match=inside
        support=p.get('support_s')
        risk=[h['label'] for h in hypotheses if match and h is not match[0] and support and support[0]<=h['time_s']<=support[1]]
        if status=='attributed' and risk:
            # Another predicted path inside the 10% envelope support can shift the peak
            # (benchmark: a 35% converted shoulder biased a direct A0 peak by ~0.03 T).
            status='attributed_overlap_risk'
        out.append(dict(p,attribution=status,overlap_risk_labels=risk if status=='attributed_overlap_risk' else [],candidates=[dict(label=h['label'],kind=h['kind'],predicted_s=h['time_s'],difference_s=p['time_s']-h['time_s'],tolerance_s=max(sigma_multiple*h['one_sigma_s'],minimum_tolerance_s)) for h in match]))
    taken={}
    for i,p in enumerate(out):
        if p['attribution'] in ('attributed','attributed_overlap_risk'):
            label=p['candidates'][0]['label']
            if label in taken:
                j=taken[label];keep=i if abs(out[i]['candidates'][0]['difference_s'])<abs(out[j]['candidates'][0]['difference_s']) else j;drop=j if keep==i else i
                out[drop]['attribution']='duplicate_of_stronger_or_closer_packet';taken[label]=keep
            else:taken[label]=i
    return out


def source_relative_delay(freq,spectrum,source_spectrum,fc,band=(.8,1.2)):
    """Weighted phase-slope group delay of mode/source transfer (finite band)."""
    sel=(freq>=band[0]*fc)&(freq<=band[1]*fc)&(abs(source_spectrum)>abs(source_spectrum).max()*1e-4)
    H=np.zeros(len(freq),complex);H[sel]=spectrum[sel]/source_spectrum[sel];return group_delay(freq[sel],H[sel],weights=abs(spectrum[sel])**2)


# ------------------------------------------------- shared region analysis
def analyze_region(t,x,fields,fc,origins,*,reference_x_m,window,source_spectrum,source_peak_s,window_end_s,fit_kwargs=None,band=(.6,1.4),edge_taper=.2):
    """One region/variant -> per-mode estimators. Same code path for real data
    and synthetic ground truth. All times share the recording origin.

    E1 model-history envelope peak at reference_x_m (subsample, padded)
    E2 source envelope peak + source-relative phase-slope group delay
    E3 Theil-Sen packet track across point-retaining histories
    E4 point-retaining history envelope peak at the exact recorded reference
    """
    tick=time.perf_counter();x=np.asarray(x,float);sep=separate(t,x,fields,fc,window,origins,reference_x_m=reference_x_m,fit_kwargs=fit_kwargs,band=band,edge_taper=edge_taper);freq=sep['frequency_hz'];interval=(0.,window_end_s)
    anchor=np.flatnonzero(abs(x-reference_x_m)<1e-12);rows=sep['rows'];out=dict(modes={},rows=rows,frequency_hz=freq,separation=sep)
    for m in ('S0','A0'):
        M=sep['modes'][m];fwd=packets(t,M['forward_history'],interval=interval);back=packets(t,M['backward_history'],interval=interval)
        primary=fwd[0] if fwd else None
        e1=None if primary is None or primary['clipped'] or primary['status']!='interior_peak' else primary['time_s']
        gd=source_relative_delay(freq,M['forward_spectrum'],source_spectrum,fc);e2=None if gd.get('delay_s') is None else source_peak_s+gd['delay_s']
        trk=track_packets(t,x,M['point_histories'],interval=interval,reference_x_m=reference_x_m)
        pp=packets(t,M['point_histories'][:,anchor[0]],interval=interval) if len(anchor)==1 else []
        e4=pp[0]['time_s'] if pp and not pp[0]['clipped'] and pp[0]['status']=='interior_peak' else None
        cg=numerical_group_velocity(freq,M['k_rad_m'],M['k_ci_rad_m'],M['valid_bins'],fc)
        q=[r for r in rows if r['modes'][m]['present']];band=[r for r in rows if .8*fc<=r['frequency_hz']<=1.2*fc]
        identified=M['qualified_spectral_energy_fraction']>=.9 and e1 is not None
        out['modes'][m]=dict(E1_envelope_peak_s=e1,E2_group_delay_peak_s=e2,E3_track_s=trk.get('arrival_s'),E4_point_peak_s=e4,group_delay=gd,track=trk,
            forward_packets=fwd,backward_packets=back,qualified_spectral_energy_fraction=M['qualified_spectral_energy_fraction'],group_velocity=cg,
            median_polarization_mac=float(np.median([r['modes'][m]['polarization_mac'] for r in q])) if q else None,
            qualified_bins=int(M['valid_bins'].sum()),band_bins=len(sep['band_bins']),status='identified_packet' if identified else 'unresolved',
            forward_history=M['forward_history'],backward_history=M['backward_history'],point_histories=M['point_histories'],k_rad_m=M['k_rad_m'],k_ci_rad_m=M['k_ci_rad_m'],valid_bins=M['valid_bins'])
    res=[r['residual_fraction'] for r in rows if .8*fc<=r['frequency_hz']<=1.2*fc]
    out.update(median_residual=float(np.median(res)) if res else None,median_heldout=float(np.median([r['heldout_residual_fraction'] for r in rows if .8*fc<=r['frequency_hz']<=1.2*fc])) if res else None,
        median_condition=float(np.median([r['condition_number'] for r in rows])) if rows else None,fits=len(rows),elapsed_s=time.perf_counter()-tick,points=len(x),aperture_m=[float(x.min()),float(x.max())])
    return out


def estimator_summary(mode,fc,*,agreement_periods=.1):
    """Spread of available estimators around E1 (E2..E4 are cross-checks)."""
    values={k:mode[k] for k in ('E1_envelope_peak_s','E2_group_delay_peak_s','E3_track_s','E4_point_peak_s') if mode.get(k) is not None}
    if mode.get('E1_envelope_peak_s') is None:return dict(available=list(values),spread_s=None,agree=False)
    v=np.array(list(values.values()));spread=float(np.ptp(v)) if len(v)>1 else None
    return dict(available=list(values),spread_s=spread,agree=bool(len(v)>=3 and spread<=agreement_periods/fc),tolerance_s=agreement_periods/fc)
