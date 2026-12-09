"""Opt-in diagnostic modal analysis; NEVER imported by primary convergence.

SI/FP64. NumPy positive-frequency coefficients use exp(+i omega t), hence
outgoing waves have exp(-i k x) and conjugated Lamb displacement profiles.
Plane-wave decompositions are conditional models, not energy/modal proofs.
"""
from functools import lru_cache
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve,hilbert,find_peaks
from .config import Material
from .lamb_profiles import fundamental_profile


def spatial_weights(x):
    x=np.asarray(x,float)
    if x.ndim!=1 or len(x)<6 or not np.isfinite(x).all() or np.any(np.diff(x)<=0):raise ValueError('At least six finite distinct ordered coordinates required')
    w=np.r_[np.diff(x)[0]/2,(x[2:]-x[:-2])/2,np.diff(x)[-1]/2]
    return w/w.sum()


def canonical_samples(coordinates,values,tolerance_m=1e-12):
    """Merge duplicates only after checking equality; never count them twice."""
    xyz=np.asarray(coordinates,float);y=np.asarray(values)
    if xyz.ndim!=2 or xyz.shape[1]!=3 or y.shape[-2:]!=(len(xyz),3) or not np.isfinite(xyz).all() or not np.isfinite(y).all():raise ValueError('Finite (...,point,3) actual fields and (point,3) coordinates required')
    _,first,inverse=np.unique(np.round(xyz/tolerance_m).astype(np.int64),axis=0,return_index=True,return_inverse=True)
    if np.max(abs(xyz[first][inverse]-xyz))>tolerance_m:raise ValueError('Coordinate merger is ambiguous')
    reference=y[...,first,:]
    if np.linalg.norm(y-reference[...,inverse,:])>1e-10*max(np.linalg.norm(y),1e-300):raise ValueError('Coincident coordinates contain inconsistent histories')
    return xyz[first],reference,dict(original_points=len(xyz),unique_points=len(first),duplicate_points=len(xyz)-len(first),original_to_unique=inverse.tolist(),spatial_interpolation=False)


@lru_cache(maxsize=4096)
def polarization(f,mode,thickness=.003175,material=Material(),angle_deg=0.,z_fraction=1.):
    if mode not in ('S0','A0','SH0'):raise ValueError('Explicit fundamental mode required')
    theta=np.deg2rad(angle_deg)
    if mode=='SH0':p=np.array([-np.sin(theta),np.cos(theta),0.],complex)
    else:
        physical=fundamental_profile(float(f),thickness,mode,material).fields(np.array([(z_fraction-.5)*thickness]))[0][:,0]
        p=np.array([np.cos(theta)*physical[0],np.sin(theta)*physical[0],physical[2]],complex).conj()
        anchor=physical[0 if mode=='S0' else 2].conjugate()
        if abs(anchor)<1e-10*np.linalg.norm(p):raise ArithmeticError('Modal surface anchor is degenerate')
        # Gauge the local longitudinal component BEFORE rotation: world ux
        # legitimately vanishes at 90 degrees and is not a degenerate mode.
        p*=np.exp(-1j*np.angle(anchor));p/=np.linalg.norm(p)
    p.setflags(write=False)
    return p


def polarization_filter(spectrum,f,*,thickness=.003175,material=Material(),angle_deg=0.):
    """Two forward modes ONLY. Backward/oblique waves can leak into both."""
    P=np.column_stack([polarization(f,m,thickness,material,angle_deg) for m in ('S0','A0')]);Y=np.asarray(spectrum)
    a=np.linalg.lstsq(P,Y.T,rcond=1e-10)[0].T
    return a,dict(condition_number=float(np.linalg.cond(P)),assumption='Two forward modes at declared direction only',not_a_bidirectional_separation=True)


def spatial_spectrum(x,y,f,k_grid,*,mode=None,angle_deg=0.,thickness=.003175,material=Material()):
    """Weighted nonuniform Fourier scan; no interpolation to a uniform grid."""
    x=np.asarray(x);y=np.asarray(y);w=spatial_weights(x);k=np.asarray(k_grid)
    if y.shape!=(len(x),3):raise ValueError('One Fourier coefficient per physical point/component')
    if mode is None:projection=y
    else:projection=(y@polarization(f,mode,thickness,material,angle_deg).conj())[:,None]
    response=np.exp(1j*np.outer(k,x-x.mean()))@(w[:,None]*projection)
    return np.sum(abs(response)**2,axis=1)


def dictionary(x,f,k,*,thickness=.003175,material=Material(),origin=None):
    origin=float(np.mean(x)) if origin is None else float(origin);cols=[]
    for i,mode in enumerate(('S0','A0')):
        for direction in (1,-1):
            p=polarization(f,mode,thickness,material,0. if direction==1 else 180.)
            cols.append((np.exp(-1j*direction*k[i]*(x-origin))[:,None]*p).ravel())
    return np.column_stack(cols)


def _core(x,y,f,starts,thickness,material,max_k):
    w=np.repeat(np.sqrt(spatial_weights(x)),3);b=y.ravel()*w;norm=max(np.linalg.norm(b),1e-300);trials=[]
    def solve(k,return_all=False):
        D=dictionary(x,f,k,thickness=thickness,material=material);DW=D*w[:,None];a=np.linalg.lstsq(DW,b,rcond=1e-10)[0];r=DW@a-b
        return (D,DW,a,r) if return_all else np.r_[r.real,r.imag]/norm
    for start in starts:
        fit=least_squares(solve,np.clip(start,5.001,max_k-.001),bounds=([5.,5.],[max_k,max_k]),max_nfev=45,ftol=2e-9,xtol=2e-9,gtol=2e-9)
        D,DW,a,r=solve(fit.x,True);trials.append((float(np.linalg.norm(r)/norm),fit.x,D,DW,a,r))
    trials.sort(key=lambda a:a[0]);best=trials[0];return best,trials,norm,b


def fit_spatial_modes(x,y,f,*,thickness=.003175,material=Material(),max_k=2400.,warm=None,global_search=True,cross_validate=True):
    """Independent numerical kS/kA discovery, forward AND backward components.

    Analytical k is never used in the objective, constraints or initialization.
    Surface profiles identify labels; misspecified polarization can bias k.
    """
    tick=time.perf_counter();x=np.asarray(x,float);y=np.asarray(y,complex)
    if y.shape!=(len(x),3) or not np.isfinite(y).all():raise ValueError('Finite physical spatial Fourier data required')
    if np.linalg.norm(y)<1e-290:return dict(status='no_signal',frequency_hz=float(f),elapsed_s=time.perf_counter()-tick)
    starts=[]
    if warm is not None:starts.append(np.asarray(warm,float))
    if global_search or not starts:
        grid=np.linspace(5.,max_k,121);peaks=[]
        for mode in ('S0','A0'):
            score=spatial_spectrum(x,y,f,grid,mode=mode,thickness=thickness,material=material)
            ids,_=find_peaks(score);ids=np.r_[ids,0,len(grid)-1];ids=ids[np.argsort(score[ids])[::-1]]
            chosen=[]
            for i in ids:
                if not chosen or min(abs(grid[i]-v) for v in chosen)>np.pi/np.ptp(x):chosen.append(grid[i])
                if len(chosen)==2:break
            peaks.append(chosen)
        starts.extend(np.array([s,a]) for s in peaks[0] for a in peaks[1])
    best,trials,norm,b=_core(x,y,f,starts,thickness,material,max_k);res,k,D,DW,coeff,r=best
    condition=float(np.linalg.cond(DW));aperture=float(np.ptp(x));alias=any(v[0]<res*1.05+1e-5 and np.max(abs(v[1]-k))>np.pi/aperture for v in trials[1:])
    cv=None
    if cross_validate:
        held=np.arange(len(x))%4==1;train=~held
        if train.sum()>=6:
            v,_,_,_=_core(x[train],y[train],f,[k],thickness,material,max_k)
            pred=dictionary(x,f,v[1],thickness=thickness,material=material,origin=x[train].mean())@v[4]
            cv=float(np.linalg.norm(pred.reshape(-1,3)[held]-y[held])/max(np.linalg.norm(y[held]),1e-300))
    n=2*len(b);rss=max(np.linalg.norm(r)**2,np.finfo(float).eps**2*norm**2);bic=n*np.log(rss/n)+10*np.log(n);evidence=[];fractions=[]
    for i in range(2):
        keep=[j for j in range(4) if j//2!=i];a=np.linalg.lstsq(DW[:,keep],b,rcond=1e-10)[0];r0=DW[:,keep]@a-b
        bic0=n*np.log(max(np.linalg.norm(r0)**2,np.finfo(float).eps**2*norm**2)/n)+5*np.log(n)
        evidence.append(float(bic0-bic));fractions.append(float(np.linalg.norm(DW[:,2*i:2*i+2]@coeff[2*i:2*i+2])**2/norm**2))
    flags=[]
    if condition>30:flags.append('ill_conditioned')
    if res>.20 or (cv is not None and cv>.25):flags.append('spatial_model_mismatch')
    if alias:flags.append('spatial_alias_or_nonunique_fit')
    if np.any((k<5.1)|(k>max_k-.1)):flags.append('wavenumber_search_boundary')
    return dict(status='conditional_spatial_fit' if not flags else 'unresolved',frequency_hz=float(f),k_rad_m=k.tolist(),
        coefficients=coeff,residual_fraction=res,heldout_residual_fraction=cv,condition_number=condition,flags=flags,
        mode_bic_improvement=evidence,mode_power_fraction=fractions,mode_present=[bool(e>10 and p>1e-3) for e,p in zip(evidence,fractions)],
        aperture_m=aperture,rayleigh_wavenumber_resolution_rad_m=2*np.pi/aperture,maximum_gap_m=float(np.diff(x).max()),
        fitted_field=(D@coeff).reshape(-1,3),elapsed_s=time.perf_counter()-tick,
        limitations='Conditional two-mode, two-direction plane-wave model; no assumption that fitted k equals analytical k. Oblique pairs, cylindrical spreading, evanescence and loading may bias it.')


def subsample_peak(t,envelope,*,interval=None):
    t=np.asarray(t,float);e=np.asarray(envelope,float);mask=np.ones(len(t),bool) if interval is None else (t>=interval[0])&(t<=interval[1]);ids=np.flatnonzero(mask)
    if len(ids)<3 or not np.isfinite(e).all() or np.max(e[ids])<=0:return dict(status='no_signal',time_s=None)
    j=int(ids[np.argmax(e[ids])]);dt=float(np.median(np.diff(t)))
    if j in (ids[0],ids[-1]) or j==0 or j==len(t)-1:return dict(status='boundary_peak',time_s=float(t[j]),sample_index=j)
    a,b,c=np.log(np.maximum(e[j-1:j+2],np.finfo(float).tiny));den=a-2*b+c;offset=0. if den>=0 else float(np.clip(.5*(a-c)/den,-1,1))
    return dict(status='interior_peak',time_s=float(t[j]+offset*dt),sample_index=j,subsample_offset=offset,
        sampling_halfwidth_s=dt/2,definition='Log-envelope parabolic maximum, not a wavefront or onset',subsample_is_not_uncertainty=True)


def padded_analytic(y):
    """Zero-padded (>=2x) analytic signal: a raw-length FFT Hilbert transform is
    circular and wraps late record energy onto early times."""
    from scipy.fft import next_fast_len
    y=np.asarray(y);n=len(y);return hilbert(y,N=next_fast_len(2*n))[:n]


def packet_arrival(t,y,*,interval=None):
    envelope=abs(padded_analytic(y));result=subsample_peak(t,envelope,interval=interval)
    if result.get('time_s') is None:return result
    times=np.asarray(t);selected=np.flatnonzero(np.ones(len(t),bool) if interval is None else (times>=interval[0])&(times<=interval[1]));j=result['sample_index'];left=right=j;threshold=.1*envelope[j]
    while left>selected[0] and envelope[left-1]>threshold:left-=1
    while right<selected[-1] and envelope[right+1]>threshold:right+=1
    halfleft=halfright=j
    while halfleft>selected[0] and envelope[halfleft-1]>.5*envelope[j]:halfleft-=1
    while halfright<selected[-1] and envelope[halfright+1]>.5*envelope[j]:halfright+=1
    width=max(times[halfright]-times[halfleft],times[1]-times[0]);peaks,_=find_peaks(envelope[selected],height=.7*envelope[j],prominence=.1*envelope[j]);peaks=selected[peaks]
    result.update(packet_interval_s=[float(times[left]),float(times[right])],packet_clipped=bool(left==selected[0] or right==selected[-1]),
        multiple_comparable_packets=bool(np.any(abs(times[peaks]-times[j])>width)),candidate_packet_peaks_s=times[peaks].tolist(),
        packet_extent_definition='Contiguous 10% envelope support; comparable peaks separated by more than the primary envelope FWHM')
    return result


def morlet_ridge(t,y,frequencies,cycles=6.,*,interval=None):
    """Explicit zero-mean complex Morlet CWT; cone-of-influence is reported."""
    t=np.asarray(t);dt=float(t[1]-t[0]);rows=[]
    for f in frequencies:
        sigma=cycles/(2*np.pi*f);q=np.arange(-int(np.ceil(5*sigma/dt)),int(np.ceil(5*sigma/dt))+1)*dt
        kernel=(np.exp(2j*np.pi*f*q)-np.exp(-cycles**2/2))*np.exp(-q*q/(2*sigma*sigma));kernel/=np.sqrt(np.sum(abs(kernel)**2))
        wave=fftconvolve(y,kernel.conj()[::-1],mode='same');peak=subsample_peak(t,abs(wave),interval=interval)
        peak.update(frequency_hz=float(f),cone_of_influence_halfwidth_s=float(np.sqrt(2)*sigma),near_record_edge=peak['time_s'] is None or min(peak['time_s']-t[0],t[-1]-peak['time_s'])<np.sqrt(2)*sigma)
        rows.append(peak)
    return rows


def continuous_wavelet_ridges(t,y,frequencies,*,cycles=6.,count=2):
    """Unlabelled continuous Morlet ridge paths, with explicit smoothness prior.

    Dynamic programming on local scale maxima; no Lamb velocity prediction.
    Multiple overlapping modes can share a ridge, so this supplies no labels.
    """
    t=np.asarray(t);dt=float(t[1]-t[0]);frequencies=np.asarray(frequencies);magnitudes=[]
    if frequencies.ndim!=1 or not len(frequencies) or not np.isfinite(frequencies).all() or np.any(frequencies<=0) or np.any(np.diff(frequencies)<=0):raise ValueError('Increasing positive ridge frequencies required')
    for f in frequencies:
        sigma=cycles/(2*np.pi*f);q=np.arange(-int(np.ceil(5*sigma/dt)),int(np.ceil(5*sigma/dt))+1)*dt
        kernel=(np.exp(2j*np.pi*f*q)-np.exp(-cycles**2/2))*np.exp(-q*q/(2*sigma*sigma));kernel/=np.sqrt(np.sum(abs(kernel)**2))
        magnitudes.append(abs(fftconvolve(y,kernel.conj()[::-1],mode='same')))
    result=[]
    for _ in range(count):
        candidates=[];costs=[];back=[]
        for j,(f,mag) in enumerate(zip(frequencies,magnitudes)):
            sigma=cycles/(2*np.pi*f);ids,_=find_peaks(mag,distance=max(1,round(sigma/(2*dt))));ids=ids[(t[ids]>np.sqrt(2)*sigma)&(t[ids]<t[-1]-np.sqrt(2)*sigma)]
            ids=ids[np.argsort(mag[ids])[-8:]];ids=np.sort(ids)
            if not len(ids):return result
            local=-np.log(np.maximum(mag[ids]/max(mag.max(),1e-300),1e-12));candidates.append(ids)
            if j==0:costs.append(local);back.append(None)
            else:
                # An explicit regularizer: jumps by one wavelet width cost 1.
                transition=((t[ids,None]-t[candidates[j-1]][None,:])/(2*sigma))**2+costs[-1][None,:]
                choice=transition.argmin(axis=1);costs.append(local+transition[np.arange(len(ids)),choice]);back.append(choice)
        indices=[int(costs[-1].argmin())]
        for j in range(len(frequencies)-1,0,-1):indices.append(int(back[j][indices[-1]]))
        indices=indices[::-1];ridge=[]
        for j,(f,k) in enumerate(zip(frequencies,indices)):
            sample=int(candidates[j][k]);sigma=cycles/(2*np.pi*f);ridge.append(dict(frequency_hz=float(f),time_s=float(t[sample]),wavelet_sigma_s=float(sigma)))
            magnitudes[j]=magnitudes[j].copy();magnitudes[j][abs(t-t[sample])<sigma]=0.
        result.append(dict(points=ridge,mode=None,definition='Amplitude/smoothness ridge; no physical mode label',regularization='Squared interscale time jump divided by (2 sigma)^2'))
    return result


def group_delay(f,response,weights=None):
    """Local weighted phase derivative. Does not assume one propagation path."""
    f=np.asarray(f,float);h=np.asarray(response,complex);w=abs(h)**2 if weights is None else np.asarray(weights,float)
    if f.ndim!=1 or h.shape!=f.shape or w.shape!=f.shape or not np.isfinite(f).all() or np.any(np.diff(f)<=0) or not np.isfinite(w).all() or np.any(w<0):raise ValueError('Increasing finite frequencies and matching nonnegative weights required')
    if len(f)<5:return dict(status='insufficient_band',delay_s=None)
    good=np.isfinite(h)&(abs(h)>max(abs(h).max(initial=0)*1e-4,1e-300))&(w>0)
    if good.sum()<5:return dict(status='insufficient_band',delay_s=None)
    if np.any(np.diff(np.flatnonzero(good))>1):return dict(status='spectral_gap',delay_s=None)
    fg=f[good];phase=np.unwrap(np.angle(h[good]));wg=w[good]/np.max(w[good]);center=np.average(fg,weights=wg);scale=np.ptp(fg);X=np.c_[np.ones(len(fg)),(fg-center)/scale]
    fit=np.linalg.lstsq(X*np.sqrt(wg[:,None]),phase*np.sqrt(wg),rcond=None)[0];res=phase-X@fit
    covariance=np.linalg.inv(X.T@(wg[:,None]*X))*(np.sum(wg*res**2)/max(len(fg)-2,1));delay=-fit[1]/(2*np.pi*scale);half=1.96*np.sqrt(covariance[1,1])/(2*np.pi*scale)
    return dict(status='composite_phase_slope',delay_s=float(delay),conditional_95_halfwidth_s=float(half),phase_residual_rms_rad=float(np.sqrt(np.average(res**2,weights=wg))),
        bins=int(good.sum()),band_hz=[float(fg[0]),float(fg[-1])],phase_unwrap_delay_alias_period_s=float(1/np.max(np.diff(fg))),
        limitations='OLS conditional interval; interference, correlated bins, phase-gauge and model bias not covered. Negative group delay is not clipped.')


def matched_pursuit(y,templates,*,max_atoms=4,minimum_improvement=.02):
    """Full-record lag search, OMP refits amplitudes; diagnostic outputs only."""
    y=np.asarray(y,float);r=y.copy();atoms=[];indices=[];signals=[];n=len(y);energy=float(y@y)
    if energy<=1e-290:return dict(status='no_signal',atoms=[],residual_fraction=1.)
    for _ in range(max_atoms):
        choices=[]
        for label,template in templates.items():
            template=np.asarray(template,float);corr=fftconvolve(r,template[::-1],mode='full');norm=np.sqrt(np.convolve(np.ones(n),template**2,mode='full'))
            score=abs(corr)/np.maximum(norm,1e-300);score[norm**2<.98*np.sum(template**2)]=0.;j=int(np.argmax(score));lag=j-(len(template)-1)
            a=np.zeros(n);lo=max(lag,0);hi=min(n,lag+len(template))
            if hi-lo<3:continue
            a[lo:hi]=template[lo-lag:hi-lag];a/=max(np.linalg.norm(a),1e-300);choices.append((score[j],label,lag,a))
        if not choices:break
        _,label,lag,atom=max(choices,key=lambda c:c[0]);A=np.column_stack(signals+[atom]);coeff=np.linalg.lstsq(A,y,rcond=1e-9)[0];new=y-A@coeff
        if (r@r-new@new)/energy<minimum_improvement:break
        signals.append(atom);r=new;indices.append((label,int(lag)))
    for (label,lag),a in zip(indices,coeff if signals else []):atoms.append(dict(label=label,lag_samples=lag,coefficient=float(a)))
    return dict(status='template_decomposition' if signals else 'no_supported_atom',atoms=atoms,residual_fraction=float(np.linalg.norm(r)/np.linalg.norm(y)),
        warning='Model-dependent dictionary timing; templates cannot establish physical mode identity by fit score alone')


def matched_delay(t,y,template):
    """Complex analytic matched-filter lag; phase/gain fit is diagnostic only."""
    t=np.asarray(t);y=np.asarray(y);template=np.asarray(template);dt=float(t[1]-t[0])
    if y.shape!=template.shape or len(t)!=len(y):raise ValueError('Matching complete time grids required')
    a=padded_analytic(y);b=padded_analytic(template);c=fftconvolve(a,b.conj()[::-1],mode='full');lags=np.arange(-len(y)+1,len(y))*dt
    support=np.convolve(np.ones(len(y)),abs(b)**2,mode='full');valid=support>.98*np.sum(abs(b)**2);score=abs(c)/np.sqrt(np.maximum(support,1e-300));score[~valid]=0
    peak=subsample_peak(lags,score);peak['definition']='Analytic matched-template lag, allowing diagnostic constant carrier phase'
    peak['not_used_for_primary_convergence']=True
    return peak


def packet_track(x,t,fields,*,interval=None):
    from scipy.stats import theilslopes
    peaks=[packet_arrival(t,fields[:,j],interval=interval) for j in range(len(x))];valid=np.array([p['status']=='interior_peak' and not p.get('packet_clipped',True) and not p.get('multiple_comparable_packets',True) for p in peaks]);times=np.array([p['time_s'] if p['time_s'] is not None else 0. for p in peaks])
    if valid.sum()<6:return dict(status='insufficient_track',speed_m_s=None,peaks=peaks)
    slope,intercept,lo,hi=theilslopes(times[valid],np.asarray(x)[valid]);res=times[valid]-slope*np.asarray(x)[valid]-intercept
    return dict(status='conditional_packet_track',speed_m_s=None if slope<=0 else float(1/slope),delay_slope_s_m=float(slope),slope_95_interval=[float(lo),float(hi)],
        residual_rms_s=float(np.sqrt(np.mean(res**2))),peaks=peaks,limitations='Envelope maxima can switch reflected packets; interval assumes one track and does not establish mode identity')


def symmetry_decompose(top,bottom):
    """World-coordinate matched traces: S=(ux even,uy even,uz odd), A converse."""
    a=np.asarray(top);b=np.asarray(bottom)
    if a.shape!=b.shape or a.shape[-1]!=3:raise ValueError('Matched vector histories required')
    sign=np.array([1.,1.,-1.]);s=(a+sign*b)/2;return s,a-s


def bootstrap_timing(t,y,estimator,noise_samples,*,draws=64,block_samples=8,seed=1):
    """Conditional moving-block noise bootstrap; not deterministic model error.

    Caller must supply noise/residual samples with documented provenance. We do
    not silently call pre-arrival physical motion noise, nor tune CI to theory.
    """
    baseline=estimator(y);value=baseline.get('time_s');noise=np.asarray(noise_samples,float)
    if value is None or len(noise)<2*block_samples:return dict(status='unavailable',interval_s=None)
    rng=np.random.default_rng(seed);noise=noise-noise.mean();samples=[];missing=0
    for _ in range(draws):
        starts=rng.integers(0,len(noise)-block_samples+1,int(np.ceil(len(y)/block_samples)));error=np.concatenate([noise[j:j+block_samples] for j in starts])[:len(y)]
        r=estimator(y+error);peak=r.get('time_s')
        if peak is None:missing+=1
        else:samples.append(peak-value)
    if len(samples)<.9*draws:return dict(status='unstable_bootstrap',interval_s=None,missing=missing)
    lo,hi=np.quantile(samples,[.025,.975]);return dict(status='conditional_noise_bootstrap',estimate_s=value,interval_s=[float(value-hi),float(value-lo)],
        draws=draws,block_samples=block_samples,missing=missing,scope='Noise model supplied by caller; interference, unknown PZT transfer and deterministic spatial-model errors not included')
