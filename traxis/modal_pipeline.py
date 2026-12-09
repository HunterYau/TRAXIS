"""Diagnostic frequency-dependent separation and arrival products, opt-in only."""
import numpy as np
from scipy.signal.windows import tukey
from scipy.special import hankel2
from .modal_arrival import polarization_filter,packet_arrival,group_delay,morlet_ridge,packet_track
from .modal_spatial import fit_numerical_branches,basis_matrices,evaluate
from .modal_arrival import spatial_weights


def lamb_mechanical_template(t,source,mode,distance_m,*,band_hz,measured_k=None):
    """Plane mechanical template, with explicitly analytical OR measured k.

    No PZT voltage transfer is invented. Missing measured bins cause failure;
    this function never interpolates a dispersion curve to force agreement.
    """
    from .dispersion import wavenumber_rad_m
    from .modal_arrival import polarization
    f=np.fft.rfftfreq(len(t),t[1]-t[0]);S=np.fft.rfft(source);out=np.zeros((len(f),3),complex);indices=np.flatnonzero((f>=band_hz[0])&(f<=band_hz[1]))
    if mode not in ('S0','A0') or distance_m<0:raise ValueError('Explicit mechanical fundamental and nonnegative propagation distance required')
    if measured_k is not None and np.shape(measured_k)!=f.shape:raise ValueError('Measured k on the ACTUAL FFT grid is required')
    for j in indices:
        k=wavenumber_rad_m(float(f[j]),.003175,mode) if measured_k is None else float(measured_k[j])
        if not np.isfinite(k) or k<=0:raise ValueError('Missing/invalid measured dispersion bin, no hidden interpolation')
        out[j]=S[j]*polarization(float(f[j]),mode)*np.exp(-1j*k*distance_m)
    return np.fft.irfft(out,n=len(t),axis=0),dict(source='Plane mechanical template, NOT voltage calibration',dispersion='analytical' if measured_k is None else 'measured numerical k',band_hz=list(band_hz),not_used_for_primary_convergence=True)


def analysis_window(t,end=None):
    w=np.ones(len(t))
    if end is not None:
        ids=np.flatnonzero(t<=end);w[:]=0.;w[ids]=tukey(len(ids),.15)
    return w


def polarization_histories(t,fields,fc):
    n=len(t);dt=t[1]-t[0];freq=np.fft.rfftfreq(n,dt);U=np.fft.rfft(fields,axis=0);result=np.zeros((len(freq),fields.shape[1],2),complex);conditions=[]
    for j in np.flatnonzero((freq>=.6*fc)&(freq<=1.4*fc)):
        a,meta=polarization_filter(U[j],float(freq[j]));result[j]=a;conditions.append(meta['condition_number'])
    return np.fft.irfft(result,n=n,axis=0),dict(maximum_polarization_condition=max(conditions),band_hz=[.6*fc,1.4*fc],not_bidirectionally_separated=True)


def separate_band(t,x,fields,fc,*,end=None,cylindrical_origins=None,global_stride=8,reference_x_m=None,prior_rows=None):
    """Unaligned analysis-only modal spectra at the actual aperture center.

    No frequency-axis interpolation. Reconstruct only actual fitted FFT bins.
    Every bin, even one failing qualification, retains its flags and coefficients.
    """
    t=np.asarray(t);x=np.asarray(x);n=len(t);freq=np.fft.rfftfreq(n,t[1]-t[0]);window=analysis_window(t,end)
    reference=float(x.mean()) if reference_x_m is None else float(reference_x_m)
    if reference<x.min() or reference>x.max():raise ValueError('Reference coordinate must lie inside actual aperture; no extrapolation')
    U=np.fft.rfft(fields*window[:,None,None],axis=0);ids=np.flatnonzero((freq>=.6*fc)&(freq<=1.4*fc));spectra={m:np.zeros(len(freq),complex) for m in ('S0','A0')};back={m:np.zeros(len(freq),complex) for m in spectra}
    valid={m:np.zeros(len(freq),bool) for m in spectra};rows=[];warm=None;cache={float(r['frequency_hz']):r for r in (prior_rows or [])};reused=0;refitted=0;rejected=0
    # Gentle frequency-edge taper, disclosed and never applied to primary scores.
    band=tukey(len(ids),.2)
    amplitude_floor=max(float(np.max(np.linalg.norm(U[ids],axis=(1,2))))*1e-12,1e-290)
    for jj,j in enumerate(ids):
        if np.linalg.norm(U[j])<amplitude_floor:continue
        previous=cache.get(float(freq[j]));r=None;invalid=False
        if previous is not None and 'modes' in previous:
            count=sum(bool(v['present']) for v in previous['modes'].values())
            if count!=1 or previous.get('selected_branch_count')==1:
                # Only the nested one-mode selection changed. Independently
                # re-evaluate cached two-mode coefficients/residual on CURRENT
                # physical data before reuse; do not blindly trust a filename.
                a=np.asarray(previous['coefficients'],complex);E=basis_matrices(x,previous['k_rad_m'],cylindrical_origins=cylindrical_origins);w=np.sqrt(spatial_weights(x))
                if previous.get('selected_branch_count')==1:
                    active=next(v['branch_index'] for v in previous['modes'].values() if v['present']);keep=[2*active,2*active+1];a=a[keep];E=[v[:,keep] for v in E]
                prediction=evaluate(E,a)
                residual=float(np.linalg.norm((prediction-U[j])*w[:,None])/max(np.linalg.norm(U[j]*w[:,None]),1e-300))
                coefficients=np.column_stack([np.linalg.lstsq(E[c]*w[:,None],U[j,:,c]*w,rcond=1e-10)[0] for c in range(3)])
                if abs(residual-previous['residual_fraction'])>1e-8 or np.linalg.norm(coefficients-a)>1e-7*max(np.linalg.norm(a),1e-300):invalid=True;rejected+=1
                else:r=dict(previous,cache_revalidated_on_current_data=True,selected_branch_count=previous.get('selected_branch_count',2));reused+=1
        if r is None:
            r=fit_numerical_branches(x,U[j],float(freq[j]),warm=previous['k_rad_m'] if previous is not None else warm,global_search=invalid or (previous is None and jj%global_stride==0),cylindrical_origins=cylindrical_origins);refitted+=1
        if 'modes' not in r:continue
        warm=r['k_rad_m'] if r.get('selected_branch_count',2)==2 and r['status']!='unresolved' else None  # stale/degenerate warm starts produced coincident-k fits
        for m,component in (('S0',0),('A0',2)):
            v=r['modes'][m];k=v['k_rad_m'];shift=reference-x.mean()
            if cylindrical_origins is None:factor=np.exp(-1j*k*shift);reverse=np.exp(1j*k*shift)
            else:
                degree=1 if component==0 else 0
                factor=hankel2(degree,k*abs(reference-cylindrical_origins[0]))/hankel2(degree,k*abs(x.mean()-cylindrical_origins[0]))
                reverse=hankel2(degree,k*abs(reference-cylindrical_origins[1]))/hankel2(degree,k*abs(x.mean()-cylindrical_origins[1]))
            spectra[m][j]=v['forward_coefficient'][component]*factor*band[jj];back[m][j]=v['backward_coefficient'][component]*reverse*band[jj]
            valid[m][j]=v['status']=='conditional_mode'
        rows.append(r)
    output={}
    for m in spectra:
        y=np.fft.irfft(spectra[m],n=n);power=abs(spectra[m])**2;fraction=float(np.sum(power[valid[m]])/max(power.sum(),1e-300))
        center_band=(freq>=.8*fc)&(freq<=1.2*fc);gd=group_delay(freq[center_band],spectra[m][center_band])
        peak=packet_arrival(t,y,interval=(0.,end) if end else None)
        output[m]=dict(packet=peak,local_group_delay=gd,qualified_spectral_energy_fraction=fraction,
            status='conditional_mode_packet' if fraction>=.90 and peak['status']=='interior_peak' and not peak.get('packet_clipped',True) and not peak.get('multiple_comparable_packets',True) else 'unresolved',
            modal_history=y,forward_spectrum=spectra[m],backward_spectrum=back[m])
    return dict(modes=output,rows=rows,time_s=t,frequency_hz=freq,reference_x_m=reference,revalidated_cached_fits=reused,new_fits=refitted,rejected_cached_fits=rejected,
        transformations=dict(time_window_end_s=end,time_tukey_alpha=.15 if end else 0.,frequency_band_hz=[.6*fc,1.4*fc],frequency_tukey_alpha=.2,
            total_vector_spectrum_roundoff_cutoff_relative=1e-12,
            no_gain_phase_or_delay_alignment=True,not_used_for_primary_convergence=True),
        limitations='Local physical-component packet at aperture center. Full-record reflections, multiple path arrivals and oblique components can prevent identification; no source-to-mode flight-time claim.')
