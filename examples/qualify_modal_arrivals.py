"""Seeded local analytical/synthetic and independent periodic-component checks."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from traxis.config import Material
from traxis.modal_arrival import (dictionary,polarization,fit_spatial_modes,spatial_spectrum,packet_arrival,matched_delay,morlet_ridge,group_delay,matched_pursuit,polarization_filter,packet_track,bootstrap_timing,continuous_wavelet_ridges)
from traxis.modal_spatial import fit_numerical_branches,directional_scan


def clean(value):
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,complex):return dict(real=value.real,imag=value.imag)
    if isinstance(value,float) and not np.isfinite(value):return None
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    return value


def periodic_component(f,mode):
    """One consistent elastic Bloch cell, analytically evolved eigenmode.

    It is not a finite-plate run, not an experimentally calibrated waveform,
    and not just an analytical Lamb profile sampled by the fitting dictionary.
    """
    from traxis.spatial_dispersion_reference import line_forms,bloch_line,fourier_line,pencil,target_profile
    from traxis.dispersion import wavenumber_rad_m
    mat=Material();k=wavenumber_rad_m(f,.003175,mode,mat);width=.0025;lines=[bloch_line(2,width,k),fourier_line(0.),line_forms(2,(0.,.0015,.003175))]
    K,M,shape,_=pencil(lines,mat);values,V=eigh(K,M);p=target_profile(f,.003175,mode,mat,k,0.,lines);weights=abs(V.conj().T@(M@p))**2/np.vdot(p,M@p).real;j=int(np.argmax(weights))
    v=V[:,j].reshape(3,*shape);surface=v[:,:,0,-1].T;cells=24;x=np.concatenate([i*width+lines[0][3] for i in range(cells)])
    y=np.concatenate([surface.conj()*np.exp(-1j*k*i*width) for i in range(cells)])
    actual=float(np.sqrt(values[j])/(2*np.pi));r=fit_numerical_branches(x,y,actual)
    return dict(requested_frequency_hz=f,actual_numerical_frequency_hz=actual,true_bloch_k_rad_m=k,mode=mode,component_dofs=len(K),
        eigen_residual=float(np.linalg.norm(K@V[:,j]-values[j]*M@V[:,j])/np.linalg.norm(K@V[:,j])),fit=r,
        scope='Small periodic elastic cell and exact single-eigenmode evolution; no plate transient or receiver-voltage qualification')


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--seeds',type=int,default=8);parser.add_argument('--seed-offset',type=int,default=100);args=parser.parse_args();out=args.output
    if out.exists():raise FileExistsError('Preserve prior benchmark; use a fresh folder')
    out.mkdir(parents=True);start=time.perf_counter();spectral=[];timing=[];polarization_rows=[]
    for f in (50000,150000,300000):
        for amplitude in (0.,.01,1.):
            for reflected in (0.,.3):
                for noise in (.001,.03):
                    for seed in range(args.seeds):
                        rng=np.random.default_rng(args.seed_offset+seed+int(f)+int(100*amplitude));x=np.sort(rng.uniform(.17,.23,45));k=np.array([2*np.pi*f/5300*1.13,2*np.pi*f/2400*.89])
                        coeff=np.array([amplitude*np.exp(.4j),amplitude*reflected*np.exp(-.6j),1+.2j,reflected*.7j]);y=(dictionary(x,f,k)@coeff).reshape(-1,3);y+=noise*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
                        for name,method in (('fixed_polarization_spatial_fit',fit_spatial_modes),('free_numerical_branch_fit',fit_numerical_branches)):
                            tick=time.perf_counter();r=method(x,y,f)
                            if 'modes' in r:
                                item=r['modes']['S0'];present=item['present'];identified=item['status']=='conditional_mode';ks=item['k_rad_m'];half=item['conditional_95_k_halfwidth_rad_m']
                            else:present=r['mode_present'][0];identified=present and r['status']=='conditional_spatial_fit';ks=r['k_rad_m'][0];half=None
                            spectral.append(dict(method=name,frequency_hz=f,amplitude=amplitude,reflection=reflected,noise=noise,seed=seed,
                                S0_detected=bool(present),S0_identified=bool(identified),S0_k_error_rad_m=float(ks-k[0]),conditional_k_ci_covers=None if half is None or amplitude==0 else abs(ks-k[0])<=half,
                                residual_fraction=r['residual_fraction'],runtime_s=time.perf_counter()-tick))
                        # Independent NUDFT baseline: cannot eliminate a backward-mode alias.
                        grid=np.linspace(5,2400,600);tick=time.perf_counter();score=spatial_spectrum(x,y,f,grid,mode='S0');estimated=grid[np.argmax(score)]
                        spectral.append(dict(method='nonuniform_fk_peak',frequency_hz=f,amplitude=amplitude,reflection=reflected,noise=noise,seed=seed,
                            S0_detected=None,S0_identified=False,S0_k_error_rad_m=float(estimated-k[0]),conditional_k_ci_covers=None,residual_fraction=None,runtime_s=time.perf_counter()-tick))
                        a,meta=polarization_filter(y,f);truth=coeff[0]*np.exp(-1j*k[0]*(x-x.mean()))
                        polarization_rows.append(dict(frequency_hz=f,amplitude=amplitude,reflection=reflected,noise=noise,seed=seed,
                            error_fraction=float(np.linalg.norm(a[:,0]-truth)/max(np.linalg.norm(truth),1e-300)) if amplitude else None,
                            leakage_into_absent_S0_rms=float(np.linalg.norm(a[:,0])/np.sqrt(len(x))) if amplitude==0 else None,condition=meta['condition_number']))
        print('SPECTRAL BENCHMARK',f,'complete',flush=True)
    t=np.arange(3500)*1e-7
    for f in (50000,150000,300000):
        for separation in (5e-6,30e-6):
            for reflection in (0.,.6):
                for seed in range(args.seeds):
                    rng=np.random.default_rng(args.seed_offset+seed+int(f));shift=rng.uniform(-5e-8,5e-8);tau=80e-6+shift;sigma=2/f
                    make=lambda center,chirp:np.exp(-((t-center)/sigma)**2)*np.cos(2*np.pi*f*(t-center)+chirp*((t-center)/sigma)**2)
                    noise=.01*rng.normal(size=len(t));isolated=make(tau,.7);other=.9*make(tau+separation,-.4);y=isolated+other+reflection*make(tau+90e-6,.7)+noise
                    reference=make(60e-6,.7);true=packet_arrival(t,isolated)['time_s'];tick=time.perf_counter()
                    estimators={'raw_envelope':lambda v:packet_arrival(t,v),'CWT_carrier_ridge':lambda v:morlet_ridge(t,v,[f])[0],
                        'dispersion_matched_filter':lambda v:matched_delay(t,v,reference)}
                    for name,estimator in estimators.items():
                        tick=time.perf_counter();r=estimator(y);runtime=time.perf_counter()-tick
                        value=r['time_s'];value=value+60e-6 if name=='dispersion_matched_filter' and value is not None else value
                        interval=None;covers=None
                        if seed<2:
                            ci=bootstrap_timing(t,y,estimator,noise,draws=64,seed=seed+144)
                            if ci['interval_s'] is not None:
                                interval=np.asarray(ci['interval_s'])+(60e-6 if name=='dispersion_matched_filter' else 0);covers=bool(interval[0]<=true<=interval[1])
                        timing.append(dict(method=name,frequency_hz=f,separation_s=separation,reflection=reflection,seed=seed,
                            error_s=None if value is None else value-true,status=r['status'],runtime_s=runtime,conditional_timing_interval_s=interval,conditional_timing_ci_covers=covers))
                    tick=time.perf_counter()
                    pursuit=matched_pursuit(y,{'S0_known':reference,'A0_known':make(60e-6,-.4)},max_atoms=4)
                    atoms=[a for a in pursuit['atoms'] if a['label']=='S0_known'];value=60e-6+atoms[0]['lag_samples']*(t[1]-t[0]) if atoms else None
                    timing.append(dict(method='dispersion_matching_pursuit',frequency_hz=f,separation_s=separation,reflection=reflection,seed=seed,
                        error_s=None if value is None else value-true,status=pursuit['status'],runtime_s=time.perf_counter()-tick,conditional_timing_interval_s=None,conditional_timing_ci_covers=None))
        print('TIMING BENCHMARK',f,'complete',flush=True)
    # Phase-slope tests with known offsets, deliberate dispersion and multipath.
    delay=[];f=np.linspace(30000,420000,151)
    for tau in (17.237e-6,54.791e-6,110.125e-6):
        for chirp in (0.,1e-10):
            phase=-2*np.pi*f*tau-chirp*(f-f.mean())**2
            r=group_delay(f,np.exp(1j*phase));delay.append(dict(true_center_delay_s=tau,chirp=chirp,result=r,error_s=r['delay_s']-tau))
    components=[periodic_component(f,m) for f in (50000,100000,150000,200000,250000,300000) for m in ('S0','A0')]
    summary=[]
    for method in sorted({r['method'] for r in spectral}):
        rows=[r for r in spectral if r['method']==method];nonnull=[r for r in rows if r['amplitude']==1.];absent=[r for r in rows if r['amplitude']==0.];ci=[r for r in nonnull if r['conditional_k_ci_covers'] is not None]
        summary.append(dict(method=method,trials=len(rows),strong_mode_median_abs_k_error_rad_m=float(np.median([abs(r['S0_k_error_rad_m']) for r in nonnull])),
            false_identification_rate=float(np.mean([r['S0_identified'] for r in absent])),strong_mode_identification_rate=float(np.mean([r['S0_identified'] for r in nonnull])),
            conditional_interval_coverage=None if not ci else float(np.mean([r['conditional_k_ci_covers'] for r in ci])),median_runtime_s=float(np.median([r['runtime_s'] for r in rows]))))
    result=dict(scope=__doc__,spectral=spectral,polarization=polarization_rows,timing=timing,group_delay=delay,components=components,summary=summary,
        elapsed_s=time.perf_counter()-start,full_plate_steps=0,RunPod_operations=0,
        limitations='Synthetic independent-noise confidence coverage is not universal coverage for deterministic plate-model bias. Known templates make matching tests optimistic; no experimental or full-plate validation implied.')
    (out/'results.json').write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
