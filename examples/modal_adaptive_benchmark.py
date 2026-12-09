"""Known-ground-truth benchmark of the adaptive S0/A0 pipeline (local, synthetic).

Uses the archived DRIVE signals (read-only) for realistic bursts, nonuniform
point sets, deliberately non-analytical numerical wavenumbers, cylindrical
spreading from declared origins, reflections, weak/absent modes, a defect-
converted S0->A0 packet, noise and spreading-model mismatch. Exactly the same
``analyze_region`` code path as the archived-data reprocessing.
No plate propagation, no remote operation.
"""
import argparse,json,time
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.signal import resample_poly
from traxis.modal_adaptive import (Origin,branch_basis,evaluate,aperture_energy,quiet_gap_window,end_taper_window,analyze_region,packets,
    estimator_summary,path_hypotheses,attribute,analytic_envelope)
from traxis.modal_arrival import polarization
from traxis.dispersion import wavenumber_rad_m

SCENARIOS={
 'baseline':dict(),
 'noise_1pct':dict(noise=.01),
 'noise_5pct':dict(noise=.05),
 'weak_S0':dict(aS=.05),
 'absent_S0':dict(aS=0.),
 'absent_A0':dict(aA=0.),
 'converted_S0_to_A0':dict(beta=.35),
 'strong_backward':dict(back=.5),
 'spreading_mismatch':dict(truth_origin=.15),
}


def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items() if not isinstance(x,np.ndarray) or x.ndim==0}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,(np.floating,np.integer)):return v.item()
    if isinstance(v,np.bool_):return bool(v)
    if isinstance(v,complex):return dict(real=v.real,imag=v.imag)
    return v


def synthesize(fc,source,dt,x,*,aS=1.,aA=None,back=.1,beta=0.,noise=0.,truth_origin=.25,seed=0,xref=.30):
    n=len(source);freq=np.fft.rfftfreq(n,dt);S=np.fft.rfft(source);rng=np.random.default_rng(seed)
    # Per-seed physical perturbations (so held-out seeds are genuinely different problems).
    fS,fA=rng.uniform(.995,1.02),rng.uniform(.975,1.);aA=rng.uniform(.6,1.2) if aA is None else aA;back*=rng.uniform(.5,1.5);beta*=rng.uniform(.7,1.3)
    kS=lambda f:fS*wavenumber_rad_m(f,.003175,'S0');kA=lambda f:fA*wavenumber_rad_m(f,.003175,'A0')  # non-analytical numerical branches
    fwd=Origin('cylindrical',truth_origin,1);bwd=Origin('cylindrical',.35,-1);c=float(x.mean());D=c-.15;D1=.265-.15
    U=np.zeros((len(freq),len(x),3),complex);truth={k:np.zeros(len(freq),complex) for k in ('S0','A0','A0_direct','A0_converted','S0_back','A0_back')}
    band=np.flatnonzero((freq>.3*fc)&(freq<min(1.9*fc,4.7e5)));from scipy.signal.windows import tukey;roll=dict(zip(band,tukey(len(band),.4)))  # smooth edges, below A1 cutoff
    for j in band:
        f=freq[j];ks,ka=kS(f),kA(f);pS=polarization(f,'S0');pA=polarization(f,'A0');pSb=polarization(f,'S0',angle_deg=180);pAb=polarization(f,'A0',angle_deg=180)
        sS=aS*np.exp(-1j*ks*D);sAd=aA*np.exp(-1j*ka*D);sAc=beta*np.exp(-1j*(ks*D1+ka*(D-D1)))
        # Reflection from the receiver-side scatterer (x=.3465) re-radiated backward.
        rS=back*aS*np.exp(-1j*ks*(.3465-.15+.3465-c));rA=back*aA*np.exp(-1j*ka*(.3465-.15+.3465-c))
        a=np.array([sS*pS,rS*pSb,(sAd+sAc)*pA,rA*pAb])*S[j]*roll[j];E=branch_basis(x,[ks,ka],[fwd,bwd],c);U[j]=evaluate(E,a)
        # Exact modal spectra at xref (same basis, evaluated at the reference).
        Er=branch_basis(np.array([xref]),[ks,ka],[fwd,bwd],c)
        truth['S0'][j]=Er[0][0,0]*a[0,0];truth['A0'][j]=Er[2][0,2]*a[2,2];truth['A0_direct'][j]=Er[2][0,2]*sAd*pA[2]*S[j]*roll[j];truth['A0_converted'][j]=Er[2][0,2]*sAc*pA[2]*S[j]*roll[j]
    fields=np.fft.irfft(U,n=n,axis=0)
    if noise:fields=fields+noise*np.sqrt(np.mean(fields**2))*rng.normal(size=fields.shape)
    return fields,{k:np.fft.irfft(v,n=n) for k,v in truth.items()},dict(kS=kS,kA=kA)


def run_case(args):
    fc,name,spec,seed,source,dt=args;tick=time.perf_counter();rng=np.random.default_rng(1000+seed)
    x=np.unique(np.round(np.r_[np.linspace(.2735,.3385,58)+rng.uniform(-3e-4,3e-4,58),.30],7));t=np.arange(len(source))*dt
    fields,truth,ks=synthesize(fc,source,dt,x,seed=seed,**spec);origins=[Origin('cylindrical',.25,1),Origin('cylindrical',.35,-1)]
    S=np.fft.rfft(source);speak=packets(t,source)[0]['time_s'];energy=aperture_energy(t,fields);rows={}
    for label,kw,band in (('independent',{},(.6,1.4)),('quietest',dict(tolerance=1.,floor=0.),(.6,1.4)),('wide_band',{},(.5,1.5))):
        win=quiet_gap_window(t,energy,taper_s=2/fc,**kw)
        if win['end_s'] is None:return dict(frequency_hz=fc,scenario=name,status='no_window')
        r=analyze_region(t,x,fields,fc,origins,reference_x_m=.30,window=end_taper_window(t,win['end_s'],2/fc),source_spectrum=S,source_peak_s=speak,window_end_s=win['end_s'],band=band)
        rows[label]=(win,r)
    win,r=rows['independent'];alt=rows['quietest'][1];wide=rows['wide_band'][1];f=np.fft.rfftfreq(len(t),dt);from scipy.signal.windows import tukey
    def banded(y):
        Y=np.fft.rfft(y);ids=np.flatnonzero((f>=.6*fc)&(f<=1.4*fc));Z=np.zeros_like(Y);Z[ids]=Y[ids]*tukey(len(ids),.2);return np.fft.irfft(Z,n=len(t))
    out=dict(frequency_hz=fc,scenario=name,seed=seed,window_end_s=win['end_s'],median_residual=r['median_residual'],elapsed_s=time.perf_counter()-tick,modes={})
    for m in ('S0','A0'):
        present=(spec.get('aS',1.) if m=='S0' else spec.get('aA',1.))>0;M=r['modes'][m]
        true_t=band_t=None
        if present:
            y=truth['A0_direct'] if m=='A0' else truth['S0'];p=packets(t,y,interval=(0,win['end_s']));true_t=p[0]['time_s'] if p else None
            q=packets(t,banded(y),interval=(0,win['end_s']));band_t=q[0]['time_s'] if q else None
        est={k:M[k] for k in ('E1_envelope_peak_s','E2_group_delay_peak_s','E3_track_s','E4_point_peak_s')};summ=estimator_summary(M,fc)
        e1=est['E1_envelope_peak_s'];deltas=[abs(v['modes'][m]['E1_envelope_peak_s']-e1) for v in (alt,wide) if e1 is not None and v['modes'][m]['E1_envelope_peak_s'] is not None]
        # Sensitivity-based half-width: window + band-definition variants and sampling floor.
        # Estimator spread is reported separately (E2..E4 are biased differently by definition).
        half=None if e1 is None else max([2e-9]+deltas)
        identified=M['status']=='identified_packet'
        # Compare the strongest identified forward packet to the DIRECT truth; with a
        # strong converted packet the strongest A0 packet may legitimately differ.
        errors={k:(None if (v is None or true_t is None) else v-true_t) for k,v in est.items()}
        out['modes'][m]=dict(present=present,identified=identified,true_s=true_t,true_banded_s=band_t,separation_only_error_s=None if (e1 is None or band_t is None) else e1-band_t,estimator_spread_s=summ['spread_s'],errors_s=errors,halfwidth_s=half,covered=None if (half is None or errors['E1_envelope_peak_s'] is None) else abs(errors['E1_envelope_peak_s'])<=half,
            qualified_fraction=M['qualified_spectral_energy_fraction'],mac=M['median_polarization_mac'],group_velocity=M['group_velocity'].get('group_velocity_m_s'),
            true_group_velocity=float(2*np.pi*2e3/((ks['kS'] if m=='S0' else ks['kA'])(fc+1e3)-(ks['kS'] if m=='S0' else ks['kA'])(fc-1e3))))
    if spec.get('beta'):
        # Path attribution with measured velocities, anchored at an exactly known upstream time.
        cS=r['modes']['S0']['group_velocity'];cA=r['modes']['A0']['group_velocity']
        if cS.get('group_velocity_m_s') and cA.get('group_velocity_m_s'):
            v={'S':(cS['group_velocity_m_s'],cS['one_sigma_m_s']),'A':(cA['group_velocity_m_s'],cA['one_sigma_m_s'])}
            tS=packets(t,truth['S0'])[0]['time_s']-.15/v['S'][0];tA=packets(t,truth['A0_direct'])[0]['time_s']-.15/v['A'][0]  # emission anchors
            h=[path_hypotheses((tA,.02e-6),v,[(.15,'A')],'A0->A0','direct'),path_hypotheses((tS,.02e-6),v,[(.115,'S'),(.035,'A')],'S0->A0@exit','converted')]
            tc=packets(t,truth['A0_converted'])[0]['time_s'];att=attribute(r['modes']['A0']['forward_packets'],h,minimum_tolerance_s=.25/fc)
            out['attribution']=dict(true_converted_s=tc,packets=[dict(time_s=p['time_s'],attribution=p['attribution'],labels=[c['label'] for c in p['candidates']]) for p in att])
    return clean(out)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,default=2);p.add_argument('--seed-offset',type=int,default=0);p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Fresh output folder required')
    a.output.mkdir(parents=True);src=np.load(a.run/'source-signals.npz',allow_pickle=False);H=json.loads((a.run/'prepared.json').read_bytes())['H_s'];dt=125e-9;down=round(dt/H)
    tasks=[]
    for fc in (50000,100000,150000,200000,250000,300000):
        s=resample_poly(src[f'forcing_{fc}_v'],1,down)[:2801]
        for name,spec in SCENARIOS.items():
            for seed in range(a.seed_offset,a.seed_offset+a.seeds):tasks.append((fc,name,spec,seed,s,dt))
    tick=time.perf_counter()
    with Pool(a.workers) as pool:results=pool.map(run_case,tasks,chunksize=1)
    (a.output/'benchmark.json').write_text(json.dumps(dict(scope=__doc__,seeds=list(range(a.seed_offset,a.seed_offset+a.seeds)),cases=results,elapsed_s=time.perf_counter()-tick,new_plate_steps=0,RunPod_operations=0),indent=1,allow_nan=False)+'\n')
    print('BENCHMARK COMPLETE',len(results),'cases',round(time.perf_counter()-tick,1),'s',flush=True)

if __name__=='__main__':main()
