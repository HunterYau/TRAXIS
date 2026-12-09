"""Small, explicitly synthetic model-mismatch controls; no propagation solver."""
import argparse,json,time
from pathlib import Path
import numpy as np
from traxis.modal_arrival import dictionary,polarization,packet_track,continuous_wavelet_ridges
from traxis.modal_spatial import fit_numerical_branches
from examples.qualify_modal_arrivals import clean


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists():raise FileExistsError('Use a fresh control archive')
    args.output.mkdir(parents=True);rows=[];start=time.perf_counter()
    for f in (50000,100000,150000,200000,250000,300000):
        for case in ('SH_only','evanescent_only','S0_plus_SH','oblique_A0','short_aperture','noise_only'):
            rng=np.random.default_rng(274+f);x=np.sort(rng.uniform(.17,.23,45));ks=np.array([2*np.pi*f/5300*1.13,2*np.pi*f/2400*.89])
            true_modes=[]
            if case=='SH_only':y=np.exp(-1j*ks[0]*(x-.2))[:,None]*polarization(f,'SH0')
            elif case=='evanescent_only':y=np.exp(-250*(x-x.min()))[:,None]*np.array([1.,0.,.4j])
            elif case=='noise_only':y=rng.normal(size=(len(x),3))+1j*rng.normal(size=(len(x),3))
            elif case=='S0_plus_SH':
                true_modes=['S0'];y=(dictionary(x,f,ks)@np.array([1.,.2j,0.,0.])).reshape(-1,3)
                y+=.5*np.exp(-1j*ks[0]*1.7*(x-.2))[:,None]*polarization(f,'SH0')
            elif case=='oblique_A0':
                true_modes=['A0'];angle=45.;y=np.exp(-1j*ks[1]*np.cos(np.deg2rad(angle))*(x-.2))[:,None]*polarization(f,'A0',angle_deg=angle)
            else:
                true_modes=['S0','A0'];x=.2+(x-.2)/10;y=(dictionary(x,f,ks)@np.array([1.,.2j,.8,.2])).reshape(-1,3)
            y+=.001*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape));tick=time.perf_counter();r=fit_numerical_branches(x,y,f)
            accepted=[m for m,v in r.get('modes',{}).items() if v['status']=='conditional_mode']
            rows.append(dict(frequency_hz=f,case=case,true_modes=true_modes,accepted_modes=accepted,
                false_identifications=[m for m in accepted if m not in true_modes],missed_identifications=[m for m in true_modes if m not in accepted],
                aperture_m=float(np.ptp(x)),result=r,runtime_s=time.perf_counter()-tick))
    timing_controls=[];t=np.arange(2801)*125e-9;x=np.linspace(0.,.05,15)
    for f in (50000,150000,300000):
        for reflection in (0.,.6):
            for overlap in (False,True):
                for seed in range(4):
                    rng=np.random.default_rng(751+seed+f);tau=80e-6+rng.uniform(-50e-9,50e-9);speed=3100.;sigma=2/f
                    def packet(center):
                        v=t[:,None]-np.asarray(center);return np.exp(-(v/sigma)**2)*np.cos(2*np.pi*f*v+.7*(v/sigma)**2)
                    field=packet(tau+x/speed)+reflection*packet(tau+150e-6-x/speed)
                    if overlap:field+=.9*packet(tau+5e-6+x/2400.)
                    field+=.002*rng.normal(size=field.shape)
                    tick=time.perf_counter();track=packet_track(x,t,field);track_s=time.perf_counter()-tick
                    tick=time.perf_counter();ridges=continuous_wavelet_ridges(t,field[:,0],np.linspace(.8*f,1.2*f,7),count=1);ridge_s=time.perf_counter()-tick
                    estimate=None if not ridges else ridges[0]['points'][3]['time_s']
                    timing_controls.append(dict(frequency_hz=f,reflection=reflection,overlap=overlap,seed=seed,
                        true_packet_time_s=tau,true_group_speed_m_s=speed,track={k:v for k,v in track.items() if k!='peaks'},
                        speed_error_fraction=None if track['speed_m_s'] is None else track['speed_m_s']/speed-1,
                        ridge_time_error_s=None if estimate is None else estimate-tau,track_runtime_s=track_s,ridge_runtime_s=ridge_s))
    result=dict(rows=rows,timing_controls=timing_controls,elapsed_s=time.perf_counter()-start,new_plate_steps=0,RunPod_operations=0,
        limitations='Deliberately outside the two-axial-branch model. Misses can be a correct conservative rejection; acceptance does not validate propagation direction on a line.')
    (args.output/'results.json').write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(trials=len(rows),false_identifications=sum(len(r['false_identifications']) for r in rows),elapsed_s=result['elapsed_s'])),flush=True)


if __name__=='__main__':main()
