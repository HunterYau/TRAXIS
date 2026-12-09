"""Additional independent mode absence, leakage, profile and combined controls."""
import argparse,json,time
from pathlib import Path
import numpy as np
from traxis.config import Material
from traxis.lamb_profiles import fundamental_profile
from traxis.spatial_dispersion_reference import modal_value
from traxis.modal_arrival import dictionary,polarization,packet_arrival,group_delay,packet_track
from traxis.modal_spatial import fit_numerical_branches,adaptive_fk_projection
from traxis.modal_pipeline import separate_band
from examples.qualify_modal_arrivals import clean,periodic_component
from examples.reprocess_modal_arrivals import local_velocity


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output
    if out.exists():raise FileExistsError('Use a fresh control archive')
    out.mkdir(parents=True);tick=time.perf_counter();profile_rows=[];detection=[];adaptive=[];combined=[];mat=Material()
    for thickness in (.003175,.001675):
        for f in np.arange(30000,420001,5000):
            profiles=[]
            for mode in ('S0','A0'):
                q=fundamental_profile(float(f),thickness,mode,mat);h=thickness/2;u=q.fields(np.array([-h,h]))[0];traction=np.linalg.norm(q.traction(np.array([-h,h])))/(mat.young_pa*q.wavenumber_rad_m)
                safe=modal_value(float(f),mode,fourier=True,order_z=5,z_knots=tuple(np.linspace(0,thickness,5)))
                profile_rows.append(dict(frequency_hz=int(f),thickness_m=thickness,mode=mode,traction_relative=traction,navier_relative=q.navier_relative_residual(np.linspace(-h,h,17)),SAFE_frequency_relative_error=safe['relative_frequency_error']))
    for f in (50000,150000,300000):
        for absent in ('S0','A0'):
            for noise in (.001,.03):
                for seed in range(8):
                    rng=np.random.default_rng(900+seed+f);x=np.sort(rng.uniform(.17,.23,45));ks=np.array([2*np.pi*f/5000,2*np.pi*f/2300]);coeff=np.array([1.,.2j,.8,.1j])
                    coeff[:2] = 0 if absent=='S0' else coeff[:2];coeff[2:] = 0 if absent=='A0' else coeff[2:]
                    truth=(dictionary(x,f,ks)@coeff).reshape(-1,3);y=truth+noise*(rng.normal(size=truth.shape)+1j*rng.normal(size=truth.shape));r=fit_numerical_branches(x,y,f)
                    present='A0' if absent=='S0' else 'S0'
                    detection.append(dict(frequency_hz=f,absent_mode=absent,noise=noise,seed=seed,false_identification=r['modes'][absent]['status']=='conditional_mode',
                        present_mode_identified=r['modes'][present]['status']=='conditional_mode',present_mode_k_error_rad_m=r['modes'][present]['k_rad_m']-ks[0 if present=='S0' else 1],selected_branch_count=r['selected_branch_count']))
                    t0=time.perf_counter();b=adaptive_fk_projection(x,y,f)
                    for mode,i in (('S0',0),('A0',1)):
                        expected=(dictionary(x,f,ks)[:,2*i:2*i+2]@coeff[2*i:2*i+2]).reshape(-1,3)
                        adaptive.append(dict(frequency_hz=f,mode=mode,absent=mode==absent,seed=seed,noise=noise,
                            reconstruction_error_relative=None if mode==absent else float(np.linalg.norm(b['components'][i]-expected)/np.linalg.norm(expected)),
                            leakage_relative_to_total=float(np.linalg.norm(b['components'][i])/np.linalg.norm(y)) if mode==absent else None,
                            condition_number=b['condition_number'],runtime_s=time.perf_counter()-t0))
        print('ABSENCE/FK CONTROLS',f,'complete',flush=True)
    # A known physical-polarization, artificially dispersed, overlapping packet
    # train. Exact ground-truth mode histories are kept separately from mixture.
    t=np.arange(2801)*125e-9;freq=np.fft.rfftfreq(len(t),t[1]-t[0]);rng=np.random.default_rng(483);x=np.sort(rng.uniform(.17,.23,45));ref=.2
    for fc in (50000,150000,300000):
        for reflection in (0.,.35):
            U=np.zeros((len(freq),len(x),3),complex);pure={m:np.zeros(len(freq),complex) for m in ('S0','A0')};band=(freq>=.6*fc)&(freq<=1.4*fc)
            for j in np.flatnonzero(band):
                f=float(freq[j]);G=np.exp(-.5*((f-fc)/(fc/8))**2)*np.exp(-2j*np.pi*f*40e-6)
                for mode,component in (('S0',0),('A0',2)):
                    k=2*np.pi*f/5000*1.13 if mode=='S0' else 2*np.pi*fc/2300*.89*np.sqrt(f/fc)
                    p=polarization(f,mode);back=polarization(f,mode,angle_deg=180.)
                    U[j]+=G*np.exp(-1j*k*(x-.15))[:,None]*p
                    U[j]+=reflection*G*np.exp(-2j*np.pi*f*35e-6)*np.exp(-1j*k*(.25-x))[:,None]*back
                    pure[mode][j]=G*np.exp(-1j*k*(ref-.15))*p[component]
            fields=np.fft.irfft(U,n=len(t),axis=0);sigma=.002*np.sqrt(np.mean(fields**2));fields+=sigma*rng.normal(size=fields.shape)
            t0=time.perf_counter();separated=separate_band(t,x,fields,fc,reference_x_m=ref)
            for mode in ('S0','A0'):
                true=np.fft.irfft(pure[mode],n=len(t));estimated=separated['modes'][mode];peak=packet_arrival(t,true);measured=estimated['packet']
                # Error is against the true isolated mode, never a shifted fit.
                combined.append(dict(frequency_hz=fc,mode=mode,reflection=reflection,true_packet_s=peak['time_s'],estimated_packet_s=measured['time_s'],
                    arrival_error_s=None if measured['time_s'] is None else measured['time_s']-peak['time_s'],status=estimated['status'],
                    waveform_relative_error=float(np.linalg.norm(estimated['modal_history']-true)/np.linalg.norm(true)),qualified_energy_fraction=estimated['qualified_spectral_energy_fraction'],
                    local_velocity=local_velocity(separated['rows'],fc,mode),runtime_two_modes_s=time.perf_counter()-t0))
            print('COMBINED KNOWN-GROUND-TRUTH',fc,reflection,'complete',flush=True)
    components=[periodic_component(f,m) for f in (50000,100000,150000,200000,250000,300000) for m in ('S0','A0')]
    summary=dict(absence_trials=len(detection),false_identifications=sum(r['false_identification'] for r in detection),present_mode_identifications=sum(r['present_mode_identified'] for r in detection),
        combined_max_arrival_error_s=max(abs(r['arrival_error_s']) for r in combined if r['arrival_error_s'] is not None),
        maximum_profile_traction_relative=max(r['traction_relative'] for r in profile_rows),maximum_profile_navier_relative=max(r['navier_relative'] for r in profile_rows),
        maximum_SAFE_frequency_relative_error=max(abs(r['SAFE_frequency_relative_error']) for r in profile_rows))
    result=dict(scope=__doc__,profiles=profile_rows,detection=detection,adaptive_fk=adaptive,combined=combined,components=components,summary=summary,elapsed_s=time.perf_counter()-tick,
        new_plate_steps=0,RunPod_operations=0,limitations='Combined tests are explicitly synthetic fields with known modes; component tests are small periodic elastic pencils. Neither is full-plate or PZT voltage validation.')
    (out/'results.json').write_text(json.dumps(clean(result),indent=2,allow_nan=False)+'\n');print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
