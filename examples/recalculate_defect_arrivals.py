"""Saved-waveform analysis only; no propagation, fitting or production edits.

Reuse the qualified research Lamb profile above the original fd=0.25 helper
limit. The extension remains below fd=0.49. The existing adaptive packet picker
and all its windows, sampling and reliability checks are unchanged.
"""
import argparse,csv,hashlib,json,math
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import numpy as np
from traxis.config import Material
from traxis.dispersion import ModeVelocity,mode_velocity
from traxis.defect_accuracy import research_lamb_profile
from traxis import arrival


@lru_cache(maxsize=1024)
def extended_velocity(f,thickness,mode,material,derivative_fraction=1e-3):
    ct=material.bulk_speeds_m_s[1];fd=f*thickness/ct
    if not 1e-4<=fd<.49:raise ValueError('Arrival-only reference requires fd < 0.49')
    if fd<=.25 and (f*(1+derivative_fraction)*thickness/ct)<=.25:
        return mode_velocity(f,thickness,mode,material,derivative_fraction)
    profile=research_lamb_profile(f,thickness,mode,material);df=f*derivative_fraction
    kp=research_lamb_profile(f+df,thickness,mode,material).wavenumber_rad_m
    km=research_lamb_profile(f-df,thickness,mode,material).wavenumber_rad_m
    group=2*math.pi/((kp-km)/(2*df));k=profile.wavenumber_rad_m
    if not np.isfinite(group) or group<=0:raise ArithmeticError('Invalid reference group velocity')
    return ModeVelocity(mode,f,thickness,k,2*math.pi*f/k,group,2*math.pi/k)


@lru_cache(maxsize=128)
def extended_prediction(f,mode,distance,thickness,young,poisson,density,cycles):
    material=Material(young_pa=young,poisson=poisson,density_kg_m3=density)
    band=f*np.linspace(1-2/cycles,1+2/cycles,11)
    speeds=np.array([extended_velocity(float(v),thickness,mode,material).group_m_s for v in band])
    center=distance/extended_velocity(f,thickness,mode,material).group_m_s
    return center,float(np.min(distance/speeds)),float(np.max(distance/speeds)),float(np.max(speeds))


def verify_reference(cfg):
    m=Material(**cfg['host_material']);thickness=cfg['geometry']['thickness_m'];rows=[]
    for f in cfg['frequencies_hz']:
        for mode in ('S0','A0'):
            worst=0.;traction=0.;navier=0.
            for x in f*np.linspace(.6,1.4,11):
                a=extended_velocity(float(x),thickness,mode,m)
                b=extended_velocity(float(x),thickness,mode,m,.0005)
                worst=max(worst,abs(a.group_m_s/b.group_m_s-1))
                p=research_lamb_profile(float(x),thickness,mode,m);h=thickness/2
                traction=max(traction,float(np.linalg.norm(p.traction(np.array([-h,h])))/(m.young_pa*p.wavenumber_rad_m)))
                navier=max(navier,p.navier_relative_residual(np.linspace(-h,h,17)))
            if worst>1e-4 or traction>1e-9 or navier>1e-9:raise ArithmeticError('Extended analytical reference check failed')
            rows.append(dict(frequency_hz=f,mode=mode,band_group_derivative_relative_difference=worst,traction_relative_residual=traction,navier_relative_residual=navier))
    return rows


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()


def calculate(run,out):
    run=Path(run).resolve();out=Path(out).resolve()
    if out.is_relative_to(run):raise ValueError('Preserve original result archive; choose a separate analysis folder')
    if out.exists():raise FileExistsError('Preserve prior analysis; choose a new output folder')
    state=json.loads((run/'prepared.json').read_bytes());cfg=state['config'];old=json.loads((run/'all-results.json').read_bytes());verification=verify_reference(cfg)
    tx=np.array(next(p for p in cfg['ports'] if p['driven'])['center_xy_m']);g=cfg['geometry'];rows=[];sources={}
    images=[[-tx[0],tx[1]],[2*g['dimensions_m'][0]-tx[0],tx[1]],[tx[0],-tx[1]],[tx[0],2*g['dimensions_m'][1]-tx[1]]]
    # Temporary replacement is restricted to this single-process analysis.
    # It changes only analytical timing predictions, never waveforms or solver.
    with patch.object(arrival,'_prediction',extended_prediction):
        for f in cfg['frequencies_hz']:
            signals={}
            for mesh in cfg['meshes']:
                path=run/'runs'/mesh['id']/f'{f//1000}khz/waveforms.npz'
                with np.load(path,allow_pickle=False) as z:signals[mesh['id']]=(z['time_s'].copy(),z['voltage_v'].copy())
                sources[path.relative_to(run).as_posix()]=digest(path)
            for j,port in enumerate(cfg['ports']):
                if port['driven']:continue
                rx=np.array(port['center_xy_m']);settings=dict(distance_m=float(np.linalg.norm(tx-rx)),thickness_m=g['thickness_m'],material=Material(**cfg['host_material']),cycles=5,reflection_distance_m=min(float(np.linalg.norm(rx-v)) for v in images))
                for mode in ('S0','A0'):
                    picks={mesh:arrival.adaptive_packet(t,v[:,j],f,mode,**settings) for mesh,(t,v) in signals.items()}
                    ref=picks['fine'];candidate=picks['coarse'];difference=candidate['packet_peak_us']-ref['packet_peak_us'];error=100*abs(difference)/abs(ref['flight_us']) if ref['flight_us'] else None
                    reliable=ref['status']==candidate['status']=='localized_packet'
                    row=dict(frequency_hz=f,receiver=port['id'],mode=mode,fine_peak_us=ref['packet_peak_us'],coarse_peak_us=candidate['packet_peak_us'],coarse_minus_fine_us=difference,absolute_difference_us=abs(difference),error_percent=error,reliable=reliable,fine_status=ref['status'],coarse_status=candidate['status'],below_1_percent=error<1 if reliable and error is not None else None,fine=ref,coarse=candidate)
                    if f<=150000:
                        previous=next(x for x in old['comparisons'] if x['frequency_hz']==f)['ports'][port['id']]['arrivals'][mode]
                        if abs(row['error_percent']-previous['error_percent'])>1e-10 or row['reliable']!=previous['reliable']:raise ArithmeticError('Supported-band baseline arrivals changed')
                    rows.append(row)
    out.mkdir(parents=True)
    result=dict(rows=rows,analytical_verification=verification,original_run=str(run),source_waveform_sha256=sources,same_adaptive_packet_code=True,original_results_unchanged=True,new_simulations=0,phase_or_gain_or_delay_fitting=False,limitations='Theory-gated envelope-peak timing only; modes are not physically separated. Unreliable numbers are retained, not convergence passes. Same-mode edge-reflection limit does not exclude defect mode conversion or all mixed-mode paths.',reference_sources=['https://doi.org/10.3390/app13031706','traxis.defect_accuracy.research_lamb_profile'])
    (out/'arrival-results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    keys=['frequency_hz','receiver','mode','fine_peak_us','coarse_peak_us','coarse_minus_fine_us','absolute_difference_us','error_percent','reliable','fine_status','coarse_status','below_1_percent']
    with (out/'arrival-results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(rows)
    lines=['Saved-waveform coarse/fine arrival comparison. Lower error is better. Unreliable values are NOT convergence passes.','frequency Hz | mode | fine peak us | coarse peak us | absolute difference us | error % | reliable']
    for r in rows:lines.append(' | '.join(str(r[k]) for k in ('frequency_hz','mode','fine_peak_us','coarse_peak_us','absolute_difference_us','error_percent','reliable')))
    (out/'arrival-results.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();calculate(a.run,a.output)

if __name__=='__main__':main()
