"""Assemble adaptive S0/A0 arrivals from saved task summaries (no refitting).

Reads ``state.json`` + saved modal histories, and the archived receiver
voltages READ-ONLY. Produces arrival tables with sensitivity-based
uncertainties, reliability classes, path attribution, voltage attribution and
coarse/fine discrepancies. Nothing here touches primary convergence metrics.

Uncertainty definition (NOT a calibrated confidence interval):
 u = max(2 ns sampling/interpolation floor, calibrated method floor (ground-truth p95), |common-window delta|,
         |quietest-window delta|, |wide-band delta|, margin-plateau half-range,
         |delta| of alternative spreading models that still identify the mode)
Reliability (tolerances in carrier periods T=1/fc):
 qualified   identified in primary AND every window/band variant, u<=0.1T,
             E3 track and E4 point estimators within 0.25T of E1 (E2 is a different
             quantity, group delay, and is reported not gated), not a weak mode
             (median power fraction >= 0.1), and the strongest packet is a uniquely
             attributed DIRECT or TRANSMITTED (same mode in/out) path
             (any class is capped at tentative when the k(f)-slope group velocity
             exceeds the bulk longitudinal speed or differs >15% from the packet track)
 conditional identified, u<=0.25T, no contradicting variant
 tentative   identified in primary only or larger sensitivity
 unresolved  otherwise (no arrival reported)
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from traxis.modal_adaptive import packets,path_hypotheses,attribute,analytic_envelope,group_delay
from traxis.dispersion import mode_velocity

TX,RX,DEF,RD,RP=.15,.35,.25,.015,.0035
NEAR,FAR=DEF-RD,DEF+RD
from traxis.config import Material
CL=Material().bulk_speeds_m_s[0]


def _clean(v):
    from examples.modal_adaptive_reprocess import clean
    return clean(v)


def load_state(out):return json.loads((Path(out)/'state.json').read_bytes())


def index(B):
    return {(r['mesh'],r['fc'],r['region'],r['model'],r['window'],tuple(r['band'])):r for r in B if r.get('status')=='complete'}


def mode_arrival(I,A,mesh,fc,region,primary,margin_n,mode,floor_periods=None):
    P=I.get((mesh,fc,region,primary,'independent',(.6,1.4)))
    if P is None:return dict(status='unresolved',reason='no primary product')
    M=P['modes'][mode];e1=M['E1_envelope_peak_s'];T=1/fc;sens={};lost=[]
    for label,key in (('common_window',(mesh,fc,region,primary,'common',(.6,1.4))),('quietest_window',(mesh,fc,region,primary,'quietest',(.6,1.4))),('wide_band',(mesh,fc,region,primary,'independent',(.5,1.5)))):
        V=I.get(key)
        if V is None:continue
        v=V['modes'][mode]
        if v['status']=='identified_packet' and v['E1_envelope_peak_s'] is not None and e1 is not None:sens[label]=abs(v['E1_envelope_peak_s']-e1)
        elif M['status']=='identified_packet':lost.append(label)
    series=[q['modes'][mode]['E1_envelope_peak_s'] for q in A if q['mesh']==mesh and q['fc']==fc and q['region']==region and q.get('status')=='complete' and q['margin_n']>=margin_n and q['modes'][mode]['status']=='identified_packet']
    if e1 is not None and len(series)>1:sens['margin_plateau']=float(np.ptp(series)/2)
    models={}
    for (m2,f2,r2,model,w2,b2),V in I.items():
        if (m2,f2,r2,w2,b2)!=(mesh,fc,region,'independent',(.6,1.4)) or model==primary:continue
        v=V['modes'][mode];ok=v['status']=='identified_packet' and (v['median_polarization_mac'] or 0)>=.9
        models[model]=dict(identified=ok,mac=v['median_polarization_mac'],E1_s=v['E1_envelope_peak_s'],median_residual=V['median_residual'],median_condition=V['median_condition'],
            k_at_fc=(v['group_velocity'] or {}).get('k_at_fc_rad_m'),delta_s=None if not ok or e1 is None or v['E1_envelope_peak_s'] is None else abs(v['E1_envelope_peak_s']-e1))
        if models[model]['delta_s'] is not None:sens[f'model_{model}']=models[model]['delta_s']
    if e1 is not None and floor_periods is not None:sens['calibrated_method_floor']=floor_periods/fc
    powers=[b['modes'][mode]['power'] for b in P['bins'] if .8*fc<=b['frequency_hz']<=1.2*fc and b['modes'][mode].get('power') is not None]
    power=float(np.median(powers)) if powers else None
    est={k:M[k] for k in ('E1_envelope_peak_s','E2_group_delay_peak_s','E3_track_s','E4_point_peak_s')}
    C=I.get((mesh,fc,region,primary,'common',(.6,1.4)));e1_common=C['modes'][mode]['E1_envelope_peak_s'] if C and C['modes'][mode]['status']=='identified_packet' else None
    vals=[v for v in est.values() if v is not None];spread=float(np.ptp(vals)) if len(vals)>1 else None
    u=max([2e-9]+list(sens.values())) if e1 is not None else None
    cg=dict(M['group_velocity'] or {});tr=M['track'] or {}
    # k(f)-slope velocity sanity: below bulk longitudinal speed and within 15% of the independent packet-track speed.
    if cg.get('group_velocity_m_s'):
        v=cg['group_velocity_m_s'];ts=tr.get('speed_m_s')
        cg['physically_consistent']=bool(v<CL and ts and abs(v/ts-1)<=.15)
        cg['consistency_check']=f"bulk longitudinal {CL:.0f} m/s; packet track {ts and round(ts)} m/s"
    return dict(mesh=mesh,frequency_hz=fc,region=region,mode=mode,identified=M['status']=='identified_packet',arrival_s=e1 if M['status']=='identified_packet' else None,
        uncertainty_halfwidth_s=u,sensitivities_s=sens,lost_in_variants=lost,estimators_s=est,estimator_spread_s=spread,model_comparison=models,
        group_delay=M['group_delay'],group_velocity=cg,track=tr,qualified_spectral_energy_fraction=M['qualified_spectral_energy_fraction'],median_polarization_mac=M['median_polarization_mac'],
        qualified_bins=M['qualified_bins'],band_bins=M['band_bins'],median_residual=P['median_residual'],median_heldout=P['median_heldout'],aperture_m=P['aperture_m'],points=P['points'],
        E1_common_window_s=e1_common,median_power_fraction=power,weak_mode_leakage_risk=bool(power is not None and power<.1),forward_packets=M['forward_packets'],backward_packets=M['backward_packets'],window_end_s=P['window_end_s'],margin_m=P['margin_m'],margin_n=margin_n,period_s=T)


def classify(r,path_status):
    if not r.get('identified') or r.get('arrival_s') is None:return 'unresolved'
    T=r['period_s'];u=r['uncertainty_halfwidth_s'];spread=r['estimator_spread_s']
    others=[v for k,v in r['estimators_s'].items() if k!='E1_envelope_peak_s' and k!='E2_group_delay_peak_s' and v is not None]
    agree=len(others)>=1 and all(abs(v-r['arrival_s'])<=.25*T for v in others)
    if (r.get('group_velocity') or {}).get('physically_consistent') is False:return 'tentative'  # slope/track speed unphysical or mutually inconsistent
    if u<=.1*T and not r['lost_in_variants'] and agree and path_status in ('direct','transmitted') and not r.get('weak_mode_leakage_risk'):return 'qualified'
    if u<=.25*T and not r['lost_in_variants'] and path_status in ('direct','transmitted','direct_overlap_risk','transmitted_overlap_risk','converted','converted_overlap_risk','unattributed'):return 'conditional'
    return 'tentative'


def velocities(arr,fc):
    """Measured intact group velocities (upstream preferred, independent of the downstream test)."""
    v={}
    for mode,key in (('S0','S'),('A0','A')):
        # Preference: upstream k(f) slope, upstream packet track, then downstream (crosses no defect but is the region under test).
        for region in ('upstream','downstream'):
            g=arr.get((region,mode),{}).get('group_velocity') or {};tr=arr.get((region,mode),{}).get('track') or {}
            # Physical gate: no Lamb-mode energy velocity exceeds the bulk longitudinal speed.
            if g.get('group_velocity_m_s') and g['group_velocity_m_s']<CL and g['one_sigma_m_s']<=.05*g['group_velocity_m_s']:
                v[key]=(g['group_velocity_m_s'],max(g['one_sigma_m_s'],.005*g['group_velocity_m_s']));v[key+'_source']=f'{region} k(f) slope';break
            if tr.get('speed_m_s') and tr['speed_m_s']<CL and all(q>0 for q in tr['slope_95_s_m']):
                lo,hi=1/tr['slope_95_s_m'][1],1/tr['slope_95_s_m'][0];sigma=(hi-lo)/3.92
                if sigma<=.05*tr['speed_m_s']:v[key]=(tr['speed_m_s'],max(sigma,.005*tr['speed_m_s']));v[key+'_source']=f'{region} packet track (kinematic, independent of k(f))';break
    for mode,key in (('S0','St'),('A0','At')):
        c=mode_velocity(float(fc),.001675,mode).group_m_s;v[key]=(c,.05*c);v[key+'_source']='analytical 1.675 mm thin-floor group velocity, 5% declared sigma'
    return v


def hypotheses(arr,v,fc):
    H={'upstream_forward':[],'upstream_backward':[],'downstream_forward':[],'downstream_backward':[],'receiver':[]}
    up={m:arr.get(('upstream',m)) for m in ('S0','A0')};dn={m:arr.get(('downstream',m)) for m in ('S0','A0')}
    def anchor(r):return (r['arrival_s'],max(r['uncertainty_halfwidth_s'],2e-9)) if r and r.get('arrival_s') is not None else None
    keys={'S0':'S','A0':'A'}
    for a in ('S0','A0'):
        ka=keys[a];an=anchor(up[a])
        if an is None or ka not in v:continue
        emit=(an[0]-(.20-TX)/v[ka][0],np.hypot(an[1],(.20-TX)*v[ka][1]/v[ka][0]**2))
        for c in ('S0','A0'):
            kc=keys[c]
            if kc not in v:continue
            H['upstream_forward'].append(path_hypotheses(emit,v,[(TX,ka),(.20,kc)],f'{a}->edge(x=0)->{c}','edge_reflected'))
            H['upstream_backward'].append(path_hypotheses(an,v,[(NEAR-.20,ka),(NEAR-.20,kc)],f'{a}->defect near wall->{c}','defect_reflected'))
            for b in ('S0','A0'):
                H['upstream_backward'].append(path_hypotheses(an,v,[(NEAR-.20,ka),(2*(FAR-NEAR),keys[b]+'t'),(NEAR-.20,kc)],f'{a}->{b}(floor)->far wall->{c}','defect_reflected'))
                kind='direct' if a==b==c else 'converted'
                H['downstream_forward'].append(path_hypotheses(an,v,[(NEAR-.20,ka),(FAR-NEAR,keys[b]+'t'),(.30-FAR,kc)],f'{a}->{b}(floor)->{c}',kind))
                H['receiver'].append(path_hypotheses(an,v,[(NEAR-.20,ka),(FAR-NEAR,keys[b]+'t'),(RX-FAR,kc)],f'{a}->{b}(floor)->{c} [upstream-propagated]',kind))
            H['downstream_forward'].append(path_hypotheses(emit,v,[(TX,ka),(.30,kc)],f'{a}->edge(x=0)->{c}','edge_reflected'))
    for a in ('S0','A0'):
        an=anchor(dn[a]);ka=keys[a]
        if an is None or ka not in v:continue
        for c in ('S0','A0'):
            kc=keys[c]
            if kc not in v:continue
            H['downstream_backward'].append(path_hypotheses(an,v,[(RX-RP-.30,ka),(RX-RP-.30,kc)],f'{a}->receiver PZT->{c}','receiver_reflected'))
            H['downstream_backward'].append(path_hypotheses(an,v,[(.5-.30,ka),(.5-.30,kc)],f'{a}->edge(x=500mm)->{c}','edge_reflected'))
        H['receiver'].append(path_hypotheses(an,v,[(RX-.30,ka)],f'{a} downstream-measured -> receiver centre','direct_measured_anchor'))
    return H


def _ends(label):
    parts=[q.split('(')[0].split()[0] for q in label.replace('[upstream-propagated]','').split('->')];return parts[0],parts[-1]


def path_status_of(attributed,mode):
    """Direct/transmitted/converted/reflected status of the strongest forward packet.

    Hypotheses that enter AND leave the defect in the same mode, differing only in
    the floor mode, are one TRANSMITTED arrival (floor path unresolved, cannot be
    separated by 5-cycle bursts); only S0<->A0 changes count as conversion overlap.
    """
    if not attributed:return 'no_packet'
    p=attributed[0];same=lambda labels:labels and all(_ends(q)==(mode,mode) for q in labels)
    if p['attribution']=='overlapping_paths' and same([c['label'] for c in p['candidates']]):return 'transmitted'
    if p['attribution']=='attributed_overlap_risk' and same(p.get('overlap_risk_labels',[])+[p['candidates'][0]['label']]):
        return 'direct' if 'floor' not in p['candidates'][0]['label'] else 'transmitted'
    if p['attribution'] in ('attributed','attributed_overlap_risk'):
        c=p['candidates'][0];kind='direct' if c['kind'] in ('direct','direct_measured_anchor') and (c['label'].endswith(mode) or mode in c['label']) else c['kind']
        if kind=='direct' and 'floor' in c['label']:kind='transmitted'
        return kind if p['attribution']=='attributed' else kind+'_overlap_risk'
    return p['attribution']


def assemble(run,out,calibration=None):
    run=Path(run);out=Path(out);state=load_state(out);cal=json.loads(Path(calibration).read_bytes()) if calibration else None;floors=(cal or {}).get('floors_periods',{});fs=state['frequencies'];I=index(state['B']);A=state['A']
    margins={(m['fc'],m['region']):m for m in state['margins']};primary={'upstream':'source-defect','downstream':'defect-receiver'}
    arrivals=[];paths=[];voltage=[];discrepancies=[]
    for fc in fs:
        for mesh in ('coarse','fine'):
            arr={}
            for region in ('upstream','downstream'):
                for mode in ('S0','A0'):arr[region,mode]=mode_arrival(I,A,mesh,fc,region,primary[region],margins[fc,region]['multiple'],mode,floors.get(str(fc)))
            v=velocities(arr,fc);H=hypotheses(arr,v,fc)
            for region in ('upstream','downstream'):
                for mode in ('S0','A0'):
                    r=arr[region,mode];tol=.25/fc
                    fwd=[p for p in r.get('forward_packets',[]) if p['time_s']<=r.get('window_end_s',np.inf)]
                    # Upstream forward: the earliest strong packet is the direct path unless an edge-reflection hypothesis claims it.
                    hyp=H[f'{region}_forward']+([dict(label=f'{mode} direct from actuator',kind='direct',time_s=r['arrival_s'],one_sigma_s=r['uncertainty_halfwidth_s'] or 2e-9,segments=[])] if region=='upstream' and r.get('arrival_s') else [])
                    hyp=[h for h in hyp if h['label'].endswith(mode) or h['kind']=='direct' and mode in h['label']]
                    af=attribute(fwd,hyp,minimum_tolerance_s=tol);ab=attribute(r.get('backward_packets',[]),[h for h in H[f'{region}_backward'] if h['label'].endswith(mode)],minimum_tolerance_s=tol)
                    status=path_status_of(af,mode) if r.get('arrival_s') is not None else 'unresolved'
                    r['path_status']=status;r['reliability']=classify(r,status)
                    for direction,lst in (('forward',af),('backward',ab)):
                        for p in lst:paths.append(dict(mesh=mesh,frequency_hz=fc,region=region,mode=mode,direction=direction,time_s=p['time_s'],relative_amplitude=p['relative_amplitude'],fwhm_s=p['fwhm_s'],clipped=p['clipped'],
                            attribution=p['attribution'],labels=[c['label'] for c in p['candidates']],kinds=[c['kind'] for c in p['candidates']],differences_s=[c['difference_s'] for c in p['candidates']],tolerances_s=[c['tolerance_s'] for c in p['candidates']]))
                    arrivals.append(r)
            # ---- voltage: mechanically timed attribution at the receiver PZT
            with np.load(run/'runs'/mesh/f'{fc//1000}khz/waveforms.npz',allow_pickle=False) as z:tv=z['time_s'];vv=z['voltage_v'];rx=vv[:,1].copy();drive=vv[:,0].copy()
            vp=packets(tv,rx,relative_height=.1);rh=[]
            for h in H['receiver']:
                c=h['label'].split('->')[-1].split()[0] if 'floor' in h['label'] else h['label'].split()[0]
                kc={'S0':'S','A0':'A'}.get(c)
                if kc and kc in v:rh.append(dict(h,mode=c,footprint_s=RP/v[kc][0]))
            att=[]
            for p in vp:
                cand=[h for h in rh if abs(p['time_s']-h['time_s'])<=max(3*h['one_sigma_s'],.25/fc+h['footprint_s'])]
                modes=sorted({h['mode'] for h in cand});inside=[h for h in rh if abs(p['time_s']-h['time_s'])<=.5*p['fwhm_s']]
                status='no_mechanical_hypothesis' if not cand else 'overlapping_modes' if len({h['mode'] for h in inside})>1 else 'mode_timed' if len(modes)==1 else 'ambiguous_modes'
                att.append(dict(time_s=p['time_s'],relative_amplitude=p['relative_amplitude'],fwhm_s=p['fwhm_s'],clipped=p['clipped'],status=status,mode=modes[0] if status=='mode_timed' else None,
                    candidates=[dict(label=h['label'],kind=h['kind'],predicted_s=h['time_s'],difference_s=p['time_s']-h['time_s'],sigma_s=h['one_sigma_s']) for h in cand]))
            f=np.fft.rfftfreq(len(tv),tv[1]-tv[0]);V=np.fft.rfft(rx);S=np.fft.rfft(drive);band=(f>=.8*fc)&(f<=1.2*fc);good=band&(abs(S)>abs(S).max()*1e-4)
            first={}
            for mode in ('S0','A0'):
                c=[q for q in att if q['status']=='mode_timed' and q['mode']==mode]
                first[mode]=min(c,key=lambda q:q['time_s']) if c else None
            voltage.append(dict(mesh=mesh,frequency_hz=fc,packets=att,first_mode_timed={m:(None if q is None else dict(time_s=q['time_s'],relative_amplitude=q['relative_amplitude'],best=min(q['candidates'],key=lambda c:abs(c['difference_s'])))) for m,q in first.items()},
                composite_source_relative_group_delay=group_delay(f[good],V[good]/S[good]),sample_interval_s=float(tv[1]-tv[0]),velocities={k:list(x) if isinstance(x,tuple) else x for k,x in v.items()},
                definition='Voltage envelope packet whose time uniquely matches mechanically measured S0/A0 propagation to the receiver centre; NOT a modal decomposition of the scalar voltage. Differences include unknown PZT transfer delay.'))
    for fc in fs:
        for region in ('upstream','downstream'):
            for mode in ('S0','A0'):
                c=next(r for r in arrivals if (r.get('mesh'),r.get('frequency_hz'),r.get('region'),r.get('mode'))==('coarse',fc,region,mode));f_=next(r for r in arrivals if (r.get('mesh'),r.get('frequency_hz'),r.get('region'),r.get('mode'))==('fine',fc,region,mode))
                d=dict(frequency_hz=fc,region=region,mode=mode,coarse_reliability=c.get('reliability'),fine_reliability=f_.get('reliability'))
                if c.get('arrival_s') is not None and f_.get('arrival_s') is not None:
                    u=float(np.hypot(c['uncertainty_halfwidth_s'],f_['uncertainty_halfwidth_s']));dt=c['arrival_s']-f_['arrival_s']
                    gc=(c['group_velocity'] or {}).get('group_velocity_m_s');gf=(f_['group_velocity'] or {}).get('group_velocity_m_s');kc=(c['group_velocity'] or {}).get('k_at_fc_rad_m');kf=(f_['group_velocity'] or {}).get('k_at_fc_rad_m')
                    cc=c.get('E1_common_window_s');fc_=f_.get('E1_common_window_s')
                    d.update(coarse_minus_fine_common_window_s=None if cc is None or fc_ is None else cc-fc_)
                    d.update(coarse_minus_fine_s=dt,combined_halfwidth_s=u,resolved_difference=bool(abs(dt)>u),difference_periods=dt*fc,
                        coarse_minus_fine_group_velocity_m_s=None if not (gc and gf) else gc-gf,coarse_minus_fine_k_rad_m=None if not (kc and kf) else kc-kf)
                discrepancies.append(d)
    return dict(arrivals=arrivals,paths=paths,voltage=voltage,discrepancies=discrepancies,margins=state['margins'],windows=state['windows'],decay=state['decay'],thin_decay=state['thin'],inventory=state['inventory'],
        uncertainty_definition=__doc__,calibration=None if cal is None else dict(source=str(calibration),floors_periods=floors,heldout_coverage=cal['heldout']['coverage_with_floor'],heldout_false_detections=[cal['heldout']['false_detections'],cal['heldout']['absent_modes']],heldout_missed=[cal['heldout']['missed'],cal['heldout']['present_modes']]))


def write_tables(report,out):
    out=Path(out);us=lambda v:None if v is None else round(v*1e6,4)
    with (out/'arrivals.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['mesh','frequency_hz','region','mode','reliability','path_status','arrival_us','uncertainty_halfwidth_us','E1_us','E2_groupdelay_peak_us','E3_track_us','E4_point_us','estimator_spread_us',
            'source_relative_group_delay_us','group_velocity_m_s','group_velocity_1sigma','k_at_fc_rad_m','qualified_energy_fraction','median_MAC','median_residual','median_heldout','window_end_us','margin_mm','aperture_mm','lost_in_variants','sensitivities_us'])
        for r in report['arrivals']:
            if 'mesh' not in r:continue
            e=r['estimators_s'];g=r['group_velocity'] or {};gd=r['group_delay'] or {}
            w.writerow([r['mesh'],r['frequency_hz'],r['region'],r['mode'],r['reliability'],r['path_status'],us(r['arrival_s']),us(r['uncertainty_halfwidth_s']),us(e['E1_envelope_peak_s']),us(e['E2_group_delay_peak_s']),us(e['E3_track_s']),us(e['E4_point_peak_s']),us(r['estimator_spread_s']),
                us(gd.get('delay_s')),g.get('group_velocity_m_s'),g.get('one_sigma_m_s'),g.get('k_at_fc_rad_m'),r['qualified_spectral_energy_fraction'],r['median_polarization_mac'],r['median_residual'],r['median_heldout'],us(r['window_end_s']),
                None if r['margin_m'] is None else round(r['margin_m']*1e3,3),None if not r['aperture_m'] else [round(q*1e3,2) for q in r['aperture_m']],';'.join(r['lost_in_variants']),json.dumps({k:us(v) for k,v in r['sensitivities_s'].items()})])
    with (out/'discrepancies.csv').open('w',newline='') as f:
        w=csv.writer(f);keys=['frequency_hz','region','mode','coarse_reliability','fine_reliability','coarse_minus_fine_s','coarse_minus_fine_common_window_s','combined_halfwidth_s','resolved_difference','difference_periods','coarse_minus_fine_group_velocity_m_s','coarse_minus_fine_k_rad_m'];w.writerow(keys)
        for d in report['discrepancies']:w.writerow([d.get(k) for k in keys])
    with (out/'paths.csv').open('w',newline='') as f:
        w=csv.writer(f);keys=['mesh','frequency_hz','region','mode','direction','time_s','relative_amplitude','fwhm_s','clipped','attribution','labels','kinds','differences_s','tolerances_s'];w.writerow(keys)
        for d in report['paths']:w.writerow([json.dumps(d[k]) if isinstance(d[k],list) else d[k] for k in keys])
    with (out/'voltage.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['mesh','frequency_hz','packet_us','relative_amplitude','fwhm_us','status','mode','best_hypothesis','predicted_us','difference_us'])
        for v in report['voltage']:
            for p in v['packets']:
                b=min(p['candidates'],key=lambda c:abs(c['difference_s'])) if p['candidates'] else None
                w.writerow([v['mesh'],v['frequency_hz'],us(p['time_s']),round(p['relative_amplitude'],4),us(p['fwhm_s']),p['status'],p['mode'],None if b is None else b['label'],None if b is None else us(b['predicted_s']),None if b is None else us(b['difference_s'])])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--calibration',type=Path);a=p.parse_args()
    report=assemble(a.run,a.output,a.calibration);prior=json.loads((a.output/'results.json').read_bytes()) if (a.output/'results.json').exists() else {}
    for k in ('input_sha256_before','input_sha256_after','inputs_unchanged','elapsed_s','new_plate_steps','RunPod_operations','scope'):
        if k in prior:report[k]=prior[k]
    (a.output/'results.json').write_text(json.dumps(_clean(report),indent=1,allow_nan=False)+'\n');write_tables(_clean(report),a.output);print('ASSEMBLED',flush=True)

if __name__=='__main__':main()
