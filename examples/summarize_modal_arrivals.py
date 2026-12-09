"""Archive tables/figures from existing modal postprocessing; no solver calls."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from examples.qualify_modal_arrivals import clean


def csv_file(path,rows):
    with path.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()})


def mechanical_rows(report):
    rows=[];variants=[];branches=[]
    for row in report['rows']:
        for mode in ('S0','A0'):
            candidates=[]
            for product in row['products']:
                item=next(v for v in product['modes'] if v['mode']==mode)
                gd=item['source_relative_group_delay'];velocity=item['local_velocity']
                variant=dict(mesh=row['mesh'],frequency_khz=row['frequency_hz']/1000,region=row['region'],mode=mode,
                    reference_x_mm=row['reference_x_m']*1000,model=product['model'],window_end_us=product['end_s']*1e6,
                    status=item['status'],diagnostic_peak_us=None if item['packet'].get('time_s') is None else item['packet']['time_s']*1e6,
                    packet_clipped=item['packet'].get('packet_clipped'),multiple_packets=item['packet'].get('multiple_comparable_packets'),
                    qualified_displacement_spectral_fraction=item['qualified_spectral_energy_fraction'],
                    source_relative_group_delay_us=None if gd.get('delay_s') is None else gd['delay_s']*1e6,
                    group_delay_conditional_95_halfwidth_us=None if gd.get('conditional_95_halfwidth_s') is None else gd['conditional_95_halfwidth_s']*1e6,
                    group_delay_status=gd['status'],local_group_speed_m_s=velocity.get('speed_m_s'),
                    local_segment_delay_us=None if velocity.get('local_segment_group_delay_s') is None else velocity['local_segment_group_delay_s']*1e6)
                variants.append(variant)
                if item['status']=='conditional_mode_packet':candidates.append(variant)
            values=[v['diagnostic_peak_us'] for v in candidates];delays=[v['source_relative_group_delay_us'] for v in candidates if v['source_relative_group_delay_us'] is not None]
            # Descriptive sensitivity range, NOT a probabilistic confidence interval.
            # Variants share physical data and cannot be counted as independent trials.
            status='unresolved' if not candidates else 'tentative_single_variant' if len(candidates)==1 else 'conditional_model_window_agreement'
            if values and np.ptp(values)>1.:status='conflicting_model_window_estimates'
            rows.append(dict(mesh=row['mesh'],frequency_khz=row['frequency_hz']/1000,region=row['region'],mode=mode,reference_x_mm=row['reference_x_m']*1000,
                reliability=status,accepted_variants=len(candidates),tested_variants=len(row['products']),
                packet_peak_us=None if not values else float(np.median(values)),
                sensitivity_min_us=None if not values else min(values),sensitivity_max_us=None if not values else max(values),
                group_delay_median_us=None if not delays else float(np.median(delays)),
                group_delay_min_us=None if not delays else min(delays),group_delay_max_us=None if not delays else max(delays),
                uncertainty='Model/window/aperture sensitivity range only; no calibrated total-error confidence interval',
                event='Local component envelope maximum; not a wavefront or a unique scattering path'))
        for product in row['products']:
            for fit in product['bins']:
                for mode,item in fit['modes'].items():
                    branches.append(dict(mesh=row['mesh'],center_frequency_hz=row['frequency_hz'],region=row['region'],model=product['model'],window_end_us=product['end_s']*1e6,
                        fitted_frequency_hz=fit['frequency_hz'],mode=mode,k_rad_m=item['k_rad_m'],conditional_95_k_halfwidth_rad_m=item['conditional_95_k_halfwidth_rad_m'],
                        status=item['status'],polarization_MAC=item['polarization_mac'],displacement_norm_fraction=item['power_fraction'],BIC_improvement=item['bic_improvement'],
                        condition=fit['condition_number'],relative_residual=fit['residual_fraction'],heldout_relative_residual=fit['heldout_residual_fraction'],flags=fit['flags']))
    return rows,variants,branches


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--recordings',type=Path,required=True);p.add_argument('--benchmark',type=Path,required=True)
    p.add_argument('--controls',type=Path,required=True);p.add_argument('--adversarial',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--cold-recordings',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError('Use a fresh summary folder; preserve previous analyses')
    a.output.mkdir(parents=True);paths={k:getattr(a,k)/'results.json' for k in ('recordings','benchmark','controls','adversarial','audit')};data={k:json.loads(v.read_bytes()) for k,v in paths.items()}
    report=data['recordings'];controls=data['controls'];bench=data['benchmark'];audit=data['audit'];adversarial=data['adversarial']
    rows,variants,branches=mechanical_rows(report);csv_file(a.output/'mechanical-arrivals.csv',rows);csv_file(a.output/'mechanical-variants.csv',variants);csv_file(a.output/'numerical-branches.csv',branches)
    voltage=[]
    for v in report['voltage']:
        gd=v['composite_source_relative_group_delay'];voltage.append(dict(mesh=v['mesh'],frequency_khz=v['frequency_hz']/1000,
            receiver_x_mm=350.,S0_arrival_us=None,A0_arrival_us=None,reliability=v['modal_status'],
            composite_envelope_peak_us=None if v['composite_packet'].get('time_s') is None else v['composite_packet']['time_s']*1e6,
            composite_peak_status=v['composite_packet']['status'],composite_packet_clipped=v['composite_packet'].get('packet_clipped'),
            composite_multiple_packets=v['composite_packet'].get('multiple_comparable_packets'),
            composite_group_delay_us=None if gd.get('delay_s') is None else gd['delay_s']*1e6,
            group_delay_conditional_95_halfwidth_us=None if gd.get('conditional_95_halfwidth_s') is None else gd['conditional_95_halfwidth_s']*1e6,
            voltage_dt_ns=v['sampling_interval_s']*1e9))
    csv_file(a.output/'voltage-diagnostics.csv',voltage)
    timing=[]
    for name in sorted({v['method'] for v in bench['timing']}):
        sub=[v for v in bench['timing'] if v['method']==name];valid=[v['error_s'] for v in sub if v['error_s'] is not None];ci=[v['conditional_timing_ci_covers'] for v in sub if v['conditional_timing_ci_covers'] is not None]
        timing.append(dict(method=name,trials=len(sub),missing_estimates=len(sub)-len(valid),median_absolute_error_us=float(np.median(np.abs(valid))*1e6),
            systematic_mean_bias_us=float(np.mean(valid)*1e6),p95_absolute_error_us=float(np.percentile(np.abs(valid),95)*1e6),
            conditional_noise_interval_coverage=None if not ci else float(np.mean(ci)),interval_trials=len(ci),median_runtime_ms=float(np.median([v['runtime_s'] for v in sub])*1000)))
    accepted=[v for v in controls['combined'] if v['status']=='conditional_mode_packet']
    summary=dict(scope='Existing numerical recordings and explicitly synthetic/component qualification only',
        new_plate_steps=0,RunPod_operations=0,primary_convergence_modified=False,
        input_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},original_waveform_sha256=report['source_sha256'],
        mechanical=rows,voltage=voltage,spectral_benchmark=bench['summary'],timing_benchmark=timing,
        controls_summary=controls['summary'],combined_accepted=len(accepted),combined_trials=len(controls['combined']),
        combined_max_accepted_arrival_error_ns=max(abs(v['arrival_error_s']) for v in accepted)*1e9,
        combined_waveform_error_range=[min(v['waveform_relative_error'] for v in controls['combined']),max(v['waveform_relative_error'] for v in controls['combined'])],
        component_checks=[dict(frequency_hz=v['requested_frequency_hz'],mode=v['mode'],actual_numerical_frequency_hz=v['actual_numerical_frequency_hz'],
            k_error_rad_m=v['fit']['modes'][v['mode']]['k_rad_m']-v['true_bloch_k_rad_m'],status=v['fit']['modes'][v['mode']]['status'],eigen_residual=v['eigen_residual']) for v in controls['components']],
        adaptive_fk_median_present_waveform_error=float(np.median([v['reconstruction_error_relative'] for v in controls['adaptive_fk'] if v['reconstruction_error_relative'] is not None])),
        adaptive_fk_absent_leakage_p95=float(np.percentile([v['leakage_relative_to_total'] for v in controls['adaptive_fk'] if v['leakage_relative_to_total'] is not None],95)),
        adversarial=[{k:v for k,v in item.items() if k!='result'} for item in adversarial['rows']],
        adversarial_false_identifications=sum(len(v['false_identifications']) for v in adversarial['rows']),
        additional_timing_controls=adversarial.get('timing_controls',[]),
        location_inventory=[{k:v for k,v in item.items() if k!='records'} for item in audit['requests']],
        future_recording=[{k:v for k,v in item.items() if k!='metadata'} for item in audit['future_plans']],
        tracking=audit['tracks'],maximum_fullrate_reconstruction_relative_error=max(v['relative_reconstruction_error'] for v in report['fullrate_checks']),
        full_record_qualified_fits=sum(v['full_record_fit']['status']!='unresolved' for v in report['rows']),
        timings=dict(cold_recording_analysis_s=None if a.cold_recordings is None else json.loads((a.cold_recordings/'results.json').read_bytes())['elapsed_s'],validated_cache_analysis_s=report['elapsed_s'],benchmark_s=bench['elapsed_s'],controls_s=controls['elapsed_s']),
        limitations=report['global_limitations']+['Intervals condition on an imperfect local model. No universal total-error 95% coverage has been demonstrated.',
            'Displacement squared-norm fractions are not elastic modal energies.','Six bursts reconstructed from one input impulse response are not independent modal illuminations.'])
    # Avoid needlessly archiving thousands of per-point tracking peaks twice.
    summary['tracking']=[dict(**{k:v for k,v in item.items() if k!='track'},track={k:v for k,v in item['track'].items() if k!='peaks'}) for item in audit['tracks']]
    root=Path(__file__).resolve().parents[1]
    summary['analysis_source_sha256']={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in (
        'traxis/modal_arrival.py','traxis/modal_spatial.py','traxis/modal_pipeline.py','traxis/modal_recording.py',
        'examples/qualify_modal_arrivals.py','examples/qualify_modal_controls.py','examples/qualify_modal_adversarial.py',
        'examples/reprocess_modal_arrivals.py','examples/audit_modal_recordings.py','examples/summarize_modal_arrivals.py')}
    (a.output/'summary.json').write_text(json.dumps(clean(summary),indent=2,allow_nan=False)+'\n')
    (a.output/'voltage-details.json').write_text(json.dumps(report['voltage'],indent=2,allow_nan=False)+'\n')
    (a.output/'future-recording-metadata.json').write_text(json.dumps(audit['future_plans'],indent=2,allow_nan=False)+'\n')
    for name,content in (('qualification-controls.json',controls),('qualification-adversarial.json',adversarial),('qualification-benchmark.json',bench)):
        (a.output/name).write_text(json.dumps(content,indent=2,allow_nan=False)+'\n')
    text=['All times are microseconds from the saved drive-record origin. Ranges are model/window sensitivity, not 95% uncertainty. Mechanical x=200/300 mm; voltage receiver x=350 mm. C=conditional agreement, T=single-variant tentative, U=unresolved. No fitted shift/gain enters convergence.','',
        '| Mesh | kHz | Region | S0 peak (range) | A0 peak (range) |','|---|---:|---|---|---|']
    def value(v):
        if v['packet_peak_us'] is None:return 'U'
        flag='C' if v['reliability']=='conditional_model_window_agreement' else 'T'
        return f"{v['packet_peak_us']:.3f} [{v['sensitivity_min_us']:.3f}, {v['sensitivity_max_us']:.3f}] {flag}"
    for i in range(0,len(rows),2):
        v=rows[i];text.append(f"| {v['mesh']} | {v['frequency_khz']:g} | {v['region']} | {value(v)} | {value(rows[i+1])} |")
    (a.output/'arrival-table.md').write_text('\n'.join(text)+'\n')
    # Static scientific figures from genuine saved arrays; no new physics.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from traxis.dispersion import wavenumber_rad_m
    from traxis.config import Material
    def save(fig,name):
        fig.tight_layout();fig.savefig(a.output/(name+'.png'),dpi=220);fig.savefig(a.output/(name+'.svg'))
        svg=a.output/(name+'.svg');svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,sharey=True);ff=np.arange(30000.,420001.,5000.)
    for ax,(mesh,region) in zip(axes.flat,((m,r) for m in ('coarse','fine') for r in ('upstream','downstream'))):
        for mode,color in (('S0','C0'),('A0','C1')):
            sub=[v for v in branches if v['mesh']==mesh and v['region']==region and v['mode']==mode and v['model']=='cylindrical' and abs(v['window_end_us']-80)<1e-6 and v['status']=='conditional_mode']
            ax.scatter([v['fitted_frequency_hz']/1000 for v in sub],[v['k_rad_m'] for v in sub],s=8,alpha=.45,color=color,label=mode+' fitted')
            ax.plot(ff/1000,[wavenumber_rad_m(f,.003175,mode,Material()) for f in ff],color=color,ls='--',lw=1,label=mode+' analytical reference')
        ax.set_title(mesh+' '+region);ax.set_xlabel('Frequency [kHz]');ax.set_ylabel('Wavenumber [rad/m]');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.suptitle('Data-derived numerical branches: accepted bins only; no analytical k constraint',fontsize=11);save(fig,'numerical-branches')
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
    for ax,(mesh,fc) in zip(axes.flat,((m,f) for m in ('coarse','fine') for f in (150000,300000))):
        row=next(v for v in report['rows'] if v['mesh']==mesh and v['frequency_hz']==fc and v['region']=='upstream')
        product=next(v for v in row['products'] if v['model']=='cylindrical' and abs(v['end_s']-80e-6)<1e-12)
        with np.load(a.recordings/f'{mesh}-upstream-{fc}-cylindrical-80us.npz') as z:
            for mode in ('S0','A0'):
                state=next(v for v in product['modes'] if v['mode']==mode)['status']
                ax.plot(z['time_s']*1e6,z[mode+'_m']*1e9,label=mode+': '+('conditional' if state=='conditional_mode_packet' else 'unresolved diagnostic'))
        ax.set_xlim(0,80);ax.set_title(f'{mesh}, {fc//1000} kHz, x=200 mm');ax.set_xlabel('Time [µs]');ax.set_ylabel('Displacement [nm]');ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    for j in range(2):
        bound=max(max(abs(v) for v in ax.get_ylim()) for ax in axes[:,j])
        for ax in axes[:,j]:ax.set_ylim(-bound,bound)
    fig.suptitle('Analysis-only fitted ux(S0)/uz(A0); no gain/phase alignment',fontsize=10);save(fig,'mechanical-packets')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(region,mode) in zip(axes,(('upstream','A0'),('downstream','A0'))):
        with np.load(a.recordings/f'directional-fine-{region}-300000-{mode}.npz') as z:
            power=z['power'];db=10*np.log10(np.maximum(power/power.max(),1e-6));im=ax.pcolormesh(z['k_rad_m'],z['angles_deg'],db,shading='nearest',vmin=-40,vmax=0)
        ax.set_title('Fine '+region+', 300 kHz');ax.set_xlabel('Scan wavenumber [rad/m]');ax.set_ylabel('Propagation angle [degrees]');fig.colorbar(im,ax=ax,label='Relative scan power [dB]')
    fig.suptitle('Nonuniform 2D directional A0-polarization scan; normalized per panel');save(fig,'directional-evidence')
    print(json.dumps(dict(mechanical_rows=len(rows),numerical_branch_rows=len(branches),voltage_rows=len(voltage),summary=str(a.output))),flush=True)


if __name__=='__main__':main()
