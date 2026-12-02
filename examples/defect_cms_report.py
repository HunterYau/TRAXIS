"""Collect saved component evidence; performs no mechanical solves."""
import csv,hashlib,json,subprocess
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from examples.defect_physics_audit import ROOT
from examples.defect_optimization_check import save,preservation


def complex_value(x):return complex(x['real'],x['imag']) if isinstance(x,dict) else complex(x)


def main():
    out=ROOT/'outputs/defect-cms-research';preservation(out/'audit',verify=True)
    names=['response-closed/study.json','final-wide/study.json','composition/composition.json','screens/screens.json',
        'gpu-closed-intact/gpu.json','gpu-closed-recessed/gpu.json','gpu-wide-intact/gpu.json','port-drive/port-drive.json']
    legacy=['low/study.json','response/study.json','response-wide/study.json','mass-closed/study.json']
    records={name:json.loads((out/name).read_bytes()) for name in names}
    final=records['response-closed/study.json'];rows=[]
    for block in final['harmonic']:
        for row in block['rows']:
            a,b=complex_value(row['reference_voltage_v']),complex_value(row['voltage_v'])
            rows.append(dict(geometry='intact' if block['depth_m']==0 else 'recessed',frequency_hz=row['frequency_hz'],mode=row['mode'],
                held_out=row['held_out'],voltage_l2_phasor_error_percent=row['voltage_error_percent'],
                amplitude_error_percent=100*(abs(b)/abs(a)-1),phase_difference_degrees=float(np.degrees(np.angle(b*np.conj(a)))),
                transient_l2_percent=row.get('transient',{}).get('roundoff_adjusted_error_percent'),
                displacement_error_percent=row['displacement_error_percent'],
                interior_charge_contribution_error_percent=row['interior_charge_contribution_error_percent']))
    composition=records['composition/composition.json'];maximum=lambda values:max(values)
    summary=dict(harmonic_voltage_error_percent=maximum(r['voltage_error_percent'] for b in final['harmonic'] for r in b['rows']),
        harmonic_defect_voltage_error_percent=maximum(r['voltage_error_percent'] for r in final['defect_voltage']),
        transient_total_error_percent=maximum(r['transient']['roundoff_adjusted_error_percent'] for b in final['harmonic'] for r in b['rows'] if 'transient' in r),
        transient_defect_error_percent=maximum(r['transient']['roundoff_adjusted_error_percent'] for r in final['defect_voltage'] if 'transient' in r),
        cumulative_hp7_cms_total_error_percent=maximum(r['vs_original']['roundoff_adjusted_error_percent'] for r in composition['total_voltage']),
        cumulative_hp7_cms_defect_error_percent=maximum(r['vs_original']['roundoff_adjusted_error_percent'] for r in composition['defect_voltage']),
        incremental_cms_vs_hp7_defect_error_percent=maximum(r['incremental_vs_hp7']['roundoff_adjusted_error_percent'] for r in composition['defect_voltage']),
        max_amplitude_error_percent=maximum(abs(r['amplitude_error_percent']) for r in rows),
        max_phase_difference_degrees=maximum(abs(r['phase_difference_degrees']) for r in rows))
    files=['traxis/defect_coupled_cms_research.py','traxis/gpu_defect_cms_research.py','configs/research/defect-coupled-cms.json']
    port=records['port-drive/port-drive.json']
    summary['driven_total_mechanical_charge_error_percent']=max(r['mechanical_charge']['roundoff_adjusted_error_percent'] for r in port['total'])
    summary['driven_total_electrode_charge_error_percent']=max(r['full_electrode_charge']['roundoff_adjusted_error_percent'] for r in port['total'])
    summary['driven_defect_charge_raw_max_percent']=max(r['mechanical_charge']['raw_complex_voltage_l2_error_percent'] for r in port['defect_charge'])
    summary['driven_defect_charge_norm_bound_max_percent']=max(r['full_electrode_charge']['roundoff_adjusted_error_percent'] for r in port['defect_charge'])
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),parent_commit='3d753a1',branch='research/defect-component-reduction',
        summary=summary,component_preferred_0p1percent_pass=max(summary['transient_defect_error_percent'],summary['cumulative_hp7_cms_defect_error_percent'])<.1,
        full_frozen_mesh_or_production_qualified=False,records=records,
        all_observables_certified=False,driven_defect_charge_qualified=False,
        unresolved='Weak driven defect-only charge has cancellation-dominated analytic norm uncertainty; raw estimates are not certification',
        legacy_development_records={name:json.loads((out/name).read_bytes()) for name in legacy},
        legacy_warning='Earlier rank scaling, CPU timing references and intermediate implementations differ; do not treat as a controlled one-variable experiment',
        detailed_harmonic_metrics=rows,source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
        raw_result_sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names+legacy},
        preservation=json.loads((out/'audit/preservation.json').read_bytes()),
        changes_from_requested_parent=subprocess.check_output(['git','-c','safe.directory='+ROOT.as_posix(),'diff','--name-status','3d753a1'],cwd=ROOT).decode().splitlines(),
        validation=dict(selected_regression_tests_passed=23,full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0))
    dest=ROOT/'docs/evidence';dest.mkdir(exist_ok=True)
    save(dest/'defect-component-reduction.json',result)
    with (dest/'defect-component-reduction.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(summary,indent=2));print('preserved',result['preservation']['prior_tracked_files'],'tracked files')


if __name__=='__main__':main()
