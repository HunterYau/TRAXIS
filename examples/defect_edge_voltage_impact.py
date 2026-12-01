"""Saved-field audit of whether the PZT edge-strain change matters to voltage.

No new mechanical response solve, transient, full plate, or RunPod access.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import psutil
from traxis.piezoelectric import PiezoMaterial,read_profile
from traxis.pzt_contact_coupon_research import base_patches
from traxis.defect_edge_measurement_research import integrate_edge_observation
from examples.defect_resolution_transfer import configurations,meshes,REFERENCE_NAMES,OLD,FLOOR
from examples.defect_transfer_summary import voltage
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def establish_reference(out,study,data):
    """Freeze a measurement-specific benchmark; never overwrite a reference."""
    registry=ROOT/'configs/research/component-optimization-reference.json'
    evidence_path=ROOT/'docs/evidence/defect-edge-voltage-impact.json'
    if registry.exists() or evidence_path.exists():raise FileExistsError('Frozen reference exists; preserve it and use a new reference identity for a new study')
    if data['charge_diagnostic']['quadrature']!=6:raise ValueError('Confirm the diagnostic with q4 and q6 before freezing')
    q4=json.loads((out/'assessment-q4.json').read_text());primary=json.loads((study/'matched-resolved-acceptance.json').read_text())
    if q4['input_files']!=data['input_files']:raise ValueError('Quadrature checks used different input archives')
    variation=max(abs(a['componentwise_unsigned_defect_error_estimate_percent']-b['componentwise_unsigned_defect_error_estimate_percent']) for a,b in zip(q4['rows'],data['rows']))
    conservative=max(r['componentwise_unsigned_defect_error_estimate_percent'] for r in data['rows'])
    if not (data['all_edge_controls_pass'] and primary['passes_1pct_voltage_envelope'] and conservative+variation<1):
        raise ArithmeticError('Existing voltage requirement is not established; do not close the investigation')
    before=json.loads((out/'sources-before.json').read_text());after={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in before}
    changed=[p for p in before if before[p]!=after[p]]
    if changed:raise ArithmeticError('An existing file changed; preserve and investigate before freezing: '+str(changed))
    config_path=ROOT/'configs/research/defect-component-accuracy.json';config=json.loads(config_path.read_text())
    if config['case']!=primary['candidate'] or config['production_default']:raise ValueError('Reference must be the verified research configuration')
    case=config['case'];archives=[];measurements=[]
    for group in ('candidates','defect-candidates','odd-intact','odd-defect'):
        folder=study/group/case
        for path in [folder/'configuration.json',folder/'mesh.npz']+[folder/f'{f}.{ext}' for f in FREQUENCIES for ext in ('json','npz')]:
            archives.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),size_bytes=path.stat().st_size))
    z=lambda v:dict(real=float(v.real),imag=float(v.imag))
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            vi=voltage(study/'candidates'/case,f,mode);vd=voltage(study/'defect-candidates'/case,f,mode)
            measurements.append(dict(frequency_hz=f,mode=mode,intact_voltage_v=z(vi),recessed_voltage_v=z(vd),defect_voltage_v=z(vd-vi)))
    reference=dict(schema=1,id='component-voltage-reference-03d712d',status='component_voltage_accuracy_closed',
        purpose='Frozen reference for subsequent component computational optimization',source_commit='03d712d',
        configuration_path=str(config_path.relative_to(ROOT)),configuration_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        case=case,production_default=False,physical_fixture=config['fixture'],frequencies_hz=FREQUENCIES,incident_modes=['S0','A0'],
        nominal_incident_displacement_m=1e-9,precision='FP64/complex128',mass='full consistent',element_quadrature_per_axis=6,
        receiver='Grounded lower electrode, connected equipotential open upper electrode',
        reference_responses=measurements,reference_archives=archives,
        acceptance=dict(existing_voltage_requirement_percent=1.,compare_complex_voltages_without_gain_or_phase_fit=True,
            defect_observable='complex V_recessed - V_intact; normalize its error by its own reference magnitude',
            exact_optimization='Preserve existing FP64 numerical-equivalence tests and all physics/discretization choices',
            approximations='Require a separately justified optimization error budget; do not spend the full spatial 1% allowance again'),
        edge_assessment=dict(local_even_strain_change_percent=data['edge_strain_maximum_percent'],
            defect_voltage_change_maximum_percent=max(r['defect_relative_percent'] for r in data['rows']),
            componentwise_unsigned_diagnostic_maximum_percent=conservative,diagnostic_q4_q6_variation_percentage_points=variation,
            consequential_for_verified_voltage_goal=False,further_edge_refinement_required_for_this_goal=False,
            local_peak_strain_or_stress_convergence_certified=False,all_edge_contributions_retained=True),
        scope=dict(component_measurement_accuracy_closed=True,full_plate_accuracy_certified=False,
            production_transient_stability_certified=False,arbitrary_geometry_or_experimental_accuracy_certified=False),
        optimization_rules=['Freeze this configuration, geometry, material profile and input/receiver definitions',
            'Preserve the entire edge region and its electromechanical coupling; no clipping or fitted corrections',
            'Compare intact and defect-induced complex voltages at all six frequencies and both modes',
            'Production non-nested mapping and transient stability remain separate transfer gates',
            'Changes to physical assumptions or an intended local-stress observable reopen the relevant accuracy validation'],
        evidence=str(evidence_path.relative_to(ROOT)),report='docs/defect-component-accuracy-closure.md')
    evidence=dict(schema=1,assessment=data,reference=reference,
        quadrature_confirmation=dict(componentwise_unsigned_variation_percentage_points=variation,
            interpretation='Computed triangle-bound diagnostic for the saved refinement difference, not a rigorous continuum-error bound'),
        selected_primary_reference_checks=dict(source=str((study/'matched-resolved-acceptance.json').relative_to(ROOT)),
            sha256=hashlib.sha256((study/'matched-resolved-acceptance.json').read_bytes()).hexdigest(),
            rows=primary['maximum_over_reference_envelope_by_frequency']),
        preservation=dict(tracked_files_checked=len(before),changed_existing_files=changed,sha256_after=after),
        conclusion='No consequential defect-voltage deficiency is identified within this verified component benchmark. Close measurement-focused accuracy and retain the local edge-strain limitation for other observables.',
        new_mechanical_solves=0,full_plate_runs=0,shortened_full_plate_runs=0,runpod_operations=0)
    # LF bytes are intentional: frozen evidence/configuration hashes are portable.
    registry.write_bytes((json.dumps(reference,indent=2,allow_nan=False)+'\n').encode())
    evidence_path.write_bytes((json.dumps(evidence,indent=2,allow_nan=False)+'\n').encode())
    print('Established frozen component voltage reference:',registry.relative_to(ROOT),flush=True)


def assess(study,quadrature):
    tick=time.perf_counter();profile=ROOT/'configs/pzt/nce51-noliac-ver1404.json'
    pm=PiezoMaterial.from_profile(read_profile(profile));patches,count,c=base_patches(pm)
    eps=pm.stress_charge[2]
    if not np.allclose(eps,np.diag(np.diag(eps)),rtol=0,atol=1e-20):raise ValueError('This independent psi=z/t check requires diagonal homogeneous permittivity')
    names=REFERENCE_NAMES[:2];bodies=[meshes(configurations()[n],patches,count,0.)[1] for n in names]
    displacements=[];measured=[];sources=[]
    for name in names:
        states=[];voltages=[]
        for state in ('intact','recessed'):
            folder=OLD/name if state=='intact' else study/'defect-references'/name
            fields=[];values=[]
            for f in FREQUENCIES:
                archive=folder/f'{f}.npz';record=folder/f'{f}.json'
                with np.load(archive) as data:
                    for mode in ('S0','A0'):
                        fields.append(data[f'{mode}_pzt_displacement_m']);values.append(voltage(folder,f,mode))
                for path in (archive,record):sources.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            states.append(fields);voltages.append(values)
        displacements.append(np.array(states));measured.append(voltages)
    measured=np.asarray(measured);diagnostic=integrate_edge_observation(*bodies,*displacements,pm.stress_charge[1][2]/.0002,
        float(eps[2,2]),.0002,quadrature=quadrature)
    reconstruction=100*abs(diagnostic['independent_voltages_v']-measured)/abs(measured)
    if not np.isfinite(reconstruction).all() or reconstruction.max()>1e-7:raise ArithmeticError('Independent charge integral does not reproduce stored coupled voltages')
    delta=measured[:,1]-measured[:,0];rows=[]
    for i,(f,mode) in enumerate((f,m) for f in FREQUENCIES for m in ('S0','A0')):
        target=delta[1,i];error=delta[0,i]-target
        resolved=abs(target)>100*np.finfo(float).eps*max(abs(measured[1,:,i]))
        row=dict(frequency_hz=f,mode=mode,coarse_intact_v=measured[0,0,i],coarse_recessed_v=measured[0,1,i],
            fine_intact_v=measured[1,0,i],fine_recessed_v=measured[1,1,i],coarse_defect_voltage_v=delta[0,i],fine_defect_voltage_v=target,
            intact_relative_percent=float(100*abs(measured[0,0,i]-measured[1,0,i])/abs(measured[1,0,i])),
            recessed_relative_percent=float(100*abs(measured[0,1,i]-measured[1,1,i])/abs(measured[1,1,i])),
            defect_relative_percent=float(100*abs(error)/abs(target)),defect_absolute_error_v=float(abs(error)),
            defect_amplitude_relative_percent=float(100*(abs(delta[0,i])-abs(target))/abs(target)),
            defect_phase_difference_deg=float(np.angle(delta[0,i]*np.conj(target),deg=True)),
            reference_defect_contrast_ratio=float(abs(target)/abs(measured[1,0,i])),numerically_resolved=bool(resolved),
            regional_defect_voltage_error_v=diagnostic['regional_defect_voltage_error_v'][i],
            regional_defect_relative_percent=100*abs(diagnostic['regional_defect_voltage_error_v'][i])/abs(target),
            unsigned_defect_error_estimate_percent=float(100*diagnostic['unsigned_defect_voltage_error_estimate_v'][i]/abs(target)),
            componentwise_unsigned_defect_error_estimate_percent=float(100*diagnostic['componentwise_unsigned_defect_voltage_error_estimate_v'][i]/abs(target)))
        row['passes_existing_1pct_voltage_requirement']=resolved and max(row[k] for k in ('intact_relative_percent','recessed_relative_percent','defect_relative_percent'))<=1.
        rows.append(row)
    primary=json.loads((study/'matched-resolved-acceptance.json').read_text())
    return dict(schema=1,coarse_case=names[0],fine_case=names[1],comparison='Combined radial and near-interface aluminum/PZT thickness refinement, including full mechanical feedback',
        measured_observable='Connected open-circuit receiver voltage and complex V_recessed - V_intact',
        requirement_percent=1.,rows=rows,charge_diagnostic=diagnostic,
        voltage_reconstruction_maximum_percent=float(reconstruction.max()),
        edge_strain_maximum_percent=2.423027478524763,
        selected_reference_case=primary['candidate'],primary_reference_requirement_met=primary['passes_1pct_voltage_envelope'],
        all_edge_controls_pass=all(r['passes_existing_1pct_voltage_requirement'] for r in rows),
        input_files=sources,pzt_profile_sha256=hashlib.sha256(profile.read_bytes()).hexdigest(),
        limitations=['No claim of local peak-strain convergence or laboratory/full-plate validation',
            'The stored edge control uses angular-three/bulk-four backgrounds; it is not a uniform bound on all mesh interactions or continuously varying frequencies',
            'Unsigned estimates concern this measured refinement difference; Gauss approximations are not certified continuum-error bounds',
            'No edge region or physical charge contribution was removed; no gain or phase fitting',
            'Odd voltage is zero only for this verified symmetric fixture; no general asymmetric geometry claim'],
        seconds=time.perf_counter()-tick,peak_process_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',psutil.Process().memory_info().rss),
        new_mechanical_solves=0,full_plate_runs=0,shortened_full_plate_runs=0,runpod_operations=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--study',type=Path,default=ROOT/'outputs/defect-resolution-transfer/run-001');p.add_argument('--quadrature',type=int,choices=(4,6,8),default=4)
    p.add_argument('--establish-reference',action='store_true')
    args=p.parse_args();out=args.output.resolve();study=args.study.resolve()
    if not out.is_relative_to(ROOT/'outputs') or not study.is_relative_to(ROOT/'outputs'):raise ValueError('Project output paths required')
    out.mkdir(parents=True,exist_ok=True);data=assess(study,args.quadrature);save(out/f'assessment-q{args.quadrature}.json',data)
    keys=['frequency_hz','mode','intact_relative_percent','recessed_relative_percent','defect_relative_percent','defect_absolute_error_v','defect_phase_difference_deg','unsigned_defect_error_estimate_percent','componentwise_unsigned_defect_error_estimate_percent']
    with (out/f'assessment-q{args.quadrature}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows({k:r[k] for k in keys} for r in data['rows'])
    print('Edge refinement maxima %',{k:max(r[k] for r in data['rows']) for k in ('intact_relative_percent','recessed_relative_percent','defect_relative_percent','unsigned_defect_error_estimate_percent','componentwise_unsigned_defect_error_estimate_percent')},flush=True)
    print('Charge/voltage reconstruction %',data['voltage_reconstruction_maximum_percent'],'new mechanical solves',data['new_mechanical_solves'],flush=True)
    if args.establish_reference:establish_reference(out,study,json.loads((out/f'assessment-q{args.quadrature}.json').read_text()))


if __name__=='__main__':main()
