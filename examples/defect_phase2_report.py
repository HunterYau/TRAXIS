"""Collect existing small-study data; never runs a simulation."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from examples.defect_physics_audit import ROOT,FREQUENCIES,save


def complex_array(values):return np.array([complex(v['real'],v['imag']) for v in values])


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=ROOT/'outputs/defect-physics-phase2')
    args=parser.parse_args();root=args.root.resolve()
    if not root.is_relative_to(ROOT/'outputs'):raise ValueError('Project outputs required')
    run,order,supp,limits=[root/name for name in ('run-001','order-001','supplement-001','limits-001')]
    for directory in (run,order,supp,limits):
        if not load(directory/'summary.json')['completed']:raise ValueError('Study is incomplete')
    comparisons=[];aggregate=[]
    cases=[('Q2',run,'defect','intact'),('Q2-xy-half',run,'nested-xy-defect','nested-xy-intact'),
        ('Q2-z-half',run,'nested-z-defect','nested-z-intact'),('Q2-radial',run,'radial-defect','radial-intact'),
        ('Q3',order,'q3-defect','q3-intact')]
    for name,directory,dcase,icase in cases:
        for frequency in FREQUENCIES:
            kinds=['voltage'] if name=='Q2-radial' else ['voltage','S0','A0','SH0']
            for kind in kinds:
                def voltage(base,case):return np.load(base/f'{case}-{frequency}-{kind}.npz')['voltage_v']
                reference=voltage(order,'q4-defect');ref_delta=reference-voltage(order,'q4-intact')
                candidate=voltage(directory,dcase);delta=candidate-voltage(directory,icase)
                keep=np.arange(1 if kind=='voltage' else 0,len(reference))
                aggregate.append(dict(configuration=name,frequency_hz=frequency,excitation=kind,
                    raw_complex_voltage_difference_percent=float(100*np.linalg.norm(candidate[keep]-reference[keep])/np.linalg.norm(reference[keep])),
                    raw_complex_defect_signal_difference_percent=float(100*np.linalg.norm(delta[keep]-ref_delta[keep])/np.linalg.norm(ref_delta[keep])),
                    absolute_voltage_l2_v=float(np.linalg.norm(candidate[keep]-reference[keep])),
                    absolute_defect_signal_l2_v=float(np.linalg.norm(delta[keep]-ref_delta[keep]))))
                for j in keep:
                    scale=abs(reference[j]);dscale=abs(ref_delta[j]);floor=1e-12
                    comparisons.append(dict(configuration=name,frequency_hz=frequency,excitation=kind,receiver_port=int(j),
                        reference_voltage_real_v=float(reference[j].real),reference_voltage_imag_v=float(reference[j].imag),
                        candidate_voltage_real_v=float(candidate[j].real),candidate_voltage_imag_v=float(candidate[j].imag),
                        voltage_absolute_difference_v=float(abs(candidate[j]-reference[j])),
                        voltage_relative_percent=float(100*abs(candidate[j]-reference[j])/scale) if scale>floor else None,
                        phase_difference_deg=float(np.angle(candidate[j]*reference[j].conj(),deg=True)) if min(scale,abs(candidate[j]))>floor else None,
                        defect_signal_absolute_difference_v=float(abs(delta[j]-ref_delta[j])),
                        defect_signal_relative_percent=float(100*abs(delta[j]-ref_delta[j])/dscale) if dscale>floor else None,
                        near_zero_voltage=bool(scale<=floor),near_zero_defect_signal=bool(dscale<=floor)))
    save(root/'convergence-summary.json',dict(reference='Q4 on same coarse geometry, NOT certified continuum truth',
        numeric_voltage_floor_v=1e-12,driven_port_excluded=True,records=aggregate))
    with (root/'per-channel-convergence.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    quad=load(limits/'quadrature.json');quad_summary=[]
    for q in ((10,8),(12,8)):
        for f in FREQUENCIES:
            a=next(r for r in quad if (r['host_quadrature'],r['pzt_quadrature'],r['frequency_hz'])==(*q,f))
            b=next(r for r in quad if (r['host_quadrature'],r['pzt_quadrature'],r['frequency_hz'])==(12,10,f))
            u,v=complex_array(a['defect_voltage_v'])[1:],complex_array(b['defect_voltage_v'])[1:]
            du,dv=complex_array(a['defect_induced_voltage_v'])[1:],complex_array(b['defect_induced_voltage_v'])[1:]
            quad_summary.append(dict(host_q=q[0],pzt_q=q[1],frequency_hz=f,voltage_difference_percent=float(100*np.linalg.norm(u-v)/np.linalg.norm(v)),
                defect_signal_difference_percent=float(100*np.linalg.norm(du-dv)/np.linalg.norm(dv))))
    geometry_comparisons=[]
    for frequency in FREQUENCIES:
        def voltage(folder,name):return np.load(folder/f'{name}-{frequency}-voltage.npz')['voltage_v'][1:]
        a=voltage(order,'q4-defect');b=voltage(root/'geometry-001','q4g4-defect')
        da=a-voltage(order,'q4-intact');db=b-voltage(root/'geometry-001','q4g4-intact')
        geometry_comparisons.append(dict(frequency_hz=frequency,receiver_voltage_difference_percent=float(100*np.linalg.norm(a-b)/np.linalg.norm(b)),
            defect_signal_difference_percent=float(100*np.linalg.norm(da-db)/np.linalg.norm(db))))
    # Save a compact, independently checkable report alongside detailed raw data.
    before=load(root/'sources-before.json')
    changed=[f for f,digest in before.items() if not (ROOT/f).is_file() or hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=digest]
    if changed:raise ArithmeticError(f'Pre-existing files changed: {changed}')
    energy=[load(path) for path in run.glob('pzt-energy-charge-*.json')]
    report=dict(pre_existing_files_checked=len(before),pre_existing_files_changed=changed,
        original_source_hashes={f:before[f] for f in ('traxis/local_time.py','traxis/gpu_spectral_solver_optimized.py','traxis/defect_accuracy.py','traxis/defect_piezo_research.py')},
        independent_native=load(root/'native.json'),independent_q4_geometry_native=load(root/'native-q4g4-elements.json'),new_unit_tests=9,previous_unit_tests=10,
        main_run=load(run/'summary.json'),order_run=load(order/'summary.json'),
        lead_validation=load(run/'lead-validation.json'),transition_scattering=load(supp/'artificial-transition-scattering.json'),
        higher_order_transition_scattering=load(order/'mechanical-controls.json'),
        outgoing_buffer=load(supp/'boundary-invariance.json'),modal_reciprocity=load(supp/'modal-reciprocity.json'),
        electrical_reciprocity=load(run/'open-electrical-reciprocity.json'),quadrature=quad_summary,
        convergence=aggregate,traction=load(supp/'fixed-region-traction.json'),higher_order_traction=load(order/'traction.json'),
        multiple_defects=load(run/'two-defect-interaction.json'),bond=load(run/'bond-reference.json'),
        bond_limit=load(limits/'bond-thickness-limit.json'),
        geometry_smoothness=load(root/'geometry-001/geometry-smoothness.json'),
        geometry_comparisons=geometry_comparisons,
        local_fields=load(root/'local-fields/local-deformation.json'),
        receiver_strain_charge=load(root/'receiver-strain-charge-comparison.json'),
        highorder_interface=load(root/'highorder-contact-001/responses.json'),
        limiting_absorption=load(root/'limiting-absorption.json'),
        contact_trace_summary=dict(records=len(load(run/'contact-trace.json')['records']),
            maximum_nodal_gap_percent=max(r['nodal']['gap_relative_percent'] for r in load(run/'contact-trace.json')['records'])),
        maximum_energy_identity_error=max(r['energy_identity_relative'] for r in energy),
        maximum_charge_reconstruction_error=max(r['strain_charge_reconstruction_relative'] for r in energy),
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,
        production_validated=False,consequential_accuracy_deficiencies_remain=True,
        limitations=['Q4 is not a proven converged reference','Periodic array scattering is not isolated-hole angular scattering',
            'Synthetic adhesive is not an identified salol bond','Pointwise stress/traction convergence remains open',
            'No production coupled transient or broadband-loss validation'])
    evidence=ROOT/'docs/evidence/defect-physics-phase2.json'
    evidence.write_bytes(json.dumps(report,indent=2,allow_nan=False).encode('utf-8'))
    # Scientific plots use measured data only; no fitted time/phase/amplitude.
    os.environ['MPLCONFIGDIR']=str(root/'matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for name in ('Q2','Q2-xy-half','Q2-z-half','Q3'):
        rows=[r for r in aggregate if r['configuration']==name and r['excitation']=='voltage']
        axes[0].plot([r['frequency_hz']/1000 for r in rows],[r['raw_complex_voltage_difference_percent'] for r in rows],'-o',label=name)
        axes[1].plot([r['frequency_hz']/1000 for r in rows],[r['raw_complex_defect_signal_difference_percent'] for r in rows],'-o',label=name)
    for ax,title in zip(axes,('Receiver voltages vs Q4','Defect-induced voltages vs Q4')):
        ax.set(xlabel='Frequency (kHz)',ylabel='Complex relative L2 difference (%)',title=title);ax.set_yscale('log');ax.grid(alpha=.3)
    axes[0].legend();fig.tight_layout();fig.savefig(root/'voltage-convergence.png',dpi=160);plt.close(fig)
    print('Collected per-channel data and verified',len(before),'unchanged pre-existing files',flush=True)


if __name__=='__main__':main()
