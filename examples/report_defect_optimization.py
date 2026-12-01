"""Collect completed component evidence; performs no numerical solves."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save


def phasor(z):return complex(z['real'],z['imag'])


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,default=ROOT/'outputs/defect-optimization-study')
    p.add_argument('--output',type=Path,default=ROOT/'docs/evidence/defect-solver-optimization.json');args=p.parse_args()
    root=args.input;read=lambda name:json.loads((root/name).read_bytes())
    evidence=dict(branch='research/defect-solver-optimization',frozen_commit='f1cb82a',optimization_baseline='a2b6c8f',
        precision='FP64/complex128',approximate_methods_enabled=False,production_defaults_changed=False,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0)
    rows=[];evidence['components']={}
    for geometry in ('intact','recessed'):
        case='frozen-'+geometry
        evidence['components'][geometry]=dict(setup=read(case+'/setup.json'),operators=read(case+'/operators.json'),
            gpu=read('gpu-'+case+'/gpu.json'),gpu_combined=read('gpu-'+case+'/combined-only.json'),
            frequencies={str(f):read(case+f'/{f}.json') for f in FREQUENCIES})
    for f in FREQUENCIES:
        for mode in ('S0','A0'):
            def row(geometry):return next(r for r in evidence['components'][geometry]['frequencies'][str(f)]['results'] if r['mode']==mode)
            a,b=row('intact'),row('recessed');vi,vd=phasor(a['voltage_v']),phasor(b['voltage_v'])
            ri,rd=phasor(a['reference_voltage_v']),phasor(b['reference_voltage_v']);delta=vd-vi;reference=rd-ri
            phase=lambda x,y:float(np.angle(x/y,deg=True))
            rows.append(dict(frequency_hz=f,mode=mode,intact_voltage_real_v=vi.real,intact_voltage_imag_v=vi.imag,
                recessed_voltage_real_v=vd.real,recessed_voltage_imag_v=vd.imag,defect_voltage_real_v=delta.real,defect_voltage_imag_v=delta.imag,
                intact_relative_error_percent=100*abs(vi-ri)/abs(ri),recessed_relative_error_percent=100*abs(vd-rd)/abs(rd),
                defect_relative_error_percent=100*abs(delta-reference)/abs(reference),intact_phase_difference_deg=phase(vi,ri),
                recessed_phase_difference_deg=phase(vd,rd),defect_phase_difference_deg=phase(delta,reference)))
    evidence['frequency_mode_voltage_results']=rows
    evidence['maximum_voltage_errors_percent']={k:max(r[k] for r in rows) for k in ('intact_relative_error_percent','recessed_relative_error_percent','defect_relative_error_percent')}
    evidence['small_paired_initialization']=read('small-intact/initialization.json')
    evidence['small_operators']=read('small-intact/operators.json')
    evidence['small_gpu']=read('gpu-small/gpu.json')
    evidence['final_gpu_replay_check']=read('gpu-replay-final/gpu.json')
    evidence['component_transient_and_spectrum']=read('component-dynamics-common/dynamics.json')
    evidence['regression_tests']=read('tests.json')
    evidence['preservation']=read('audit/preservation.json')
    evidence['conditional_full_system_projections']=[]
    speeds=[evidence['components'][g]['gpu_combined']['speedup'] for g in ('intact','recessed')]
    for fraction in (.25,.5,.75,.9):
        evidence['conditional_full_system_projections'].append(dict(eligible_old_runtime_fraction=fraction,
            speedup_lower=1/(1-fraction+fraction/min(speeds)),speedup_upper=1/(1-fraction+fraction/max(speeds)),
            qualification='Amdahl scenario only; actual full-plate fraction and H100 performance unmeasured; initialization excluded'))
    evidence['source_results']=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(root.rglob('*.json'))]
    save(args.output,evidence)
    with args.output.with_suffix('.csv').open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    print(json.dumps(dict(maximum_voltage_errors_percent=evidence['maximum_voltage_errors_percent'],combined_speedups=speeds,
        conditional_full_system_projections=evidence['conditional_full_system_projections']),indent=2))


if __name__=='__main__':main()
