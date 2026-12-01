"""Collect workload research receipts; no solves, simulations or pod access."""
import argparse,csv,hashlib,json
from pathlib import Path
from examples.defect_physics_audit import ROOT,FREQUENCIES
from examples.defect_optimization_check import save


def value(record,mode):
    z=next(r['voltage_v'] for r in record['results'] if r['mode']==mode)
    return complex(z['real'],z['imag'])


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',type=Path,default=ROOT/'outputs/defect-workload-study')
    p.add_argument('--output',type=Path,default=ROOT/'docs/evidence/defect-workload-reduction.json');args=p.parse_args();root=args.input
    read=lambda name:json.loads((root/name).read_bytes())
    inventory={str(p.relative_to(root)):json.loads(p.read_bytes()) for p in sorted(root.rglob('*.json')) if p.parent.name!='audit'}
    report=dict(branch='research/defect-workload-reduction',preserved_start_commit='da2a85c',production_defaults_changed=False,
        full_plate_simulations=0,shortened_full_plate_simulations=0,runpod_operations=0,records=inventory,preservation=read('audit/preservation.json'))
    comparisons=[]
    for candidate in ('core-p5','core-p7','diagonal-voltage'):
        folder='diagonal' if candidate=='diagonal-voltage' else candidate
        for f in FREQUENCIES:
            a=read(f'{folder}-intact/{f}.json');b=read(f'{folder}-recessed/{f}.json')
            for mode in ('S0','A0'):
                vi,vd=value(a,mode),value(b,mode)
                ar=next(r for r in a['results'] if r['mode']==mode)['reference_voltage_v'];br=next(r for r in b['results'] if r['mode']==mode)['reference_voltage_v']
                ri,rd=complex(ar['real'],ar['imag']),complex(br['real'],br['imag']);delta=vd-vi;ref=rd-ri
                fine='defect-floor2p5um-deep16-angular5';baseline=ROOT/'outputs/defect-resolution-transfer/run-001'
                ai=json.loads((baseline/'candidates'/fine/f'{f}.json').read_bytes());ad=json.loads((baseline/'defect-candidates'/fine/f'{f}.json').read_bytes())
                fi,fd=value(ai,mode),value(ad,mode)
                comparisons.append(dict(candidate=candidate,frequency_hz=f,mode=mode,
                    intact_error_percent=100*abs(vi-ri)/abs(ri),recessed_error_percent=100*abs(vd-rd)/abs(rd),
                    defect_error_percent=100*abs(delta-ref)/abs(ref),intact_vs_finer_percent=100*abs(vi-fi)/abs(fi),
                    recessed_vs_finer_percent=100*abs(vd-fd)/abs(fd),defect_vs_finer_percent=100*abs(delta-(fd-fi))/abs(fd-fi)))
    report['all_frequency_voltage_comparisons']=comparisons
    report['maximum_voltage_comparisons']={c:{key:max(r[key] for r in comparisons if r['candidate']==c) for key in
        ('intact_error_percent','recessed_error_percent','defect_error_percent','intact_vs_finer_percent','recessed_vs_finer_percent','defect_vs_finer_percent')}
        for c in ('core-p5','core-p7','diagonal-voltage')}
    regional=read('regions-refined/regional.json');best={}
    for r in regional['results']:
        if r.get('meets_0p1_percent_component_and_scalar_phase_gate') and (r['method'] not in best or r['cpu_ms_per_simulated_us']<best[r['method']]['cpu_ms_per_simulated_us']):best[r['method']]=r
    report['matched_accuracy_regional_best']=best
    report['file_hashes']=[dict(path=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(root.rglob('*')) if p.is_file() and p.suffix in ('.json','.npz')]
    report['validation_scope']=dict(harmonic_frozen_50_300khz=True,small_all_mode_transient_350us=True,
        full_frozen_mesh_transient_certified=False,arbitrary_geometry_accuracy_certified=False,full_system_speedup_measured=False)
    fine_root=ROOT/'outputs/defect-resolution-transfer/run-001';fine='defect-floor2p5um-deep16-angular5'
    report['finer_reference_hashes']=[dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for group in ('candidates','defect-candidates') for path in sorted((fine_root/group/fine).glob('*.json'))]
    save(args.output,report)
    with args.output.with_suffix('.csv').open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(comparisons[0]),lineterminator='\n');writer.writeheader();writer.writerows(comparisons)
    print(json.dumps(report['maximum_voltage_comparisons'],indent=2))


if __name__=='__main__':main()
