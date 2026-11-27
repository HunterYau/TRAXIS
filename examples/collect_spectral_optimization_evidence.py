"""Collect already completed component results and verify original-file hashes.

No solver, GPU, simulation, or remote service is invoked by this script.
"""
import argparse,csv,hashlib,json,subprocess
from pathlib import Path


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--source',type=Path,default=Path('outputs/spectral-solver-optimization'))
    p.add_argument('--destination',type=Path,default=Path('docs/evidence/spectral-solver-optimization'))
    args=p.parse_args();source=args.source;dest=args.destination;dest.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    original=json.loads((source/'original-sha256.json').read_text())
    differences=[name for name,h in original.items() if not (root/name).is_file() or hashlib.sha256((root/name).read_bytes()).hexdigest()!=h]
    if differences:raise ArithmeticError('Original files changed: '+str(differences))
    selected={
        'gpu-six.json':'gpu-six-final-verified/result.json',
        'gpu-eight.json':'gpu-eight-final/result.json',
        'gll-six.json':'gll-qualified-r6-energy/result.json',
        'gll-eight.json':'gll-qualified-r8-energy/result.json',
        'harmonic-six.json':'mass-nominal/harmonic-r6-s64.json',
        'harmonic-eight.json':'mass-nominal/harmonic-r8-s64.json',
        'nominal-six.json':'nominal-ports-bonded/nominal-r6.json',
        'nominal-eight.json':'nominal-ports-bonded/nominal-r8.json',
        'small-resonance.json':'mass-small/resonance-and-constraint.json',
        'mass-dominance.json':'mass-dominance.json',
        'original-sha256.json':'original-sha256.json'}
    files={}
    for target,relative in selected.items():
        raw=(source/relative).read_bytes();payload=raw.replace(b'\r\n',b'\n');(dest/target).write_bytes(payload)
        files[target]=dict(source=relative,source_sha256=hashlib.sha256(raw).hexdigest(),
            sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload),encoding='UTF-8 with LF for repository portability')
    def dump_csv(name,rows):
        with (dest/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    benchmark=[];voltages=[]
    for rings,label in [(6,'six'),(8,'eight')]:
        gpu=json.loads((dest/f'gpu-{label}.json').read_text());baseline=gpu['measurements'][1]['action_pair_ms']
        previous=None
        for r in gpu['measurements']:
            t=r['action_pair_ms'];benchmark.append(dict(rings=rings,variant=r['variant'],action_pair_ms=t,
                incremental_speedup=previous/t if previous else 1.,speedup_vs_batched=baseline/t,
                cumulative_speedup=r['cumulative_speedup'],ordinary_mass_inverse_ms=r['mass_inverse_ms'],
                retained_gpu_pool_mib=r['gpu_pool_bytes']/2**20))
            previous=t
        isolated=json.loads((dest/f'harmonic-{label}.json').read_text())
        bonded=json.loads((dest/f'nominal-{label}.json').read_text())
        for row in isolated['rows']:
            if row['mass']!='gll':continue
            b=next(x for x in bonded['bonded'] if x['mass']=='gll' and (x['frequency_hz'],x['mode'])==(row['frequency_hz'],row['mode']))
            voltages.append(dict(rings=rings,frequency_khz=row['frequency_hz']/1000,mode=row['mode'],
                isolated_voltage_error_percent=row['voltage_error_percent'],bonded_voltage_error_percent=b['voltage_error_percent'],
                isolated_absolute_voltage_difference_v=row['absolute_voltage_difference_v'],bonded_absolute_voltage_difference_v=b['absolute_difference_v'],
                isolated_phase_difference_deg=row['phase_difference_deg'],bonded_phase_difference_deg=b['phase_change_deg'],
                cancellation_difference_percentage_points=row['cancellation_difference_percentage_points']))
    dump_csv('timings.csv',benchmark);dump_csv('voltage-accuracy.csv',voltages)
    git=['git','-c','safe.directory='+root.as_posix()]
    def read_git(*a):return subprocess.check_output([*git,*a],cwd=root,text=True).strip()
    verification=dict(branch=read_git('branch','--show-current'),base_commit=read_git('rev-parse','research/q2-plate-interface-audit'),
        protected_original_files=len(original),changed_original_files=differences,
        tracked_original_diff=read_git('diff','--name-only','research/q2-plate-interface-audit','--',*original.keys()),
        full_plate_simulations=0,runpod_actions=0,precision='FP64',files=files,
        cpu_tests=json.loads((source/'cpu-tests.json').read_text()))
    if verification['tracked_original_diff']:raise ArithmeticError('Original tracked content differs')
    (dest/'verification.json').write_bytes(json.dumps(verification,indent=2).encode('utf-8'))
    print(json.dumps(dict(evidence_files=len(files),original_files_checked=len(original),changed_original_files=differences,destination=str(dest))))
if __name__=='__main__':main()
