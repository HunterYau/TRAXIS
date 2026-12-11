"""Do any Step 0-5 verdicts change when 3-D record slot k is labelled t = (k+1) dt instead of k dt?

Re-labelling slot k as (k+1) dt is exactly equivalent to prepending the known rest state u^0 = 0 to every record of
the 3-D CD loops (`recess_slab.run`, `rim_patch`/`sparse_pzt` `run`) and keeping t = n dt. So the UNCHANGED analysis
scripts are re-run twice in scratch roots (cwd switched, modules from this worktree):
    base  : stored outputs copied as they are     (must reproduce the committed results)
    shift : the same outputs with the rest state prepended to every time record ('rec', 'disp', 'volt', 'volt_act')
            and the last sample dropped (record lengths unchanged; the dropped sample lies under the 5 us end taper)
and every boolean (verdict) and the headline metrics are compared. Steps not covered and why:
  Step 0 (CG residuals: no time axis), Step 2 free edge (plane_strain_sem already stores u^0 in slot 0: correctly
  labelled), Step 3 regression (bitwise difference of two records with the same convention, no time axis), Step 1b
  domain-of-dependence (exact-zero test on discrete states, needs no time label; would need new runs).
python -m examples.q5_time_label_check <prepare|run|compare>
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

WT = Path(__file__).resolve().parents[1]; ROOT = WT/'outputs/q5-timelabel'
DIRS = ['q5-recess', 'q5-recess-large', 'q5-recess-large-halfdt', 'q5-recess-causes', 'q5-recess-flat', 'q5-step4', 'q5-step5']
TIME_KEYS = ('rec', 'disp', 'volt', 'volt_act')
JOBS = [  # (label, step, argv)
    ('recess_patch', 'Step 1', ['examples.q5_recess_patch', 'analyze', 'outputs/q5-recess']),
    ('recess_large', 'Step 1b', ['examples.q5_recess_large', 'analyze', 'outputs/q5-recess-large']),
    ('recess_flat_plain', 'Step 1b', ['examples.q5_recess_flat_plain', 'analyze']),
    ('recess_causes_symmetry', 'Step 1b', ['examples.q5_recess_causes', 'analyze', 'outputs/q5-recess-causes']),
    ('recess_causes_burst10', 'Step 1b', ['examples.q5_recess_causes', 'burst10', 'outputs/q5-recess']),
    ('recess_halfdt', 'Step 1b', ['examples.q5_recess_halfdt']),
    ('recess_support', 'Step 1b', ['examples.q5_recess_support']),
    ('recess_tail', 'Step 1b', ['examples.q5_recess_tail']),
    ('step4_bond', 'Step 4', ['examples.q5_step4_bond', 'analyze']),
    ('step4_ring', 'Step 4', ['examples.q5_step4_ring_check', 'analyze']),
    ('step5_layout', 'Step 5', ['examples.q5_step5_layout', 'analyze']),
    ('step5_coverage', 'Step 5', ['examples.q5_step5_coverage', 'analyze']),
    ('step5_sm412', 'Step 5', ['examples.q5_step5_sm412_compare']),
]


def prepare(variants=('base', 'shift')):
    for variant in variants:
        r = ROOT/variant
        if r.exists(): shutil.rmtree(r)
        shutil.copytree(WT/'configs', r/'configs')
        for d in DIRS:
            for f in (WT/'outputs'/d).iterdir():
                if f.suffix not in ('.npz', '.json'): continue
                dst = r/'outputs'/d/f.name; dst.parent.mkdir(parents=True, exist_ok=True)
                if f.suffix == '.npz' and variant == 'shift':
                    z = dict(np.load(f, allow_pickle=True))
                    for k in TIME_KEYS:
                        if k in z and z[k].ndim >= 1 and len(z[k]) > 1:
                            z[k] = np.concatenate([np.zeros((1,)+z[k].shape[1:], z[k].dtype), z[k][:-1]])
                    np.savez(dst, **z)
                else: shutil.copy2(f, dst)
        print('prepared', variant, flush=True)


def run(variant, only=None):
    r = ROOT/variant; env = dict(os.environ, PYTHONPATH=str(WT), PYTHONUNBUFFERED='1', PYTHONWARNINGS='ignore')
    for label, step, argv in JOBS:
        if only and label not in only: continue
        log = r/f'{label}.log'
        with open(log, 'w') as fh:
            p = subprocess.run([sys.executable, '-m']+argv, cwd=r, env=env, stdout=fh, stderr=subprocess.STDOUT)
        print(variant, label, 'exit', p.returncode, flush=True)


def _leaves(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items(): yield from _leaves(v, f'{path}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from _leaves(v, f'{path}[{i}]')
    else: yield path, x


def compare():
    out = {}
    for variant_a, variant_b, tag in (('committed', 'base', 'reproduction'), ('base', 'shift', 'relabel')):
        res = {}
        files = sorted(p.relative_to(ROOT/'base/docs/research-results') for p in (ROOT/'base/docs/research-results').rglob('*.json'))
        for rel in files:
            pa = (WT/'docs/research-results'/rel) if variant_a == 'committed' else ROOT/variant_a/'docs/research-results'/rel
            pb = ROOT/variant_b/'docs/research-results'/rel
            if not pa.exists() or not pb.exists(): res[str(rel)] = dict(missing=str(pa if not pa.exists() else pb)); continue
            A = dict(_leaves(json.loads(pa.read_text()))); B = dict(_leaves(json.loads(pb.read_text())))
            flips, nb, worst = [], 0, []
            for k in A:
                a, b = A[k], B.get(k, '<absent>')
                if isinstance(a, bool) or isinstance(b, bool):
                    nb += 1
                    if a != b: flips.append(dict(path=k, a=a, b=b))
                elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and a != b:
                    worst.append((abs(b-a)/max(abs(a), 1e-300), k, a, b))
            worst.sort(reverse=True)
            res[str(rel)] = dict(booleans=nb, flipped=flips, numeric_changed=len(worst),
                                 largest_numeric_changes=[dict(path=k, a=a, b=b, rel=r) for r, k, a, b in worst[:8]])
            print(tag, rel, 'booleans', nb, 'flipped', len(flips), 'numeric changed', len(worst), flush=True)
        out[tag] = res
    (ROOT/'comparison.json').write_text(json.dumps(out, indent=1, default=str))
    dst = WT/'docs/research-results/q5-timelabel'; dst.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT/'comparison.json', dst/'comparison.json')


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'prepare': prepare(sys.argv[2:] or ('base', 'shift'))
    elif a == 'run': run(sys.argv[2], sys.argv[3].split(',') if len(sys.argv) > 3 else None)
    else: compare()
