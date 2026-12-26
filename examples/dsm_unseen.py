"""Final-test plates with the four reserved hole sizes, never used for training or for choosing anything (user, 2026-12-26). Kept out of the dataset folder. Every command can be given again and continues.

  python -m examples.dsm_unseen tables [workers]       build, check, judge (corrected rule, unchanged) and install 25 x 1.0, 25 x 1.75, 35 x 1.0, 35 x 1.75; needs the environment with mkl
  python -m examples.dsm_unseen plan                   U40_plan.json: 40 plates, 10 per size, 8 with one hole and 2 with two; only test positions and test pairs that exist already
  python -m examples.dsm_unseen run <folder>           the plates, with the runner, checks and limits of all others
  python -m examples.dsm_unseen look <folder>          checksums and labels of the finished plates, index.csv, README

The plan is checked by examples/dsm_unseen_check.py, which shares no code with this file.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_data as dd, dsm_dataset_json as dj, dsm_dataset_plate as dp

dp.NEW_SIZES = dp.NEW_SIZES+dp.RESERVED                                                                 # only in the processes of this file (its workers import it too); the module itself stays as it is
SEED = 20261226; PLAN = 'U40_plan.json'; TABLES = dj.RES/'U40_tables.json'


def tables(workers=16):
    from examples import dsm_extra_tables as et
    et.LOG.mkdir(parents=True, exist_ok=True); ref = json.loads(et.OUT.read_text())['proof']; S = json.loads(TABLES.read_text()) if TABLES.exists() else dict(rule='the corrected rule of the 8 extra tables (dsm_extra_tables.judge), unchanged', reference='rebuilt 20 x 2.0', tables={})
    if not ref['passed']: raise SystemExit('the proof 20 x 2.0 has not passed')
    for D, d in dp.RESERVED:
        n = f'{D:g} x {d:g}'
        if S['tables'].get(n, {}).get('ok'): continue
        r = et.one(D, d, workers); r['installed'] = False; bad = et.judge(r, ref) if r['ok'] else [r['why']]
        if r['ok']: r.update(project_checks=et.project(r), old_rule=et.judge_old(r, ref) or 'passed', corrected_rule=bad or 'passed')
        if not bad and not dp.table_path(D, d).exists():
            c, _ = et.call(f'D{D:g}_d{d:g}_install', '-m', 'examples.dsm_unseen', 'install', D, d); bad = [] if c == 0 else ['install failed']
        r['installed'] = not bad and dp.table_path(D, d).exists(); r['why'] = '; '.join(bad); S['tables'][n] = r; TABLES.write_text(json.dumps(S, indent=1)); print(time.strftime('%H:%M:%S'), n, 'INSTALLED' if r['installed'] else 'NOT USED: '+r['why'], r, flush=True)
    return any(r['installed'] for r in S['tables'].values())


def plan():
    from examples import dsm_extra_plan as xp
    if (dj.RES/PLAN).exists(): print('the plan exists already; it is not made again'); return True
    rng = np.random.default_rng(SEED); P = [p for p in json.loads((dj.RES/'E1700_positions.json').read_text(encoding='utf-8'))['positions'] if p['split'] == 'test']; T = json.loads(TABLES.read_text())['tables']; sizes = [s for s in dp.RESERVED if T[f'{s[0]:g} x {s[1]:g}']['installed']]
    F, E = (json.loads((dj.RES/n).read_text(encoding='utf-8'))['plates'] for n in ('F500_plan.json', 'E1700_plan.json')); pairs = [p for p in F if p['kind'] == 'pair' and p['split'] == 'test' and p['use'] == 1], [p for p in E if p['group'] == 'C' and p['split'] == 'test' and p['use'] == 1]
    out = []; many = {}; xy = np.array([(p['x'], p['y']) for p in P]); q = lambda a, s: dict(x=a['x'], y=a['y'], diameter=s[0], depth=s[1]); name = lambda: f'U{len(out)+1:03d}'; pairs = [[L[i] for i in rng.permutation(len(L))] for L in pairs]; times = {}
    for k, s in enumerate(sizes):
        mine = []
        for _ in range(8):                                                                              # least used positions first, among them the one farthest from those this size already has
            o = [i for i, p in enumerate(P) if i not in mine and xp.fits(xy[i], s[0])]; m = min(many.get(i, 0) for i in o); o = [i for i in o if many.get(i, 0) == m]
            i = o[rng.integers(len(o))] if not mine else max(o, key=lambda i: np.hypot(*(xy[mine]-xy[i]).T).min()); mine.append(i); many[i] = many.get(i, 0)+1; out.append(dict(plate=name(), group='U', kind='unseen_size', split='test', size=list(s), position=P[i]['number'], defects=[q(P[i], s)]))
        for n, L in enumerate(pairs):                                                                   # one pair of the 510 plan and one of group C; the partner is another reserved size
            z = sizes[(k+n+1) % len(sizes)]; v = (s, z) if n == 0 else (z, s); ok = [p for p in L if all(xp.fits((a['x'], a['y']), w[0]) for a, w in zip(p['defects'], v))]; ok.sort(key=lambda p: sum(times.get(i, 0) for i in p['position'])); p = ok[0]; L.remove(p); [times.update({i: times.get(i, 0)+1}) for i in p['position']]
            out.append(dict(plate=name(), group='U', kind='unseen_size', split='test', size=list(s), position=p['position'], pair_of=p['plate'], defects=[q(a, w) for a, w in zip(p['defects'], v)]))
    for p in out: dp.check_plate(p['defects'])
    dj.dump(PLAN, dict(seed=SEED, note='for the final test on unseen hole sizes only; not part of the dataset folder', sizes=sizes, left_out_sizes=[s for s in dp.RESERVED if s not in sizes], plates=out)); print(f'{len(out)} plates, sizes {sizes}'); return True


def runner(folder, workers=8):
    from examples import dsm_extra_run as xr

    class Unseen(xr.Extra):
        PLAN = 'U40_plan.json'
    return Unseen(Path(folder), [p['plate'] for p in json.loads((dj.RES/PLAN).read_text(encoding='utf-8'))['plates']], workers=workers)


def run(folder):
    from examples import dsm_first500_kit as kit
    if (m := kit.missing()): raise SystemExit('STOPPED: '+'; '.join(m))                                # before dsm_extra_run is imported: it is not part of the tested code list
    from examples import dsm_extra_run as xr
    R = runner(folder, max(1, kit.workers()[0])); s = R.go(); a, b = (json.loads(p.read_text()) for p in (R.dir/'inputs.json', xr.HOME/'D/run/inputs.json')); bad = [k for k in ('format', 'healthy', 'material', 'records') if a[k] != b[k]]+[k for k, v in b['code'].items() if k != 'examples.dsm_extra_run' and a['code'].get(k) != v]+[k for k, v in a['tables'].items() if k in b['tables'] and b['tables'][k] != v]
    print('same code, material, healthy maps and tables as the 1,700 plates:', 'yes' if not bad else f'NO: {bad}'); return s['finished'] and not bad and not getattr(R, 'fails', [])


def look(folder):
    F = Path(folder); R = runner(folder); Q = R.done(); plan_ = {p['plate']: p for p in R.plates}; bad = [n for n in plan_ if n not in Q]; rows = []; data = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    for n, r in sorted(Q.items()):
        with np.load(R.file(r)) as z: m = json.loads(str(z['meta'])); ok = m['plate'] == n and m['defects'] == plan_[n]['defects'] and m['split'] == 'test' and m['kind'] == 'unseen_size' and m['accepted'] == r['accepted'] and z['y'].shape[:2] == (56, 7) and bool(np.isfinite(z['y']).all())
        if not ok: bad.append(n)
        if data and list(data.rglob(f'{n}.npz')): bad.append(f'{n} is in the dataset folder')
        c = [v for q in m['defects'] for v in (q['x'], q['y'], q['diameter'], q['depth'])]; rows.append([n, r['accepted'], 'test', 'unseen_size', len(m['defects']), *c, *['']*(8-len(c)), f'{"plates" if r["accepted"] else "refused"}/{n}.npz', r['file']['sha256'], '; '.join(r['problems'])])
    with open(F/'index.csv', 'w', newline='', encoding='utf-8') as h: w = csv.writer(h); w.writerow(['plate', 'accepted', 'split', 'kind', 'holes', *(f'{k}{i}_mm' for i in (1, 2) for k in ('x', 'y', 'width', 'depth')), 'file', 'sha256', 'refused_because']); w.writerows(rows)
    (F/'README.txt').write_text('Plates with hole sizes that occur in no other plate: 25 x 1.0, 25 x 1.75, 35 x 1.0 and 35 x 1.75 mm.\nONLY for the final test. Do not train on them, do not choose settings with them.\nTheir positions and pairs are test positions of TRAXIS-dataset, so neither the position nor the size occurs in training.\nplates/ accepted; refused/ refused, not to be used; run/ log and records; index.csv lists all.\n', encoding='utf-8')
    print(f'{len(rows)} plates, {sum(r[1] for r in rows)} accepted; labels and checksums', 'right' if not bad else f'WRONG or missing: {bad}'); return not bad


if __name__ == '__main__':
    c, *a = sys.argv[1:]
    if c == 'install':
        from examples import dsm_table_build as tb
        tb.install(int(float(a[0])), float(a[1])); sys.exit(0)
    sys.exit(0 if {'tables': lambda: tables(int(a[0]) if a else 16), 'plan': plan, 'run': lambda: run(a[0]), 'look': lambda: look(a[0])}[c]() else 1)
