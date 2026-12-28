"""The plates for the adaptive AI (A500_plan.json) and the user's real plates (R06_plan.json), with the runner, checks and limits of the 1,700 plates. Every command can be given again and continues.

  python -m examples.dsm_adaptive_run trial [workers]       5 plates of batch 1; labels read back; seconds per job
  python -m examples.dsm_adaptive_run estimate              time and disk space of everything, from the 5 plates. Exit 1 if over 10 hours or not more than 100 GB stay free
  python -m examples.dsm_adaptive_run 1 | real | 2 [workers]
  python -m examples.dsm_adaptive_run glue 1|real|2         checks the glue parts against the plates, independently of the glue tool
  python -m examples.dsm_adaptive_run time2                 exit 1 if batch 2 does not fit into what is left of the 10 hours
  python -m examples.dsm_adaptive_run status | verify | finish
  python -m examples.dsm_adaptive_run stop                  the running step ends after its running jobs

New walls and fits go to TRAXIS-adaptive-calculation (large, only needed for making plates); dataset-1700 is only read.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import csv
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_data as dd, dsm_dataset_json as dj, dsm_first500_kit as kit, dsm_first500_run as fr, dsm_store as st

dp = fr.dp; H = Path('/mnt/nvme/hunter'); HOME = H/'TRAXIS-adaptive'; CALC = H/'TRAXIS-adaptive-calculation'; REAL = H/'real_plate_predictions'; OUT = {'1': HOME/'batch_1', '2': HOME/'batch_2', 'real': REAL, 'trial': CALC/'trial'}; GLUE = {'1': HOME/'glue_parts/batch_1', '2': HOME/'glue_parts/batch_2', 'real': REAL/'glue_parts'}
OBLIQUE = 'ValueError: straight path too oblique for the fixed contour'; MOST_PAIRS = 5; WORKERS = 12; HOURS = 10.; FREE_GB = 100.; T0 = CALC/'started.json'; PAIRS = [(c, r) for c in range(8) for r in range(8) if r != c]


class Adaptive(fr.Run):
    """As examples/dsm_extra_run.Extra: a wall that is too oblique only leaves out its plates; every other failed job stops the run."""
    PLAN = 'A500_plan.json'; DISK = FREE_GB

    def __init__(self, out, plates, **k):
        super().__init__(root=CALC, out=out, plates=plates, **k); f = self.dir/'not_possible.json'; self.skip = json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}

    def sizes(self): return sorted({*dp.SIZES, *((q['diameter'], q['depth']) for p in json.loads(self.plan_file.read_text(encoding='utf-8'))['plates'] for q in p['defects'])})

    def log(self, s): self.fails = getattr(self, 'fails', [])+([s] if s.startswith('FAILED ') else []); super().log(s)

    def pairs(self): return {frozenset((q['x'], q['y']) for q in p['defects']) for p in self.plates if p['plate'] in self.skip}

    def failed(self, kind, name, error, J):
        if kind != 'wall' or error != OBLIQUE: return False
        n = [k for k, v in J.items() if name in v[2]]
        for k in n: J.pop(k); self.skip[k] = f'not possible with this method: {name}: {error}'
        st.dump(self.dir/'not_possible.json', self.skip); self.log(f'NOT POSSIBLE {", ".join(n) or "(no more plates)"}: {name}: {error}'); m = len(self.pairs()); return f'{m} pairs are not possible (more than {MOST_PAIRS})' if m > MOST_PAIRS else True


class Real(Adaptive): PLAN = 'R06_plan.json'


def plates(n='A500_plan.json'): return json.loads((dj.RES/n).read_text(encoding='utf-8'))['plates']


def group(g, workers=WORKERS):
    if g == 'real': return Real(REAL, [p['plate'] for p in plates(Real.PLAN)], limit=1., workers=workers)
    n = [p['plate'] for p in plates() if p['batch'] == int(g)]; n = [n[i] for i in np.random.default_rng(int(g)).permutation(len(n))]; return Adaptive(OUT[g], n, workers=workers)


def shared():
    (CALC/'shared').mkdir(parents=True, exist_ok=True); [(CALC/d).mkdir(exist_ok=True) for d in ('walls', 'fits')]
    for p in (dd.DATA/'shared').iterdir():
        if not (CALC/'shared'/p.name).exists(): shutil.copy2(p, CALC/'shared'/p.name)
    st.check(CALC/'shared'/fr.rs.HEALTHY)


def look(R, P):
    """Labels read back from the files."""
    ok = True
    for p in P:
        r = R.records().get(p['plate'])
        if not r: ok = False; print(p['plate'], 'not made'); continue
        with np.load(R.file(r)) as z: m = json.loads(str(z['meta'])); same = m['plate'] == p['plate'] and m['defects'] == p['defects'] and all(m[k] == p[k] for k in ('split', 'kind', 'group')) and m['accepted'] == r['accepted'] and z['y'].shape[:2] == (56, 7) and bool(np.isfinite(z['y']).all())
        ok &= same
        if not same or len(P) < 20: print(p['plate'], p['split'], [(q['x'], q['y'], q['diameter'], q['depth']) for q in m['defects']], 'accepted' if r['accepted'] else f'refused {r["problems"]}', 'labels right' if same else 'LABELS WRONG')
    return ok


def trial(workers):
    P = [p for p in plates() if p['batch'] == 1]; one = lambda s: next(p for p in P if p['kind'] == 'one' and (p['defects'][0]['diameter'], p['defects'][0]['depth']) == s); pick = [one((20, .75)), one((22.5, 1.75)), one((40, 2.)), *[p for p in P if p['kind'] == 'pair'][:2]]; R = Adaptive(OUT['trial'], [p['plate'] for p in pick], limit=1., workers=workers); s = R.go()
    if R.took: st.dump(R.dir/'seconds.json', {k: float(np.mean([t for q, t in R.took.values() if q.startswith(k)])) for k in ('wall', 'fit', 'plate')})
    ok = s['plates'] == 5 and not s['stopped'] and look(R, pick); print('trial', 'PASSED' if ok else 'FAILED'); return ok


def cost(g):
    J = group(g).jobs(group(g).records()); return {k: sum(v[0].startswith(k) for v in J.values()) for k in ('wall', 'fit', 'plate')}


def hours(n, sec, workers=WORKERS): return (sum(n[k]*sec[k] for k in n)/workers*1.1+n['plate']*1.6)/3600+.05            # 1.1: waiting at the ends; 1.6 s per plate: glue parts of the 1,718 training plates, scaled to 12 workers


def estimate():
    sec = json.loads((OUT['trial']/'run/seconds.json').read_text()); tot = 0.; gb = 0.; print('seconds per job:', {k: round(v) for k, v in sec.items()})
    for g in ('1', 'real', '2'): n = cost(g); h = hours(n, sec); d = sum(n[k]*kit.SIZE_MB[k] for k in n)*1e6/2**30+n['plate']*.0021; tot += h; gb += d; print(f'{g}: {n["wall"]} walls, {n["fit"]} fits, {n["plate"]} plates: {h:.1f} h, {d:.0f} GB')
    free = shutil.disk_usage(CALC).free/2**30; used = (time.time()-json.loads(T0.read_text())['time'])/3600 if T0.exists() else 0.; ok = tot+used < HOURS and free-gb > FREE_GB; print(f'together {tot:.1f} h, {gb:.0f} GB; {free:.0f} GB free now, {free-gb:.0f} GB afterwards; estimate', 'PASSED' if ok else 'FAILED'); return ok


def time2():
    a, n = cost('1'), cost('2'); assert not a['plate'], 'batch 1 is not finished'; sec = json.loads((OUT['trial']/'run/seconds.json').read_text()); full = {k: 0 for k in n}
    S = json.loads((CALC/'batch_1_hours.json').read_text()); made = S['jobs']; slow = max(1., S['hours']/hours(made, sec)); h = hours(n, sec)*slow; used = (time.time()-json.loads(T0.read_text())['time'])/3600; ok = used+h < HOURS; print(f'{used:.2f} h used, batch 2 needs about {h:.2f} h (batch 1 took {slow:.2f} times the estimate at least 1): {"fits" if ok else "DOES NOT FIT"} into {HOURS:g} h'); return ok


def make(g, workers):
    G = group(g, workers); f = CALC/f'batch_{g}_hours.json'; n = cost(g); t = time.time(); s = G.go(); over = bool(s['stopped']) and 'planned plates are refused (more than' in s['stopped']; old = json.loads(f.read_text()) if f.exists() else dict(hours=0., jobs=n); st.dump(f, dict(hours=old['hours']+(time.time()-t)/3600, jobs=old['jobs']))
    other = [(n, r['problems']) for n, r in G.records().items() if not r['accepted'] and not all(b.startswith('causality') for b in r['problems'])]
    if other or getattr(G, 'fails', []) or len(G.pairs()) > MOST_PAIRS: print(f'{g}: STOP: refused for another reason {other[:5]}; failed jobs {getattr(G, "fails", [])[:5]}; pairs not possible {len(G.pairs())}'); return False
    if not s['finished']: print(f'{g} stopped: {s["stopped"]}'+('; more than 10 % refused' if over else '')); return False
    return look(G, [p for p in G.plates if p['plate'] not in G.skip])


def part(a):
    """Error of the sum of the stored parts against the spectra in the plate."""
    plate, q = a
    if not q.exists(): return plate.stem, None, 'no parts file'
    with np.load(plate) as z, np.load(q) as p:
        P = p['parts'].astype(complex); t = P.sum((1, 3)); f = lambda u, v: float((np.linalg.norm(u-v, axis=-1)/np.linalg.norm(v, axis=-1)).max()); e = max(f(np.stack([t[c, r] for c, r in PAIRS]), z['response_direct']), f(np.stack([t[c, c] for c in range(8)]), z['response_drive']))
        return plate.stem, e, '' if P.shape[:4] == (8, 2, 8, 2) and str(p['plate_sha256']) == st.sha(plate) and np.isfinite(P).all() and e <= 1e-5 else f'wrong: {e:.1e}'


def glue(g):
    F = sorted((OUT[g]/'plates').glob('*.npz')); acc = {n for n, r in group(g).records().items() if r['accepted']}
    with mp.Pool(8) as pool: R = pool.map(part, [(p, GLUE[g]/f'{p.stem}.parts.npz') for p in F], 4)
    stray = {p.name[:-10] for p in GLUE[g].glob('*.parts.npz')}-{p.stem for p in F}; bad = {n: w for n, e, w in R if w}; ok = not bad and not stray and {p.stem for p in F} == acc and bool(F); s = dict(plates=len(F), done=len(R)-len(bad), largest_error=max((e for _, e, _ in R if e is not None), default=None), limit=1e-5, failures=bad, passed=ok); st.dump(GLUE[g]/'SUMMARY.json', s); print(s); return ok


def finish():
    """index.csv, READMEs and checksums."""
    size = lambda q: f'{q["diameter"]:g}x{q["depth"]:g}'; made = [g for g in ('1', '2', 'real') if (OUT[g]/'run/records.jsonl').exists()]; info = {}
    for g in made:
        R = group(g).records(); by = {p['plate']: p for p in (plates(Real.PLAN) if g == 'real' else plates())}; info[g] = dict(made=len(R), accepted=sum(r['accepted'] for r in R.values()), refused={n: r['problems'] for n, r in R.items() if not r['accepted']}, not_possible=list(group(g).skip), accepted_by_size={}, rows=[])
        for n, r in sorted(R.items()):
            D = r['defects']
            if r['accepted']: [info[g]['accepted_by_size'].setdefault(s, [0, 0]) for s in {size(q) for q in D}]
            for s in {size(q) for q in D} if r['accepted'] else (): info[g]['accepted_by_size'][s][len(D)-1] += 1
            e = lambda i, k: D[i][k] if len(D) > i else ''; info[g]['rows'].append(dict(plate=n, group=by[n]['group'], split=by[n]['split'], accepted=r['accepted'], holes=len(D), **{f'{k}{i+1}': e(i, k) for i in (0, 1) for k in ('x', 'y', 'diameter', 'depth')}, file=f'{OUT[g].name}/{r["file"]["path"]}' if g != 'real' else r['file']['path'], sha256=r['file']['sha256']))
    for d, G in ((HOME, [g for g in made if g != 'real']), (REAL, [g for g in made if g == 'real'])):
        rows = [r for g in G for r in info[g].pop('rows')]
        if not rows: continue
        with open(d/'index.csv', 'w', newline='', encoding='utf-8') as h: c = csv.DictWriter(h, list(rows[0])); c.writeheader(); c.writerows(rows)
        for n in ('A500_plan.json', 'A500_plan_check.json', 'A500_positions.csv') if d == HOME else ('R06_plan.json',): shutil.copy2(dj.RES/n, d/n)
        st.dump(d/'SUMMARY.json', {g: info[g] for g in G})
    T = 'index.csv lists every plate with holes, sizes (mm) and checksum. plates/ = accepted; refused/ = failed the early-signal check, never use them; run/ = logs. glue_parts/ = S0 and A0 parts of each accepted plate, for other glue thicknesses.\n'
    (HOME/'README.txt').write_text('TRAXIS-adaptive: simulated plates for training the adaptive AI, all labelled "train". New hole positions that the reconstruction AI never saw.\nNot for the reconstruction AI, not for checking, not for the final test. Same method, checks and limits as the 1,700 plates.\n'+T+'Sizes: only the 17 training sizes. The four unseen sizes are not in here.\n')
    if REAL.exists(): (REAL/'README.txt').write_text('real_plate_predictions: simulated signals of the real plates P02 to P06, to compare with measurements.\nNEVER for training, and never for choosing settings. Label in every file: split "real_plate_prediction".\n'+T)
    ok = True
    for d in (HOME, REAL):
        F = sorted(p for p in d.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
        with mp.Pool(8) as pool: S = pool.map(st.sha, F)
        (d/'SHA256SUMS.txt').write_text(''.join(f'{s}  {p.relative_to(d).as_posix()}\n' for s, p in zip(S, F))); print(d.name, len(F), 'files', f'{sum(p.stat().st_size for p in F)/1e9:.2f} GB')
    print(json.dumps(info, indent=1)); return ok


if __name__ == '__main__':
    c = sys.argv[1]; w = min(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else WORKERS, WORKERS)
    try:
        if c in ('trial', '1', '2', 'real'):
            if (m := kit.missing()): raise fr.Halt('; '.join(m))
            shared(); w = max(1, min(w, kit.workers()[0]))
            if not T0.exists(): st.dump(T0, dict(time=time.time(), text=kit.now()))
            sys.exit(0 if (trial(w) if c == 'trial' else make(c, w)) else 1)
        if c in ('estimate', 'time2', 'finish'): sys.exit(0 if dict(estimate=estimate, time2=time2, finish=finish)[c]() else 1)
        if c == 'glue': sys.exit(0 if glue(sys.argv[2]) else 1)
        if c == 'stop':
            for g, d in OUT.items():
                if (d/'run/running.json').exists(): (d/'run/STOP').touch(); print(f'{g}: ends after its running jobs (up to about 10 minutes)')
            sys.exit(0)
        for g in ('1', 'real', '2'):
            if (OUT[g]/'run').exists(): print(f'--- {g}'); getattr(group(g), c)()
    except (fr.Halt, st.BadFile) as e: print(f'STOPPED: {e}'); sys.exit(2)
