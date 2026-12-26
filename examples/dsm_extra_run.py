"""The extra plates (E1700_plan.json) and the 200 new positions, with the runner of the 510 plates. Every command can be given again and continues.

  python -m examples.dsm_extra_run positions [workers]      fit and own wall of every new position, into <data>/fits and <data>/walls
  python -m examples.dsm_extra_run trial [workers]          4 plates, one of each group, one with a 22.5 mm recess; labels read back; <data>/extra/trial
  python -m examples.dsm_extra_run run [workers]            groups A, D, C, B, each in <data>/extra/<group>
  python -m examples.dsm_extra_run status | verify
  python -m examples.dsm_extra_run stop                     the running step ends after its running jobs; nothing after it is started
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import json
import sys

import numpy as np

from examples import dsm_data as dd, dsm_dataset_json as dj, dsm_first500_kit as kit, dsm_first500_run as fr, dsm_store as st

dp = fr.dp; ORDER = 'ADCB'; OBLIQUE = 'ValueError: straight path too oblique for the fixed contour'; MOST_PAIRS = 5; HOME = dd.DATA/'extra'


class Extra(fr.Run):
    PLAN = 'E1700_plan.json'; DISK = 30.

    def __init__(self, out, plates, **k):
        super().__init__(root=dd.DATA, out=out, plates=plates, **k); f = self.dir/'not_possible.json'; self.skip = json.loads(f.read_text(encoding='utf-8')) if f.exists() else {}

    def sizes(self): return sorted({*dp.SIZES, *((q['diameter'], q['depth']) for p in json.loads(self.plan_file.read_text(encoding='utf-8'))['plates'] for q in p['defects'])})

    def log(self, s):
        self.fails = getattr(self, 'fails', [])+([s] if s.startswith('FAILED ') else []); super().log(s)

    def pairs(self): return {frozenset((q['x'], q['y']) for q in p['defects']) for p in self.plates if p['plate'] in self.skip}

    def failed(self, kind, name, error, J):
        """Only a wall that fails with exactly the 'too oblique' error: the plates that need it are recorded as not possible and left out (user, 2026-12-25)."""
        if kind != 'wall' or error != OBLIQUE: return False
        n = [k for k, v in J.items() if name in v[2]]
        for k in n: J.pop(k); self.skip[k] = f'not possible with this method: {name}: {error}'
        st.dump(self.dir/'not_possible.json', self.skip); self.log(f'NOT POSSIBLE {", ".join(n) or "(no more plates)"}: {name}: {error}'); m = len(self.pairs()); return f'{m} pairs are not possible (more than {MOST_PAIRS})' if m > MOST_PAIRS else True


class Positions(Extra):
    """Walls and fits only, no plate."""
    PLAN = 'F500_plan.json'

    def __init__(self, **k): super().__init__(HOME/'positions', [], **k); self.new = [(q['x'], q['y']) for q in json.loads((dj.RES/'E1700_positions.json').read_text(encoding='utf-8'))['positions'] if q['origin'] == 'new']

    def failed(self, *a): return False

    def jobs(self, R):
        J = {}; L = dp.wall_limits(dp.pf.Material()); root = str(self.root)
        for a in self.new:
            w = dp.wall_class(a, a)[1:]
            if not st.ready(self.root/f'fits/x{a[0]:g}_y{a[1]:g}.npy'): J[f'fit {a}'] = ('fit', dict(root=root, fit=a), [])
            if not st.ready(dp.wall_path(self.root/'walls', *w, L)): J[f'wall {w[0]} -> {w[1]}'] = ('wall', dict(root=root, wall=w), [])
        return J


def plates(): return json.loads((dj.RES/Extra.PLAN).read_text(encoding='utf-8'))['plates']


def group(g, workers=fr.WORKERS):
    n = [p['plate'] for p in plates() if p['group'] == g]; n = [n[i] for i in np.random.default_rng(ord(g)).permutation(len(n))]; return Extra(HOME/g, n, workers=workers)


def trial(workers):
    P = plates(); new = lambda p: p['group'] != 'D' or any(q['diameter'] == 22.5 for q in p['defects']); pick = [next((p for p in L if new(p)), L[0]) for g in 'ABCD' if (L := [p for p in P if p['group'] == g and p['split'] == 'train'])]; R = Extra(HOME/'trial', [p['plate'] for p in pick], limit=1., workers=workers); s = R.go(); ok = s['plates'] == len(pick) and not s['stopped']
    for p in pick:
        r = R.records().get(p['plate'])
        if not r: ok = False; print(p['plate'], 'not made'); continue
        with np.load(R.file(r)) as z: m = json.loads(str(z['meta'])); same = m['plate'] == p['plate'] and m['defects'] == p['defects'] and all(m[k] == p[k] for k in ('split', 'kind', 'group')) and z['y'].shape[:2] == (56, 7) and bool(np.isfinite(z['y']).all())
        ok &= same; print(p['plate'], p['group'], p['split'], m['defects'], 'accepted' if r['accepted'] else f'refused {r["problems"]}', 'labels right' if same else 'LABELS WRONG')
    print('trial', 'PASSED' if ok else 'FAILED'); return ok


def run(workers):
    pairs = set()
    for g in ORDER:
        if not any(p['group'] == g for p in plates()): continue
        G = group(g, workers); s = G.go(); pairs |= G.pairs(); over = bool(s['stopped']) and s['stopped'].endswith(')') and 'planned plates are refused (more than' in s['stopped']
        other = [(n, r['problems']) for n, r in G.records().items() if not r['accepted'] and not all(b.startswith('causality') for b in r['problems'])]
        if other or getattr(G, 'fails', []) or len(pairs) > MOST_PAIRS: print(f'group {g}: STOP: refused for another reason {other[:5]}; failed jobs {getattr(G, "fails", [])[:5]}; pairs not possible {len(pairs)} (at most {MOST_PAIRS}); the next groups are not started'); return False
        if not s['finished'] and not over: print(f'group {g} stopped: {s["stopped"]}; the next groups are not started'); return False
        print(f'group {g}: '+('more than 10 % refused, going on with the next group' if over else 'finished'), flush=True)
    return True


if __name__ == '__main__':
    c = sys.argv[1]
    try:
        if c in ('positions', 'trial', 'run'):
            if (m := kit.missing()): raise fr.Halt('; '.join(m))
            w = max(1, kit.workers()[0]); w = min(w, int(sys.argv[2])) if len(sys.argv) > 2 else w; sys.exit(0 if {'positions': lambda: Positions(workers=w).go()['finished'], 'trial': lambda: trial(w), 'run': lambda: run(w)}[c]() else 1)
        if c == 'stop':
            for d in (HOME/n for n in ('positions', 'trial', *ORDER)):
                if (d/'run/running.json').exists(): (d/'run/STOP').touch(); print(f'{d.name}: ends after its running jobs (up to about 10 minutes)')
            sys.exit(0)
        for g in ORDER:
            R = group(g)
            if R.dir.exists(): print(f'--- group {g}'); getattr(R, c)()
    except (fr.Halt, st.BadFile) as e: print(f'STOPPED: {e}'); sys.exit(2)
