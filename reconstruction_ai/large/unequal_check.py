"""One test of the correction for thickness and direction (unequal.py) with the finished reconstruction AI. Asked for by the user on 2026-12-28. No training, no final test.

  python -B -u -m reconstruction_ai.large.unequal_check            (in tmux; given again, it continues)

The 105 reconstruction checking plates, 10, 35 and 70 recordings, all senders, full real-life effects, the same recordings and random numbers as in differences.py. Everything was developed on training plates.
Every condition is judged with the correction as it was (one speed per plate) and with the new one. The numbers of a plate:
  own numbers   tested and healthy plate each get between half and all of the size, with their own sign (the same numbers as in differences.py)
  one sheet     both plates share a thickness error of up to 0.05 mm and a direction effect of 1% (own sign per pair); between them the thickness differs by half to all of the size, the direction effect by 0.1%
  measured      the difference in thickness was measured, with a random error of 0.01 mm (standard deviation). Only the correction gets this number, never the true one

LIMITS, committed before the test, with 35 recordings and WITHOUT measuring:
  thickness 0.03 mm, and direction 0.5%: at least 90% of the holes found and at most 8 false holes per 100 scans, each
  no extra difference: at most 2 percentage points fewer holes found than with the correction as it was
Also reported, on the same scans with 35 recordings: how much of the hole signal the correction removes. The scan is corrected twice, with and without the hole, with the same noise.

This test is TOO KIND: the differences are made with the same calculated waves that the correction uses. The simulator session checks it independently."""
import copy
import json
from pathlib import Path
import time

import numpy as np

from .core import T, THICK, load_settings, places, save_json, seed_of
from .differences import COUNTS, DRAWS, Different, own_numbers
from .unequal import NAME

TASK, LIMIT = 'thickness and direction', 1.0; LIMITS = dict(found=90., false_per_100=8., fewer=2.); ERROR = .01; COMMON = .05
own = lambda **k: dict(kind='own', sizes=k); sheet = lambda t: dict(kind='sheet', sizes=dict(thickness=t, direction=.01)); known = lambda c: dict(c, measured=True)
SMALL, LARGE = dict(thickness=.03, direction=.005), dict(thickness=.10, direction=.015)
CONDITIONS = {'no extra difference': own(), 'thickness 0.03 mm': own(thickness=.03), 'thickness 0.10 mm': own(thickness=.10), 'direction 0.5%': own(direction=.005), 'direction 1.5%': own(direction=.015), 'both small': own(**SMALL), 'both large': own(**LARGE),
              'one sheet, up to 0.01 mm': sheet(.01), 'one sheet, up to 0.03 mm': sheet(.03), 'thickness 0.03 mm, measured': known(own(thickness=.03)), 'thickness 0.10 mm, measured': known(own(thickness=.10)), 'both small, measured': known(own(**SMALL)), 'both large, measured': known(own(**LARGE))}
METHODS = {'as it was': 'speed', 'new': NAME}


def numbers(plate, c):
    """The true differences of both plates (only for making the scans)."""
    if c['kind'] == 'own': return {r: own_numbers(plate, r, c['sizes']) for r in ('tested', 'healthy')}
    r = np.random.default_rng(seed_of('one sheet', plate)); sign = lambda: r.choice((-1, 1)); N = own_numbers(plate, 'healthy', {}); a, b = dict(N), dict(N); b['thickness'] = np.asarray(r.uniform(-COMMON, COMMON)); b['direction'] = np.asarray(sign()*c['sizes']['direction']); a['thickness'] = b['thickness']+sign()*r.uniform(.5, 1)*c['sizes']['thickness']; a['direction'] = b['direction']+sign()*.001; return dict(tested=a, healthy=b)


class Plates(Different):
    condition = None

    def set(self, c): self.condition = c; self.sizes = c['sizes']; return self

    def numbers(self, plate): return numbers(plate, self.condition)


def ruler(c):
    """What a person measured: the true difference with a random error. None: nothing measured."""
    if not c.get('measured'): return None
    def f(plate, draw): n = numbers(plate, c); return float(n['tested']['thickness']-n['healthy']['thickness'])+ERROR*float(np.random.default_rng(seed_of('measured thickness', plate, draw)).standard_normal()), ERROR
    return f


def hole_signal(prep, pool, settings, i, draw, count=35, measured=None):
    """The same scan with and without its holes, both corrected -> shares: changed (size of the change against the size of the hole signal), lost (how much weaker the hole signal gets), left (healthy signal that
    stays, against the hole signal), and the estimated and true differences."""
    import torch
    from .examples import Effects, fixed_scan
    from .score import order_of
    fx = Effects(settings, pool.unit); keep = pool.signals; out = []
    for hole in (1, 0):
        class Now:
            def __call__(self, *a, **k): h, d, b = keep(*a, **k); return h, d*hole, b
        pool.signals = Now()
        try: raw, base, have, x, *_ = fixed_scan(pool, i, fx, 'real life', draw)
        finally: pool.signals = keep
        o = torch.tensor(order_of(pool.ids[i], 'all', have.cpu().numpy(), draw)[:count], device=pool.d); g, ph = fx.assumed(prep, pool.group[i:i+1], pool.phase[i:i+1], x); one = torch.ones(1, len(o), dtype=torch.bool, device=pool.d); more = {} if measured is None else dict(thickness=measured(pool.ids[i], draw)); line = prep.other.estimate(raw[o][None], base[o][None], o[None], one, g, ph, **more); u = pool.unit[fx.freq[o]][:, None]; out.append((raw[o]/u, prep.other(raw[o], base[o], o, 0*o, line, g, ph)/u, line))
    (y1, h1, l1), (y0, h0, _) = out; D = y1-y0; e = h1-h0; n = lambda v: float(v.norm()); r = dict(changed=n(e)/n(D), lost=float((e*D).sum()/D.square().sum()), left=n(y0-h0)/n(D))
    if 'thickness' in l1: r.update({k: float(l1[k][0]) for k in ('thickness', 'direction', 'base_thickness', 'base_direction')})
    return r


def summary(rows, signal):
    """Per condition, method and number of recordings: all holes, 20x0.75 and two-hole plates."""
    from .benchmarks import shallow
    from .investigate import boot
    hard = lambda d: shallow(d) and abs(d[2]-20) < .5; groups = {'all': (lambda D: True, lambda d: True), '20x0.75': (lambda D: any(map(hard, D)), hard), 'two-hole plates': (lambda D: len(D) == 2, lambda d: True)}; out = {}
    for g, (which, want) in groups.items():
        for c in COUNTS:
            A = {}
            for r in rows:
                if r['count'] != c or not which(r['defects']): continue
                e = [v for v, d in zip(r['each'], r['defects']) if want(d)]; A.setdefault((r['condition'], r['method']), {}).setdefault(r['plate'], []).append([len(e), sum(v is not None for v in e), int(r['facts'][2]), sum(v[0] for v in e if v), r['score'], r['warned']])
            first = A.get(('no extra difference', 'as it was')); base = {p: np.mean(v, 0) for p, v in first.items()} if first else {}
            for (k, m), t in A.items():
                ids = sorted(t); a = np.array([np.mean(t[p], 0) for p in ids]); b = np.array([base[p] for p in ids]); d = boot(100*(a[:, 1]-b[:, 1]), a[:, 0]); out.setdefault(g, {}).setdefault(k, {}).setdefault(m, {})[c] = dict(plates=len(ids), found=float(100*a[:, 1].sum()/a[:, 0].sum()), false_per_100=float(100*a[:, 2].mean()), position_mm=float(a[:, 3].sum()/max(a[:, 1].sum(), 1e-9)), score=float(a[:, 4].mean()), warned=float(100*a[:, 5].mean()), found_against_no_difference_as_it_was=[float(v) for v in d])
    S = {}
    for r in signal: S.setdefault((r['condition'], r['method']), []).append(r)
    for (k, m), v in S.items(): q = lambda n: float(np.median([z[n] for z in v])); out.setdefault('hole signal, 35 recordings (median)', {}).setdefault(k, {})[m] = dict(scans=len(v), changed=q('changed'), lost=q('lost'), healthy_left_against_hole=q('left'), **(dict(thickness_error_mm=float(np.sqrt(np.mean([(z['thickness']-z['true_thickness'])**2 for z in v]))), direction_error=float(np.sqrt(np.mean([(z['direction']-z['true_direction'])**2 for z in v])))) if m == 'new' else {}))
    return out


def verdict(s, method='new'):
    a = s['all']; at = lambda k, m=method: a[k][m][35]; fine = {k: bool(at(k)['found'] >= LIMITS['found']-1e-9 and at(k)['false_per_100'] <= LIMITS['false_per_100']+1e-9) for k in ('thickness 0.03 mm', 'direction 0.5%')}; k = 'no extra difference'; fine[k] = bool(at(k)['found'] >= at(k, 'as it was')['found']-LIMITS['fewer']-1e-9); return dict(limits=LIMITS, held=fine, all_held=all(fine.values()))


def with_method(settings, how): s = copy.deepcopy(settings); s['other_plate']['plate_difference'] = how; return s


def run(net, scale, limits, mixed, used, S, n, W, clock, conditions=CONDITIONS, methods=METHODS, counts=COUNTS, draws=DRAWS, guard=None, size=35, signals=True):
    """rows and hole-signal rows for the plates n. clock(): stops when the time is used up."""
    import torch

    from . import score
    from .differences import Waves
    from .prepare import Prepare
    from .store import Pool
    preps = {}
    for m, how in methods.items(): preps[m] = Prepare(scale, with_method(used, how), mixed); preps[m].limits = limits
    waves, rows, signal = Waves(), [], []
    for j in range(0, len(n), size):
        P = Pool(S, n[j:j+size], len(n[j:j+size])); d = P.signals = Plates(P, waves)
        for name, c in conditions.items():
            for m, prep in preps.items():
                if c.get('measured') and m == 'as it was': continue          # it can't use the number
                f = W/f"{name}-{m}-{j}.json".replace(' ', '_').replace('%', '').replace(',', '')
                if not f.exists():
                    clock(); d.set(c); t = time.time(); r = [dict(r, condition=name, method=m) for r in score.judge([net], prep, P, used, ('real life',), counts, ('all',), draws, guard, measured=ruler(c))]; h = []
                    for i in range(len(P)) if signals else ():
                        N = numbers(P.ids[i], c); h.append(dict(hole_signal(prep, P, used, i, 0, 35, ruler(c)), plate=P.ids[i], condition=name, method=m, **{'true_'+k: float(N['tested'][k]-N['healthy'][k]) for k in ('thickness', 'direction')}))
                    save_json(f, dict(rows=r, signal=h)); print(f'{name}, {m}, plates {j+1}-{j+len(P)}: {time.time()-t:.0f} s', flush=True)
                z = json.loads(f.read_text()); rows += z['rows']; signal += z['signal']
        del P; torch.cuda.empty_cache()
    return rows, signal


def main(dataset=None, W=None, model=None, results=None, plates=None, settings=None, conditions=CONDITIONS):
    from .core import Guard
    from .fit import load_model
    from .longer import spent
    from .store import Store
    s = settings or load_settings(); at = places(s); W = Path(W or at['work']/'plates-work'); R = Path(results or at['work']/'results'); K = W/'thickness_and_direction'; K.mkdir(parents=True, exist_ok=True); O = R/'thickness_and_direction'; O.mkdir(parents=True, exist_ok=True); ledger = R/'gpu_ledger.jsonl'; before = spent(ledger, TASK); t0 = time.time()
    def clock():
        h = before+(time.time()-t0)/3600
        if h > LIMIT: raise SystemExit(f'STOPPED: {h:.2f} of {LIMIT} hours used')
    with Guard(s, TASK, ledger) as g:
        net, prep, meta = load_model(model or W/'reconstruction.pt'); used = meta['settings']; used['limits'] = s['limits']; S = Store(dataset or at['dataset']); rows, signal = run(net, json.loads(meta['scale']), prep.limits, meta['model_config']['arrival_mixed'], used, S, S.part('reconstruction_checking')[:plates], K, clock, conditions, guard=g)
    out = summary(rows, signal); out['verdict'] = verdict(out); save_json(O/'scans.json', rows); save_json(O/'hole_signal.json', signal); save_json(O/'summary.json', out); print(json.dumps(out['verdict'])); print(f'ALL DONE, {spent(ledger, TASK):.2f} of {LIMIT} GPU hours', flush=True); return rows, out


if __name__ == '__main__': main()
