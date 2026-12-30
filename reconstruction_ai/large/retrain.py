"""Both AIs trained again with real-world differences between the two plates (varied.py) and with the new correction (unequal.py). Asked for by the user on 2026-12-28. No final test.

  python -B -u -m reconstruction_ai.large.retrain            (in one tmux session; given again, it continues; progress: TRAXIS-ai/logs/varied/state.txt)

New folder: TRAXIS-ai/varied (work, results). The old AIs, labels and results are only read. At most 26 GPU hours for all work together, with what was used before (20 for a few hours on 2026-12-29).

  1 short    two trainings of 6,000 steps on the plates of the trial, tested on the trial's own checking plates: "old mix" and "new mix" (random differences, two-hole plates and small, shallow holes more often). Both
             use the new correction, the same seed and the same plates. GO ON if the new mix finds at least 10 points more holes with the medium differences together and at most 3 points fewer without differences.
  2 long     the new mix on all 1,716 reconstruction training plates, up to 60,000 steps: as many as fit into the 26 hours together with the steps after it, but at least 30,000, otherwise stop
  3 test     the 105 reconstruction checking plates, 10, 35 and 70 recordings, 2 draws: the old AI as it was, the old AI with the new correction, and the new AI. GO ON if the new AI finds at least 90% of the holes with the small
             differences together, with at most 8 false holes per 100 scans
  4 adaptive prepare, labels, train, compare on the 52 plates as before, with the same mix. As before, the old fixed list (first round) is the main opponent and alone decides the
             verdict; the new fixed list is the second opponent
All limits are for 35 recordings, all senders, full real-life effects.

The conditions of the tests: every plate has the same numbers in every draw, each between half and all of the size. Each effect alone (first four: the numbers of differences.py), and small, medium and strong together.
The differences are made with the same calculated effects as in training and, for thickness and direction, as in the correction. So these tests are too kind. The simulator session's directly simulated signals
(thicker plate, tilted PZTs) are for testing only and are never used here."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .core import Guard, Stop, load_settings, now, places, read_json, save_json, seed_of
from .differences import own_numbers
from .unequal import NAME
from .varied import LEVELS, ROLES, fixed

TASK = 'varied'; ALL = 26.; COUNTS = (10, 35, 70); DRAWS = 2; SHORT, MOST, FEWEST, ROUND = 6000, 60000, 30000, 1000
GO_SHORT = dict(more=10., fewer=3.); GO_ADAPTIVE = dict(found=90., false_per_100=8.); TEST_HOURS = .8; PLATES = 105          # plates of the short check, by chance from the trial's own checking plates
MORE_OFTEN = dict(what='fit.more_often: as_before of the examples are chosen evenly, the rest shows these plates so many times as often', as_before=.5, two_holes=3., small_and_shallow=3.)
ADAPTIVE = dict(folder='adaptive_varied', main_opponent=None, version='seed 0', seeds=[0], passes=8, draws=5)
SINGLE = {'thickness 0.03 mm': dict(thickness=.03), 'thickness 0.10 mm': dict(thickness=.10), 'direction 0.5%': dict(direction=.005), 'direction 1.5%': dict(direction=.015), 'crosstalk 5%': dict(crosstalk=.05), 'crosstalk 30%': dict(crosstalk=.30), 'edges 10%': dict(edges=.10), 'edges 30%': dict(edges=.30)}
OWN = {'S0 and A0 errors of the PZTs': ('pzt_strength', 'pzt_delay_us'), 'pulse shape': ('pulse',), 'noise and mains hum': ('noise', 'hum')}          # these alone: strong size
NONE = 'no extra difference'; CONDITIONS = (NONE, *SINGLE, *OWN, *(f'all {l}' for l in LEVELS))
WAYS = {'old AI as it was': ('old', 'speed'), 'old AI, new correction': ('old', NAME), 'new AI': ('new', NAME)}


# ---------------------------------------------------------------- the conditions of the tests
def numbers(plate, condition, ranges):
    """The values of one plate for one condition. ranges: settings['differences']."""
    if condition in SINGLE: return {r: {k: v for k, v in own_numbers(plate, r, SINGLE[condition]).items() if k in SINGLE[condition]} for r in ROLES}
    r = np.random.default_rng(seed_of('together', plate)); half = lambda *n: r.uniform(.5, 1., n or None); sign = lambda *n: r.choice((-1., 1.), n or None); shared = sign()*half()*ranges['shared_thickness_mm'], sign()*half()*ranges['shared_direction']; apart = sign()*half(), sign()*half()
    raw = {q: dict(strength=sign(8, 2)*half(8, 2), delay=sign(8, 2)*half(8, 2), crosstalk=half(56), edges=half(4), pulse=sign(3)*half(3)) for q in ROLES}; loud, wave = half(), sign(280, 2)*half(280, 2)          # always all of them, so the levels differ only in size
    l = LEVELS.index(condition[4:]) if condition.startswith('all ') else 2; use = {v for vs in OWN.values() for v in vs}|{'thickness_mm', 'direction', 'crosstalk', 'edges'} if condition.startswith('all ') else set(OWN[condition]); size = lambda k: ranges[k][l] if k in use else 0.; out = {}
    for q, s in zip(ROLES, (.5, -.5)):
        out[q] = dict(strength=raw[q]['strength']*size('pzt_strength'), delay=raw[q]['delay']*size('pzt_delay_us'), crosstalk=raw[q]['crosstalk']*size('crosstalk'), edges=raw[q]['edges']*size('edges'), pulse=raw[q]['pulse']*size('pulse'))
        if 'direction' in use: out[q].update(thickness=shared[0]+s*apart[0]*size('thickness_mm'), direction=shared[1]+s*apart[1]*size('direction'))
    return dict(out, noise=1+loud*(size('noise')-1) if 'noise' in use else 1., hum=wave*size('hum'))


def condition(name, ranges):
    """For score.judge: None, or a function that gives the values of a scan. Every scan (names: plate, number of the scan) has values of its own, the same ones for every AI and method.
    Until 2026-12-29 all scans of a plate shared one set (REPORT.md, Later work 33)."""
    return None if name == NONE else lambda b, gen, names: fixed(numbers(f'{names[0]}, draw {names[1]}', name, ranges))


def table(rows, ways):
    """Per way, condition and number of recordings: all holes, 20x0.75, small and shallow holes, two-hole plates."""
    from .benchmarks import shallow
    hard = lambda d: shallow(d) and abs(d[2]-20) < .5; small = lambda d: d[2] <= 22 and d[3] <= 1.; yes = lambda _: True; out = {}
    for g, (which, want) in {'all': (yes, yes), '20x0.75': (lambda D: any(map(hard, D)), hard), 'small and shallow': (lambda D: any(map(small, D)), small), 'two-hole plates': (lambda D: len(D) == 2, yes)}.items():
        T = {}
        for r in rows:
            if which(r['defects']): e = [v for v, d in zip(r['each'], r['defects']) if want(d)]; T.setdefault((r['way'], r['condition'], r['count']), []).append([len(e), sum(v is not None for v in e), int(r['facts'][2]), sum(v[0] for v in e if v), r['score'], r['warned'], r['skipped']])
        for (w, c, n), v in T.items(): v = np.array(v, float); out.setdefault(g, {}).setdefault(w, {}).setdefault(c, {})[str(n)] = dict(scans=len(v), found=float(100*v[:, 1].sum()/v[:, 0].sum()), false_per_100=float(100*v[:, 2].mean()), position_mm=float(v[:, 3].sum()/max(v[:, 1].sum(), 1.)), score=float(v[:, 4].mean()), warned=float(100*v[:, 5].mean()), skipped=float(v[:, 6].mean()))
    return out


def test(models, S, plates, ranges, limits, folder, guard, conditions=CONDITIONS, ways=WAYS, size=35):
    """models {name: file}, ways {name: (model, correction, or a function that changes its settings)}. Finished parts are kept in `folder`."""
    import torch

    from . import score
    from .fit import load_model
    from .prepare import Prepare
    from .store import Pool
    from .unequal_check import with_method
    M = {k: load_model(f) for k, f in models.items()}; use = {}; rows = []; folder.mkdir(parents=True, exist_ok=True)
    for w, (m, how) in ways.items(): net, prep, z = M[m]; s = how(z['settings']) if callable(how) else with_method(z['settings'], how); s['limits'] = limits; s['differences'] = dict(ranges, on=False); p = Prepare(json.loads(z['scale']), s, z['model_config']['arrival_mixed']); p.limits = prep.limits; use[w] = net, p, s
    for j in range(0, len(plates), size):
        P = None
        for w, (net, p, s) in use.items():
            for c in conditions:
                f = folder/f"{w}-{c}-{j}.json".replace(' ', '_').replace('%', '').replace(',', '')
                if not f.exists(): P = P or Pool(S, plates[j:j+size], len(plates[j:j+size])); t = time.time(); save_json(f, [dict(r, way=w, condition=c) for r in score.judge([net], p, P, s, ('real life',), COUNTS, ('all',), DRAWS, guard, differences=condition(c, ranges))]); print(f'{w}, {c}, plates {j+1}-{j+len(P)}: {time.time()-t:.0f} s', flush=True)
                rows += read_json(f)
        P = None; torch.cuda.empty_cache()
    return rows


def show(t, ways, n='35'):
    for w in ways: [print(f"{w:26s}{c:32s}"+' | '.join(f"{v[k]['found']:5.1f}% {v[k]['false_per_100']:4.0f}" for k in map(str, COUNTS))+f"   {v[n]['position_mm']:.1f} mm", flush=True) for c, v in t['all'][w].items()]


# ---------------------------------------------------------------- the rules
def go_on_after_short(t):
    at = lambda w, c: t['all'][w][c]['35']['found']; more = at('new mix', 'all medium')-at('old mix', 'all medium'); fewer = at('old mix', NONE)-at('new mix', NONE); return dict(rule=GO_SHORT, more_with_medium=more, fewer_without=fewer, go_on=bool(more >= GO_SHORT['more']-1e-9 and fewer <= GO_SHORT['fewer']+1e-9))


def go_on_to_adaptive(t): v = t['all']['new AI']['all small']['35']; return dict(rule=GO_ADAPTIVE, found=v['found'], false_per_100=v['false_per_100'], go_on=bool(v['found'] >= GO_ADAPTIVE['found']-1e-9 and v['false_per_100'] <= GO_ADAPTIVE['false_per_100']+1e-9))


def steps_that_fit(seconds_per_step, used, adaptive_hours): n = int((ALL-used-adaptive_hours-TEST_HOURS)*3600/seconds_per_step/ROUND)*ROUND; return min(n, MOST)


def mix(frozen, s, new):
    """Settings of a training: the frozen ones with the new correction, and for the new mix the random differences and the plates shown more often."""
    q = copy.deepcopy(frozen); q['limits'] = s['limits']; q['other_plate']['plate_difference'] = NAME; q['differences'] = dict(s['differences'], on=bool(new)); q['training']['one_start_from'] = 15
    if new: q['training']['more_often'] = dict(MORE_OFTEN)
    return q


# ---------------------------------------------------------------- one step after the other
SIGNS = Path.home()/'SIGN_PROBLEM.txt'          # written by the session that checks the wave signs of the hole tables


class Guard(Guard):
    """Also stops, with everything saved, when the check of the hole tables finds a problem (user, 2026-12-28)."""
    def check(self, *a, **k):
        if SIGNS.exists(): raise Stop(f'{SIGNS.name} is there')
        return super().check(*a, **k)


class End(Exception): pass


class Next(Exception): """This process has used the graphics card for one step; the next step gets a new process, so the Guard never mistakes our own leftovers for somebody else's job."""


AGAIN = 10          # exit code of Next


class Plan:
    def __init__(self, s=None, home=None, dataset=None, old=None, frozen=None, logs=None, ledger=None, adaptive_hours=None, apart=False):
        self.apart, self.used = apart, False; s = self.s = s or load_settings(); at = places(s); self.home = Path(home or at['work']/'varied'); self.W, self.R = self.home/'work', self.home/'results'; self.logs = Path(logs or at['work']/'logs/varied'); self.dataset = Path(dataset or at['dataset']); self.old = Path(old or at['work']/'plates-work'); self.frozen = read_json(frozen or self.old/'frozen_settings.json')['settings']; self.ledger = Path(ledger or at['work']/'results/gpu_ledger.jsonl'); self.adaptive_hours = adaptive_hours; [d.mkdir(parents=True, exist_ok=True) for d in (self.W, self.R, self.logs)]

    def say(self, t, once=False):
        """once: not again if it is already in the file (every process passes the finished steps)."""
        f = self.logs/'state.txt'
        if once and f.exists() and t in f.read_text(): return
        line = f'{now()} {t}'; print(line, flush=True)
        with f.open('a') as h: h.write(line+'\n')

    def hours(self, what=''): return sum(r['seconds'] for r in map(json.loads, self.ledger.read_text().splitlines()) if r['task'].startswith(what))/3600 if self.ledger.exists() else 0.

    def work(self, name):
        if self.apart and self.used: raise Next
        self.used = True; return Guard(self.s, f'{TASK} {name}', self.ledger)

    def store(self):
        from .store import Store
        return Store(self.dataset)

    def train(self, name, settings, parts=None):
        from .fit import train
        if (self.W/f'{name}.pt').exists(): return self.W/f'{name}.pt'
        block = self.work(f'train {name}'); self.say(f"{name}: training starts, {settings['training']['steps']} steps ({self.hours():.2f} of {getattr(self, 'total', ALL):g} GPU hours used)")
        with block as g: f = train(self.dataset, settings, name, self.W, g, parts, results=self.R)
        c = read_json(self.R/f'train_{name}.json'); bad = [r['step'] for r in c['curve'] if r['loss'] is None or r['checking_score'] is None]
        if bad: raise End(f'{name}: invalid numbers at steps {bad}')
        self.say(f"{name}: finished, best checking score {c['best_checking_score']:.3f}, {c['seconds']/c['steps_done']:.3f} s per step"); return f

    def short(self):
        out = self.R/'short_check.json'
        if out.exists(): return read_json(out)
        from .trial import divide
        S = self.store(); a, b = divide(S, dict(self.frozen, limits=self.s['limits'])); known = set(S.part('reconstruction_checking')); b = [i for i in b if i not in known]; b = sorted(np.random.default_rng(seed_of('short check')).permutation(b)[:PLATES].tolist()); files = {}          # the 105 plates stay closed until the long training is done
        for name, new in (('old mix', False), ('new mix', True)): q = mix(self.frozen, self.s, new); q['training'].update(steps=SHORT, check_every=SHORT//2, seed=0); files[name] = self.train('short_'+name.replace(' ', '_'), q, (a, b))
        ways = {k: (k, NAME) for k in files}
        with self.work('short check') as g: rows = test(files, S, b, self.s['differences'], self.s['limits'], self.W/'short_check', g, (NONE, *(f'all {l}' for l in LEVELS)), ways)
        t = table(rows, ways); show(t, ways); r = dict(go_on_after_short(t), table=t, plates=len(b), training_plates=len(a), seconds_per_step={k: read_json(self.R/f"train_short_{k.replace(' ', '_')}.json")['seconds']/SHORT for k in files}, made=now()); save_json(out, r); return r

    def long_settings(self): return mix(self.frozen, self.s, True)

    def long(self, seconds_per_step):
        if (self.logs/'HOLD').exists(): raise End(f"held before the long training: {(self.logs/'HOLD').read_text().strip()}")
        f = self.W/'steps.json'
        if not f.exists():
            n = steps_that_fit(seconds_per_step, self.hours(), self.adaptive_hours); self.say(f'long training: {seconds_per_step:.3f} s per step, {self.hours():.2f} of {ALL:g} GPU hours used, {self.adaptive_hours:.2f} kept for the adaptive AI: {n} steps')
            if n < FEWEST: raise End(f'only {n} steps fit, at least {FEWEST} are planned')
            save_json(f, dict(steps=n, made=now()))
        n = read_json(f)['steps']; q = self.long_settings(); q['training'].update(steps=n, check_every=max(1, n//10), seed=0); return self.train('reconstruction', q)

    def ways(self): return WAYS

    def test105(self, model):
        out = self.R/'reconstruction_105.json'
        if out.exists(): return read_json(out)
        S = self.store()
        with self.work('test 105') as g: rows = test(dict(old=self.old/'reconstruction.pt', new=model), S, S.part('reconstruction_checking'), self.s['differences'], self.s['limits'], self.W/'test_105', g, ways=self.ways())
        t = table(rows, self.ways()); show(t, self.ways()); save_json(self.R/'reconstruction_105_scans.json', rows); r = dict(go_on_to_adaptive(t), table=t, made=now()); save_json(out, r); return r

    def adaptive(self, model):
        from . import adaptive as ad
        import torch
        c = dict(self.s['adaptive'], **ADAPTIVE, main_list=str(self.old/'adaptive/tables.json')); s = json.loads(torch.load(model, map_location='cpu', weights_only=True)['settings']); s['adaptive'] = c; s['limits'] = self.s['limits']; R = self.R/c['folder']; R.mkdir(parents=True, exist_ok=True)
        def go(step, done, f):
            if done.exists(): return
            block = self.work(f'adaptive {step}'); self.say(f'adaptive AI, {step}: starts ({self.hours():.2f} of {ALL:g} GPU hours used)')
            with block as g: r = f(ad.Setup(self.dataset, [model], s, self.W/c['folder'], g, R))
            if r is not None: save_json(done, r)
            self.say(f'adaptive AI, {step}: finished')
        A = self.W/c['folder']; go('prepare', A/'tables.json', ad.prepare); go('labels', R/'labels.json', ad.labels)
        for k in c['seeds']: go(f'train seed {k}', A/f'{ad.name_of(k)}.pt', lambda u: ad.train(u, ad.name_of(k), k))
        go('compare', R/'adaptive_checking.json', lambda u: ad.compare(u, 'adaptive_checking', seeds=c['seeds'][1:])); return read_json(R/'adaptive_checking.json')

    def run(self):
        first = read_json(self.home.parent/'results/thickness_and_direction/summary.json')['verdict'] if self.adaptive_hours is None else None
        if first is not None and not first['held'][NONE]: raise End('the correction makes plates without extra differences worse by more than 2 points')
        self.adaptive_hours = self.adaptive_hours or read_json(self.logs/'adaptive_hours.json')['hours']; r = self.short(); self.say(f"short check: {r['more_with_medium']:+.1f} points with medium differences (needs +{GO_SHORT['more']:g}), {-r['fewer_without']:+.1f} without differences (at most -{GO_SHORT['fewer']:g}): {'go on' if r['go_on'] else 'STOP'}", True)
        if not r['go_on']: raise End('the short check says no')
        model = self.long(r['seconds_per_step']['new mix']); r = self.test105(model); self.say(f"test on the 105 plates: small differences, 35 recordings: {r['found']:.1f}% found, {r['false_per_100']:.1f} false holes per 100 scans: {'go on' if r['go_on'] else 'STOP'}", True)
        if not r['go_on']: raise End('the new reconstruction AI misses the limits for the adaptive AI')
        r = self.adaptive(model); d = r['senders']['all']['benchmarks']['groups']['all plates']['adaptive_AI_minus_fixed_list']; self.say(f"adaptive AI minus fixed list {d['difference']:+.4f} ({d['low']:+.4f} to {d['high']:+.4f}), {r['senders']['all']['benchmarks']['verdict']} (main opponent: the old fixed list)"); self.say(f'ALL DONE, {self.hours():.2f} of {ALL:g} GPU hours used')


def one(plan):
    """One process: goes on until the graphics card is needed a second time. -> exit code"""
    try: plan.run(); return 0
    except Next: return AGAIN
    except End as e: plan.say(f'STOPPED: {e}'); return 1
    except BaseException as e: plan.say(f'STOPPED by {type(e).__name__}: {e}'); raise


def settled(seconds=120):
    """Waits until the load of our own last process is gone (only that: whether the card is free, the Guard decides)."""
    from adaptive_ai.guard import gpu_utilization
    end = time.time()+seconds
    while time.sleep(3) or (gpu_utilization() > 20 and time.time() < end): pass


def every(command):
    """One process after the other until the plan ends. -> exit code of the last one"""
    while True:
        settled(); code = subprocess.run(command, env=dict(os.environ, PYTHONUNBUFFERED='1')).returncode
        if code != AGAIN: return code


if __name__ == '__main__':
    if sys.argv[1:] == ['one']: sys.exit(one(Plan(apart=True)))
    p = Plan(); p.say(f'PLAN START ({p.hours():.2f} of {ALL:g} GPU hours used)'); sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.retrain', 'one']))
