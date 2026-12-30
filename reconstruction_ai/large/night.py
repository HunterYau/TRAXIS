"""The night of 2026-12-30: eight views, one more fine-tuning, one choice, the adaptive AI with it, copies of the real plates, and everything the final test needs (user). Plan, limits and the rules for decisions, committed
before any result: rehearsal/REPORT.md, Later work 36.

  python -B -u -m reconstruction_ai.large.night          (started by logs/varied_8/night.sh; given again, it continues; progress: TRAXIS-ai/logs/varied_8/state.txt)

A step that breaks is written down (results/problem_NAME.json) and left out together with what needs it; the others go on. Removing the problem file lets it run again. The final test itself: night_final.py."""
import copy
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from adaptive_ai.guard import Stop

from .adaptive_final import EXISTING, MAIN, MEDIUM, MODEL_SHA, OLD, PRACTISED
from .core import now, places, read_json, save_json
from .extra import mean_errors
from .fit import digest_of
from .repeat import N, REAL, Repeat, own_places
from .retrain import End, Next, NONE, condition, every, one
from .tune_plan import MIX, SHOWN, exact, tune_settings
from . import safeguard as G

TOTAL, ROUND, KEPT, START = 40., 5., 4., 24.62; NOW, VIEWS, TUNED, BOTH = 'AI in use', 'eight views', 'fine-tuned', 'fine-tuned, eight views'; SIMPLE = (NOW, TUNED, VIEWS, BOTH)          # from simple to complicated: eight views need eight drawings per map
CASES = tuple((c, n) for c in (MAIN, MEDIUM) for n in (35, 70)); LIMITS = dict(position_mm=.4, strict_points=5., fewer_found=1., more_false=1., healthy=1.); WRONG = dict(fewer_found=10., more_false=10.); NEVER_HEALTHY = 2.; EQUAL = dict(position_mm=.2, strict_points=2.5)
DRAWS = {1: [0, 1], 2: [2, 3]}; SCANS = 500; TINY = 1e-9
SHARES, REPAIRED = (.15, .5), .02;  TRIAL = dict(steps=1500, check_every=1500, seed=3); LONG = dict(steps=12000, lr=.0001, check_every=4000, seed=2, use_last=True); MANY = dict(share=.2, most=160); PICKED = 240


# ---------------------------------------------------------------- rules, only arithmetic
def table_of(rows):
    """Rows of one AI -> the four cases and their average."""
    out = {}
    for c, n in CASES: R = [r for r in rows if (r['condition'], r['count']) == (c, n)]; m = mean_errors([dict(each=r['each'], false=r['facts'][2]) for r in R]); g = G.groups(R); out[f'{c}, {n}'] = dict(m, strict=g['all plates'][G.ALL], strict_two_holes=g['two-hole plates'][G.ALL] if 'two-hole plates' in g else None, map_score=float(np.mean([r['score'] for r in R])))
    out['average'] = {k: float(np.mean([out[f'{c}, {n}'][k] for c, n in CASES])) for k in ('found', 'false_per_100', 'position', 'width', 'depth', 'strict', 'map_score')}; return out


def judged(old, new, healthy=None):
    """The user's limits for one version against the AI in use. healthy {condition: false holes per 100 scans} or None (not tested)."""
    a, b = old['average'], new['average']; d = dict(position_mm=a['position']-b['position'], strict_points=b['strict']-a['strict'], fewer_found=a['found']-b['found'], more_false=b['false_per_100']-a['false_per_100'])
    held = dict(better=d['position_mm'] >= LIMITS['position_mm']-TINY or d['strict_points'] >= LIMITS['strict_points']-TINY, found=d['fewer_found'] <= LIMITS['fewer_found']+TINY, false=d['more_false'] <= LIMITS['more_false']+TINY); held.update({} if healthy is None else dict(healthy=max(healthy.values()) <= LIMITS['healthy']+TINY))
    broken = not np.isfinite(list(b.values())).all() or d['fewer_found'] > WRONG['fewer_found'] or d['more_false'] > WRONG['more_false']; return dict(difference=d, healthy_false_per_100=healthy, held={k: bool(v) for k, v in held.items()}, all_held=bool(all(held.values())), something_is_wrong=bool(broken))


def choose(first, second, both, tables):
    """first, second: verdicts with the first and the new random draws, both: with all together, {version: judged(...)}. -> the version, and whether the final test may use it.
    A version that meets every limit with both sets of draws is 'met'. One that misses a limit in one set, but meets all of them with all draws together, is 'by judgement': the miss is within chance; the final test then waits for the user."""
    healthy_ok = lambda v: all(j[v]['healthy_false_per_100'] is not None and max(j[v]['healthy_false_per_100'].values()) <= NEVER_HEALTHY+TINY for j in (first, second)); new = [v for v in SIMPLE[1:] if v in first and v in second and not any(j[v]['something_is_wrong'] for j in (first, second, both)) and healthy_ok(v)]
    met = [v for v in new if first[v]['all_held'] and second[v]['all_held']]; fine = [v for v in new if v not in met and both[v]['all_held']]
    def best(L):
        a = lambda v: tables[v]['average']; top = L[0]
        for v in L[1:]:                                                # from simple to complicated: the next one must be clearly better
            if a(top)['position']-a(v)['position'] > EQUAL['position_mm']+TINY or a(v)['strict']-a(top)['strict'] > EQUAL['strict_points']+TINY and a(v)['position'] <= a(top)['position']+EQUAL['position_mm']: top = v
        return top
    if met: return dict(chosen=best(met), how='met', final_test_may_use_it=True, met=met, by_judgement=fine)
    if fine: return dict(chosen=best(fine), how='by judgement', final_test_may_use_it=False, met=met, by_judgement=fine)
    return dict(chosen=NOW, how='no new version is good enough', final_test_may_use_it=True, met=met, by_judgement=fine)


def pick_share(tables):
    """tables {name: table_of}, NOW and the trials by their share -> the share with the smallest average position plus width error among those that lose at most 1 point of holes and add at most 1 false hole per 100; none: the smaller share."""
    a = tables[NOW]['average']; ok = [s for s in SHARES if a['found']-tables[str(s)]['average']['found'] <= LIMITS['fewer_found']+TINY and tables[str(s)]['average']['false_per_100']-a['false_per_100'] <= LIMITS['more_false']+TINY]; return min(ok, key=lambda s: (tables[str(s)]['average']['position']+tables[str(s)]['average']['width'], s)) if ok else SHARES[0]


def night_settings(settings, file, ranges, share, tune):
    s = tune_settings(settings, file, ranges); t = s['training']; t.update(LONG); t.update(tune); t['many'] = dict(MANY); t['measure'] = share; t['more_often'] = dict(SHOWN, hidden=2., what='as in tune_plan; hidden: pairs of holes where the weaker one has less than half the material loss, twice as often again'); return s


class Night(Repeat):
    total = TOTAL; draws, scans, picked, trial, long_tune, seeds, test_draws, steps, limited, checked_with, some = REAL, SCANS, PICKED, TRIAL, LONG, DRAWS, 5, PRACTISED, True, 'adaptive_checking', None          # the last two: other plates, only to try the program

    def __init__(self, **k):
        from .core import load_settings
        s = k.pop('s', None) or load_settings(); at = places(s)['work']; self.at = at; k.setdefault('home', at/'varied_8'); k.setdefault('logs', at/'logs/varied_8'); super().__init__(s=s, **k); self.now_file = at/'varied_4/work/reconstruction_tuned.pt'; self.files = {NOW: self.now_file, VIEWS: self.now_file, TUNED: self.W/'reconstruction_night.pt', BOTH: self.W/'reconstruction_night.pt'}

    # ---------------------------------------------------------------- shared
    def spent(self): return self.hours()-START

    def part(self, g, name, make):
        f = self.W/'parts'/f'{name}.json'.replace(' ', '_').replace(',', '')
        if not f.exists(): f.parent.mkdir(exist_ok=True); save_json(f, make()); print(f'{name}: done, {g.elapsed():.0f} s', flush=True)
        return read_json(f)

    def version(self, name):
        """-> list of models (one, or eight views), preparation, settings"""
        from .views import views
        net, p, s = self.ai(name); return views(net) if name in (VIEWS, BOTH) else [net], p, s

    def safe(self, name, make):
        """One step. Something wrong inside it doesn't stop the others. -> result or None"""
        f = self.R/f'problem_{name}.json'
        if f.exists(): return None
        try: return self.step(name, make)
        except (Next, Stop, KeyboardInterrupt): raise
        except Exception as e:
            save_json(f, dict(step=name, error=f'{type(e).__name__}: {e}', where=traceback.format_exc(), when=now())); self.say(f'PROBLEM in {name}: {type(e).__name__}: {e}. This step is left out for now'); traceback.print_exc(); raise Next from None

    def rows_of(self, g, names, plates, draws, tag):
        """Scans of these plates with every version, the same recordings for all of them. Never prints a score."""
        import torch

        from .score import judge
        from .store import Pool
        exact(); S = self.store(); M = {k: self.version(k) if k in self.files else self.trial_version(k) for k in names}; out = {k: [] for k in names}
        for j in range(0, len(plates), 40):
            P = None
            for k, (m, p, s) in M.items():
                for c in (MAIN, MEDIUM):
                    def make(): nonlocal P; P = P or Pool(S, plates[j:j+40], len(plates[j:j+40])); return [dict(r, condition=c) for r in judge(m, p, P, s, ('real life',), (35, 70), ('all',), draws, g, differences=condition(c, self.s['differences']))]
                    out[k] += self.part(g, f'{tag}, {k}, {c}, {j}', make)
            P = None; torch.cuda.empty_cache()
        n = len(plates)*(draws if isinstance(draws, int) else len(draws))*len(CASES)
        for k, R in out.items():
            if len(R) != n or not np.isfinite([r['score'] for r in R]).all(): raise End(f'{tag}, {k}: results are missing or invalid')
        return out

    def training_plates(self): n = self.store().part('adaptive_training'); return [n[i] for i in np.linspace(0, len(n)-1, min(self.picked, len(n))).round().astype(int)]

    # ---------------------------------------------------------------- 1. eight views, 2. fine-tuning
    def views(self):
        with self.work('night views') as g: T = {k: table_of(R) for k, R in self.rows_of(g, (NOW, VIEWS), self.training_plates(), 1, 'training plates').items()}
        return dict(tables=T, plates='adaptive training plates')

    def tune(self, name, share, tune, parts=None): return self.train(name, night_settings(self.settings_of(self.now_file), self.now_file, self.s['differences'], share, tune), parts)

    def trial_version(self, share):
        from .honest import prepared
        f = self.W/f'trial_{share}.pt'; s = self.settings_of(f); s['differences'] = dict(self.s['differences'], on=False); net, p = prepared(f, s); return [net], p, s

    def trials(self):
        S = self.store(); a, b = S.part('reconstruction_training'), S.part('adaptive_training')          # their own curve is drawn on training plates, never on the 105
        for x in SHARES: self.tune(f'trial_{x}', x, dict(self.long_tune, **self.trial), (a, b))
        with self.work('night trials') as g: T = {k: table_of(R) for k, R in self.rows_of(g, (NOW, *map(str, SHARES)), self.training_plates(), 1, 'training plates').items()}
        return dict(tables=T, share=pick_share(T), plates='adaptive training plates')

    def tuned(self, share):
        f = self.tune('reconstruction_night', share, self.long_tune); return dict(file=str(f), sha256=digest_of(f), share=share)

    # ---------------------------------------------------------------- 3. comparison
    def names(self): return [k for k in SIMPLE if self.files[k].exists()]

    def compare(self, k):
        with self.work(f'night compare {k}') as g: T = {v: table_of(R) for v, R in self.rows_of(g, self.names(), self.plates(), self.seeds[k], f'checking {k}').items()}
        return dict(tables=T, draws=self.seeds[k], plates=len(self.plates()))

    def together(self): return {v: table_of([r for k in self.seeds for c in (MAIN, MEDIUM) for j in range(0, len(self.plates()), 40) for r in read_json(self.W/'parts'/f'checking {k}, {v}, {c}, {j}.json'.replace(' ', '_').replace(',', ''))]) for v in self.names()}

    def possible(self):
        """Versions that could still be chosen before the healthy scans: with the first, the new, or all draws together every limit holds, and nothing is wrong with them."""
        T = [read_json(self.R/f'compare_{k}.json')['tables'] for k in self.seeds]+[self.together()]; J = [{v: judged(t[NOW], t[v]) for v in t if v != NOW} for t in T]; return [v for v in self.names()[1:] if any(j[v]['all_held'] for j in J) and not any(j[v]['something_is_wrong'] for j in J)]

    def healthy(self):
        """New healthy scans for each of the two checks, 35 recordings (the limit) and 70 (only shown)."""
        from .score import judge_healthy
        exact(); out = {}
        with self.work('night healthy scans') as g:
            P = self.pool(0)
            for k in self.seeds:
                w = f'night {k}'; P.fixed = dict(P.fixed, healthy_scans=dict(P.fixed['healthy_scans'], **{f'{w} {i}': own_places(w, i, self.s) for i in range(self.scans)}))
                for v in (NOW, *self.possible()):
                    m, p, s = self.version(v); s['healthy_scans'] = dict(s['healthy_scans'], **{w: self.scans})
                    for c in (NONE, MAIN, MEDIUM):
                        R = self.part(g, f'healthy {k}, {v}, {c}', lambda: judge_healthy(m, p, P, s, w, (35, 70), g, ('real life',), condition(c, self.s['differences'])))
                        if len(R) != 2*self.scans or not np.isfinite([r['highest_probability'] for r in R]).all(): raise End('healthy scans are missing or invalid')
                        for n in (35, 70): out.setdefault(str(k), {}).setdefault(v, {}).setdefault(str(n), {})[c] = 100*sum(r['false_defects'] for r in R if r['count'] == n)/self.scans
        return dict(false_per_100=out, scans=self.scans)

    def choice(self):
        H = read_json(self.R/'healthy.json')['false_per_100']; get = lambda k, v: H[str(k)][v]['35'] if v in H[str(k)] else None; T = {k: read_json(self.R/f'compare_{k}.json')['tables'] for k in self.seeds}; all_ = self.together()
        first, second = ({v: judged(T[k][NOW], T[k][v], get(k, v)) for v in T[k] if v != NOW} for k in self.seeds); mean = lambda v: None if get(1, v) is None else {c: (get(1, v)[c]+get(2, v)[c])/2 for c in get(1, v)}; both = {v: judged(all_[NOW], all_[v], mean(v)) for v in all_ if v != NOW}
        return dict(choose(first, second, both, all_), limits=LIMITS, first=first, new_draws=second, together=both, tables=all_)

    # ---------------------------------------------------------------- 4. adaptive AI with the chosen version
    def make_version(self, name):
        """What the adaptive part and the final test need: the model and the lists and rule, tied to it."""
        from .core import digest
        from .store import sha
        old = self.at/'varied_5/work/adaptive'; f = self.files[name]; code = digest_of(f)
        if name in (NOW, VIEWS): T = old
        else:
            T = self.W/'adaptive'; T.mkdir(exist_ok=True); save_json(T/'tables.json', dict(read_json(old/'tables.json'), reconstruction_ai=digest([sha(f)]), note='rule and lists unchanged, only used with the night version of the reconstruction AI')); save_json(T/'list_to_70.json', read_json(old/'list_to_70.json'))
        return dict(name=name, model=str(f), sha256=code, eight=name in (VIEWS, BOTH), tables=str(T))

    def test_for(self, version, **k):
        from .night_final import NightTest
        t = NightTest(version, logs=self.logs, **k); t.draws, t.steps = self.test_draws, self.steps; return t

    def adaptive(self, version):
        """All methods on the 52 adaptive checking plates: a new version with the usual draws 0 to 4 and all conditions; the AI in use is known there, so it plays new draws with small differences."""
        import types

        from . import adaptive as ad, benchmarks
        from .adaptive_final import CONDITIONS, average, complete, renamed, strict
        t = self.test_for(version, part=self.checked_with, out=self.W/'adaptive_checking'); same = version['name'] == NOW; draws = range(self.test_draws, 2*self.test_draws) if same else range(self.test_draws); plan = [(MAIN, 'all')] if same else [*((c, 'all') for c in CONDITIONS), (MAIN, 'P1P2')]
        exact()
        with self.work('night adaptive') as g:
            u = t.setup(g); M = t.methods(u); P = u.pool(self.checked_with); idx = [i for i, d in enumerate(P.defects) if len(d)][:self.some]; Q = ad.groups(types.SimpleNamespace(available=P.available[idx]), range(len(idx))); t0 = g.elapsed()
            for cond in dict.fromkeys(c for c, _ in plan):
                for d in draws:
                    b = None
                    for mode in [m for c, m in plan if c == cond]:
                        for name, p in M.items():
                            def make():
                                nonlocal b
                                b = b or ad.Bench(u.link, P, idx, case='real life', draw=d, differences=condition(cond, self.s['differences'])); return [dict(plate=q['plate'], method=name, condition=cond, senders=mode, repeat=d, damaged=True, score=q['score'], steps=q['steps'], defects=q['defects'], recordings=[int(o) for o in q['recordings']]) for v in Q for q in ad.run(b, v, p, self.steps, mode, d, g, name)]
                            self.part(g, f'adaptive, {name}, {cond}, {mode}, {d}', make)
        rows = [r for f in sorted((self.W/'parts').glob('adaptive_*.json')) for r in read_json(f)]; out = {}
        for cond, mode in plan:
            q = [r for r in rows if (r['condition'], r['senders']) == (cond, mode)]; [complete([r for r in q if r['method'] == m], len(idx), self.test_draws, self.steps) for m in M]; v = out[f'{cond}, senders {mode}'] = dict(average={m: average([r for r in q if r['method'] == m], self.steps) for m in M}, strict_targets=strict(q))
            if self.steps >= 30: v['benchmarks'] = benchmarks.report(renamed(q, OLD, EXISTING)); v['adaptive_AI_against'] = {m: benchmarks.report([dict(r, method={m: 'fixed list', EXISTING: 'adaptive AI'}[r['method']]) for r in q if r['method'] in (m, EXISTING)])['groups']['all plates']['adaptive_AI_minus_fixed_list'] for m in M if m != EXISTING}
        return dict(tables=out, draws=list(draws), plates=len(idx), version=version)

    # ---------------------------------------------------------------- 5. what the final test needs
    def plates_checked(self):
        """The 239 and the 39 plates, without any AI: files unchanged, glue parts, labels, and distance of the 239 to all training holes."""
        from .labels import fold
        from .store import Store, sha
        A, B = self.store(), Store(self.at/'plates-unseen'); n = A.part('final_test', True); out = {}; near = lambda a, b: float(np.min(np.linalg.norm(fold(a)[:, None]-fold(b)[None], axis=2))); spots = lambda S, I: np.array([d[:2] for i in I for d in S.plates[i]['defects']])
        for name, S, I in (('239', A, n), ('39', B, range(len(B)))):
            fixed = read_json(S.folder/'glue_fixed.json')['plates']; bad = []
            for i in I:
                p = S.plates[i]; f = S.folder/p['file']; q = S.folder/p['file'].replace('change/', 'glue/', 1)
                if not f.exists() or sha(f) != p['sha256']: bad.append(f"{p['id']}: signals missing or changed")
                elif len(p['options']) != 280 or not np.isfinite(np.load(f)).all(): bad.append(f"{p['id']}: signals incomplete")
                if not q.exists() or sha(q) != p['glue_sha256']: bad.append(f"{p['id']}: glue parts missing or changed")
                if p.get('split') != 'test' or p['id'] not in fixed: bad.append(f"{p['id']}: label or fixed glue")
            out[name] = dict(plates=len(I), problems=bad)
        training = [i for k in ('reconstruction_training', 'adaptive_training') for i in A.part(k)]; out['239']['nearest_training_hole_mm'] = near(spots(A, n), spots(A, training)); out['39']['nearest_training_hole_mm'] = near(spots(B, range(len(B))), spots(A, training)); shapes = {tuple(d[2:]) for p in B.plates for d in p['defects']}; known = {tuple(d[2:]) for i in training for d in A.plates[i]['defects']}; out['39']['sizes'] = sorted(shapes); out['39']['sizes_seen_in_training'] = sorted(shapes & known)
        out['check_of_the_dataset'] = read_json(A.folder/'check.json').get('problems'); ids = {A.plates[i]['id'] for i in n}; out['ok'] = bool(not out['239']['problems'] and not out['39']['problems'] and len(n) == 239 and len(B) == 39 and out['239']['nearest_training_hole_mm'] >= 7.-TINY and not out['39']['sizes_seen_in_training'] and not ids & set(out['check_of_the_dataset'] or {})); return out

    def rehearsal(self, version):
        """The whole final-test program with this version on 4 adaptive TRAINING plates, and its time for the real one."""
        if self.apart and self.used: raise Next                      # the test below opens the graphics card itself
        self.used = True
        t = self.test_for(version, part='adaptive_training', out=self.W/'rehearsal', plates=[0, 1, -1, -2]); t.ready = self.W/'rehearsal/ready.json'; t.out.mkdir(exist_ok=True); t.scans_healthy = min(40, self.scans); t.freeze(); t.go(); r = t.results(); z = read_json(t.finished)
        if not np.isfinite([v['average'][m] for v in r['adaptive'].values() for m in v['average']]).all(): raise End('the rehearsal has invalid numbers')
        return dict(seconds=z['seconds'], plates=z['plates'], parts=sorted(r), code=read_json(t.ready)['code'], ok=True)

    def hours_needed(self):
        """GPU hours of the final test, from the rehearsal and the adaptive part, with 15% on top."""
        from .night_final import RESERVE
        s = read_json(self.R/'rehearsal.json')['seconds']; f = self.R/'speed.json'; per = (s['adaptive']/4 if not f.exists() else read_json(f)['seconds_per_plate']); return RESERVE*((239+39)*((s['reconstruction']+s['das'])/4+per)+s['healthy']+s['more_healthy']*SCANS/40+100)/3600

    def speed(self, version):
        """The adaptive part measures 10 plates side by side; 4 plates would give a wrong time."""
        from . import adaptive as ad
        t = self.test_for(version, part='adaptive_training', out=self.W/'speed')
        exact()
        with self.work('night speed') as g:
            u = t.setup(g); M = t.methods(u); P = u.pool('adaptive_training'); idx = [i for i, d in enumerate(P.defects) if len(d) and int(P.available[i].sum()) == 280][:20]; a = time.time(); b = ad.Bench(u.link, P, idx, case='real life', draw='speed', differences=condition(MAIN, self.s['differences'])); make = time.time()-a; a = time.time()
            for p in M.values(): [ad.run(b, v, p, self.steps, 'all', 0, g) for v in (list(range(10)), list(range(10, len(idx)))) if v]
            run = time.time()-a
        return dict(seconds_per_plate=(run*4*self.test_draws+make*3*self.test_draws)/len(idx), what='seconds of the whole adaptive part per plate: 6 methods, 5 draws, 4 conditions')

    # ---------------------------------------------------------------- 6. copies of the real plates
    def copies(self, name, counts):
        from .real_plates import tell
        from .score import judge
        from .store import Pool, Store
        from .repeat import LIMITED, PLATES
        class Copies(Pool): ids = property(lambda self: [i.split('_rho')[0] for i in super(Copies, self).ids])          # the same random numbers for the sharp and the rounded copy
        exact(); out = {}
        with self.work('night copies') as g:
            m, p, s = self.version(name)
            for k, folder in dict(sharp=Path(str(self.dataset).rstrip('/')+'-real'), rounded=self.before/'work/rounded-real').items():
                S = Store(folder); P = Copies(S, range(len(S)), len(S)); use = [i for i, n in enumerate(P.ids) if n.split(':', 1)[1] in PLATES]
                for c in LIMITED:
                    R = self.part(g, f'real, {k}, {name}, {c}, {counts}', lambda: [dict(r, plate=r['plate'].split(':', 1)[1]) for r in judge(m, p, P, s, ('real life',), counts, ('all',), self.draws, g, plates=use, differences=condition(c, self.s['differences']))])
                    if len({(r['plate'], r['count'], r['draw']) for r in R}) != len(PLATES)*len(counts)*self.draws: raise End('scans of the copies are missing')
                    out.setdefault(c, {})[k] = dict(table=tell(R), strict={q: {str(n): G.groups([r for r in R if r['plate'] == q and r['count'] == n])['all plates'] for n in counts} for q in PLATES})
        return dict(what='simulated copies of the real plates, only a look: nothing was trained or chosen with it', version=name, recordings=list(counts), draws=self.draws, tables=out)

    # ---------------------------------------------------------------- 7. may the final test start?
    def may_start(self, test):
        """The conditions of the user. -> reasons against it (empty: it may start)"""
        why = [f'problem in {f.stem[8:]}' for f in sorted(self.R.glob('problem_*.json'))]; have = lambda n: (self.R/f'{n}.json').exists(); why += [f'{n} is missing' for n in ('views', 'compare_1', 'compare_2', 'choice', 'version', 'adaptive_checking', 'plates_checked', 'rehearsal', 'speed') if not have(n)]
        if not (have('copies') or have('copies_left_out')): why.append('the copies of the real plates are open')
        if have('choice') and not read_json(self.R/'choice.json')['final_test_may_use_it']: why.append('the version was chosen by judgement although it missed a limit: the user decides')
        if have('plates_checked') and not read_json(self.R/'plates_checked.json')['ok']: why.append('the plates of the final test have problems')
        if (self.logs/'HOLD').exists(): why.append('held: '+(self.logs/'HOLD').read_text().strip())
        if not (self.logs/'FROZEN_AND_COMMITTED').exists(): why.append('the frozen files are not committed')
        try: test.check()
        except End as e: why.append(str(e))
        if have('rehearsal') and test.ready.exists() and read_json(self.R/'rehearsal.json')['code'] != read_json(test.ready)['code']: why.append('the rehearsal used other programs')
        if have('speed') and have('rehearsal') and self.hours()+self.hours_needed() > TOTAL: why.append(f'it needs {self.hours_needed():.1f} GPU hours, {TOTAL-self.hours():.1f} are left')
        return why

    # ---------------------------------------------------------------- one after the other
    def run(self):
        tell = lambda t: ', '.join(f"{k}: position {v['average']['position']:.2f} mm, width {v['average']['width']:.2f}, strict {v['average']['strict']:.1f}%, found {v['average']['found']:.1f}%, false {v['average']['false_per_100']:.1f}" for k, v in t.items())
        a = self.safe('views', self.views)
        if a: self.say(f"eight views, training plates: {tell(a['tables'])}", True)
        b = self.safe('trials', self.trials)
        if b: self.say(f"trials, training plates: {tell(b['tables'])}; share {b['share']}", True)
        c = self.safe('tuned', lambda: self.tuned(REPAIRED))          # not b['share']: the trials showed a mistake in the penalty, REPORT.md, Later work 36
        if not c and not (self.R/'problem_tuned.json').exists(): raise End('no fine-tuned AI')
        for k in self.seeds:
            r = self.safe(f'compare_{k}', lambda: self.compare(k))
            if r: self.say(f"checking plates, draws {self.seeds[k]}: {tell(r['tables'])}", True)
        h = self.safe('healthy', self.healthy); d = self.safe('choice', self.choice) if h else None; name = d['chosen'] if d else NOW
        if h: self.say(f"healthy scans, false holes per 100: {json.dumps(h['false_per_100'])}", True)
        if d: self.say(f"chosen: {name} ({d['how']})", True)
        v = self.safe('version', lambda: dict(version=self.make_version(name)))['version']; r = self.safe('adaptive_checking', lambda: self.adaptive(v))
        if r: self.say(f"52 plates, {MAIN}: "+', '.join(f'{m} {x:.4f}' for m, x in r['tables'][f'{MAIN}, senders all']['average'].items()), True)
        self.safe('plates_checked', self.plates_checked); self.safe('speed', lambda: self.speed(v)); q = self.safe('rehearsal', lambda: self.rehearsal(v))
        if q and (self.R/'speed.json').exists(): self.say(f'the final test needs about {self.hours_needed():.1f} GPU hours, {TOTAL-self.hours():.1f} are left', True)
        if self.limited and self.spent()+.6 > ROUND and not (self.R/'copies.json').exists(): save_json(self.R/'copies_left_out.json', dict(why=f'{self.spent():.2f} of {ROUND:g} hours used', made=now()))
        else: self.safe('copies', lambda: self.copies(name, (160,) if name == NOW else (35, 70, 160)))
        t = self.test_for(v, part='final_test', out=self.home/'final_test/final_test'); t.freeze(); self.say(f'everything before the final test is done, {self.hours():.2f} GPU hours used, {self.spent():.2f} of them for this task', True)


if __name__ == '__main__':
    if sys.argv[1:] == ['one']: sys.exit(one(Night(apart=True)))
    p = Night(); p.say(f'NIGHT START ({p.hours():.2f} of {TOTAL:g} GPU hours used)'); sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.night', 'one']))
