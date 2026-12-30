"""Finer measuring, DAS without AI, the planned fixed pattern, and all 280 recordings as reference (user, 2026-12-29). Plan and rules, committed before any result: rehearsal/REPORT.md, Later work 34. No training.

  python -B -u -m reconstruction_ai.large.extra collect | compare          (in tmux; given again, it continues; progress: TRAXIS-ai/logs/varied_7/state.txt)

collect: maps and DAS inputs of the 483 adaptive training plates, the choice of the pattern, maps of the 105 checking plates with 10 to 280 recordings (only saved; the finer measuring looks at them once, after it is chosen).
compare: after everything was chosen and committed: the pattern and DAS on the checking plates, the one test of the finer measuring, and the answer about all 280 recordings.
At most 2 GPU hours for all of it, tests included."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from .adaptive_final import DRAWS, EXISTING, MAIN, MEDIUM, OLD, Final, average, strict
from .adaptive_final import NEW as NEW_LIST, RULE
from .core import OPT, now, places, read_json, save_json
from .repeat import NEW, Repeat, own_places
from .retrain import End, NONE, condition, every, one
from .tune_plan import exact

HOURS, START = 2., 23.561972; LEVELS = (NONE, MAIN, MEDIUM); COUNTS = (10, 20, 35, 40, 50, 60, 70, 80, 100, 120, 160, 200, 240, 280); FEWER = (35, 40, 70, 80, 160, 280); PART, SCANS, FEW = 40, 300, 26; TUNING, CHECK = 'DAS tuning', 'DAS check'; PATTERN = 'planned pattern'; STEPS, TESTED = (5, 10, 15, 20, 25, 30, 50, 70), (10, 35, 70); MORE = 1.1


class Extra(Repeat):
    def __init__(self, **k):
        from .core import load_settings
        s = k.pop('s', None) or load_settings(); at = places(s)['work']; k.setdefault('home', at/'varied_7'); k.setdefault('logs', at/'logs/varied_7'); super().__init__(s=s, **k); self.maps = self.W/'maps'; self.das = self.W/'das'; [d.mkdir(parents=True, exist_ok=True) for d in (self.maps, self.das)]

    def spent(self, g=None):
        """GPU hours since this work began, tests included."""
        h = self.hours()-START+(g.elapsed()/3600 if g else 0.)
        if h > HOURS: raise End(f'the {HOURS:g} GPU hours of this work are used up')
        return h

    # ---------------------------------------------------------------- maps
    def keep_maps(self, g, name, P, ai, cond, counts, draws):
        """Scores (json) and the maps themselves (npy: probability and depth) of all plates in the pool."""
        from .score import judge
        f = self.maps/f'{name}, {cond}.json'.replace(' ', '_').replace(',', '')
        if not f.exists():
            net, p, s = ai; M = []; self.spent(g); R = judge([net], p, P, s, ('real life',), counts, ('all',), draws, g, differences=condition(cond, self.s['differences']), keep=lambda n, c, r, J, m: M.append(np.stack([m['probability'].float().cpu().numpy(), m['depth'].float().cpu().numpy()], 1)))
            M = np.concatenate(M)
            if len(M) != len(R) or not np.isfinite(M).all(): raise End(f'{name}: maps are missing or invalid')
            np.save(f.with_suffix('.npy'), M); save_json(f, R); print(f'{f.stem}: {len(R)} maps, {g.elapsed():.0f} s', flush=True)
        return read_json(f)

    def training(self):
        """Maps (35 and 70 recordings, three conditions) and DAS inputs (main condition) of the adaptive training plates; DAS inputs of healthy scans."""
        import torch

        from . import das
        from .store import Pool
        exact(); S = self.store(); n = S.part('adaptive_training'); count = 0
        with self.work('extra training plates') as g:
            ai = self.ai(NEW)
            for j in range(0, len(n), PART):
                P = Pool(S, n[j:j+PART], len(n[j:j+PART]))
                for c in LEVELS: count += len(self.keep_maps(g, f'training {j}', P, ai, c, (35, 70), 1))
                self.keep_das(g, f'training {j}', das.scans(ai[1], P, ai[2], condition(MAIN, self.s['differences']), (35, 70), 1, g)); del P; torch.cuda.empty_cache()
            P = self.healthy_places(TUNING)
            for c in LEVELS: self.keep_das(g, f'healthy {c}', das.scans(ai[1], P, ai[2], condition(c, self.s['differences']), (35, 70), 1, g, healthy=(TUNING, SCANS//3)))
        return dict(plates=len(n), maps=count, healthy_scans=SCANS)

    def healthy_places(self, which, scans=SCANS):
        P = self.pool(0); P.fixed = dict(P.fixed, healthy_scans=dict(P.fixed['healthy_scans'], **{f'{which} {k}': own_places(which, k, self.s) for k in range(scans)})); return P

    def keep_das(self, g, name, scans):
        """Curves for DAS, see das.save. (The tuning on 2026-12-29 used the strengths at the arrival times, from which the same curves were read; the part `again` of compare shows whether both agree.)"""
        from . import das
        f = self.das/f'{name}.pt'.replace(' ', '_').replace(',', '')
        if not f.exists(): self.spent(g); n = das.save(f, scans); print(f'{f.stem}: {n} scans, {g.elapsed():.0f} s', flush=True)
        return f

    # ---------------------------------------------------------------- the planned pattern
    def pattern(self):
        from . import adaptive as ad
        from .pattern import pattern, variants
        F = Final(); t = read_json(F.A/'tables.json'); f = self.W/'pattern_tried.json'; z = read_json(f) if f.exists() else dict(first=[], best=[])
        with self.work('extra pattern') as g:
            u = F.setup(g, self.W/'pattern'); A = u.pool('adaptive_training'); at = [A.ids.index(i) for i in t['plates']]; few = [at[i] for i in ad.balanced([A.defects[i] for i in at], FEW)]; V = variants(); benches = {}
            def play(v, d, at=at):
                k = d, len(at)
                if k not in benches: benches.clear(); benches[k] = ad.Bench(u.link, A, at, case=u.main, draw=f'list {d}', differences=u.differences)
                b = benches[k]; q = ad.FixedList(OPT, [[o] for o in pattern(**v)]); self.spent(g); return ad.mean_score([r for G in ad.groups(SimpleNamespace(available=b.have), range(len(at))) for r in ad.run(b, G, q, F.steps, guard=g)])
            for v in V[len(z['first']):]: z['first'].append(dict(v, score=play(v, 0, few))); save_json(f, z); print(z['first'][-1], flush=True)
            top = sorted(z['first'], key=lambda r: -r['score'])[:5]
            for d in range(3):                                            # one draw after the other: its recordings are made only once
                for i, v in enumerate(top):
                    if d == 0 and i == len(z['best']): z['best'].append(dict({q: v[q] for q in ('way', 'order', 'first')}, draws=[]))
                    b = z['best'][i]
                    if len(b['draws']) == d: b['draws'].append(play({q: b[q] for q in ('way', 'order', 'first')}, d)); b['score'] = float(np.mean(b['draws'])); save_json(f, z); print(b, flush=True)
        b = max(z['best'], key=lambda r: r['score']); k = {q: b[q] for q in ('way', 'order', 'first')}; L = pattern(**k)
        if len(set(L)) != 140 or not np.isfinite([r['score'] for r in z['first']+z['best']]).all(): raise End('the pattern has invalid numbers')
        return dict(chosen=k, score=b['score'], list=L, names=[OPT.name(o) for o in L], tried=z, plates=len(t['plates']), chosen_on='adaptive training plates')

    # ---------------------------------------------------------------- 10 to 280 recordings
    def checking(self):
        import torch
        exact(); n = 0
        with self.work('extra checking plates') as g:
            ai = self.ai(NEW)
            for j in range(0, 105, 35):
                P = self.pool(j)
                for c in LEVELS: n += len(self.keep_maps(g, f'checking {j}', P, ai, c, COUNTS if c == MAIN else FEWER, 2))
                del P; torch.cuda.empty_cache()
        if n != 210*(len(COUNTS)+2*len(FEWER)): raise End(f'{n} maps of the checking plates')
        return dict(maps=n)

    def reference(self):
        """All recordings on the 52 adaptive checking plates: the same scans as in the comparison of the methods."""
        from .score import judge
        from .store import Pool
        S = self.store(); n = S.part('adaptive_checking'); exact()
        with self.work('extra reference') as g: net, p, s = self.ai(NEW); R = judge([net], p, Pool(S, n, len(n)), s, ('real life',), (40, 80, 160, 280), ('all',), DRAWS, g, differences=condition(MAIN, self.s['differences']))
        if len(R) != 52*DRAWS*4 or not np.isfinite([r['score'] for r in R]).all(): raise End('the reference is missing or invalid')
        return dict(rows=R)

    # ---------------------------------------------------------------- comparison, after everything was chosen
    def play_pattern(self):
        """The pattern on the 52 checking plates, like every other list (adaptive_final.play)."""
        from . import adaptive as ad
        L = read_json(self.R/'pattern.json')['list']; rows = []
        with self.work('extra pattern on checking plates') as g:
            F = Final(); u = F.setup(g, self.W/'pattern'); p = ad.FixedList(OPT, [[o] for o in L])
            for cond, mode, n in ((MAIN, 'all', F.long), (NONE, 'all', F.steps), (MEDIUM, 'all', F.steps), (MAIN, 'P1P2', F.steps)): self.spent(g); rows += F.play(u, PATTERN, p, cond, mode, n, self.W/'scans')
        return dict(rows=rows)

    def das_scans(self):
        """Curves for DAS: the 105 checking plates with the recordings the AI had, the 52 plates with three orders, new healthy scans, and one part of the training plates again (are they the curves it was tuned with?)."""
        import torch

        from . import das
        from .store import Pool
        exact(); S = self.store(); old = [r for r in read_json(places(self.s)['work']/'varied_5/results/first_scans.json') if (r['condition'], r['senders']) == (MAIN, 'all')]; rows = {'random': [r for r in old if r['method'] == 'random'], OLD: [r for r in old if r['method'] == OLD], PATTERN: [r for r in read_json(self.R/'pattern_scans.json')['rows'] if (r['condition'], r['senders']) == (MAIN, 'all')]}
        with self.work('extra DAS inputs') as g:
            _, p, s = self.ai(NEW); d = lambda c: condition(c, self.s['differences']); n = S.part('adaptive_training')[:PART]; P = Pool(S, n, len(n)); self.keep_das(g, 'again', das.scans(p, P, s, d(MAIN), (35, 70), 1, g)); n = S.part('adaptive_checking'); P = Pool(S, n, len(n))
            for k, R in rows.items():
                O = {(r['plate'], r['repeat']): r['recordings'] for r in R}
                if len(O) != 52*DRAWS: raise End(f'{k}: {len(O)} orders')
                for r in range(DRAWS): self.keep_das(g, f'order {k} {r}', das.scans(p, P, s, d(MAIN), STEPS, [r], g, orders=O))
            for j in range(0, 105, 35):
                P = self.pool(j)
                for c in LEVELS: self.keep_das(g, f'checking {j} {c}', das.scans(p, P, s, d(c), (*TESTED, 280) if c == MAIN else TESTED, 2, g))
                del P; torch.cuda.empty_cache()
            P = self.healthy_places(CHECK)
            for c in LEVELS: self.keep_das(g, f'check healthy {c}', das.scans(p, P, s, d(c), (35, 70), 1, g, healthy=(CHECK, SCANS//3)))
        return dict(files=len(list(self.das.glob('*.pt'))))

    def das_results(self):
        from . import das
        F = [f for k in ('again', 'order_*', 'checking_*', 'check_healthy_*') for f in sorted(self.das.glob(k+'.pt'))]; return dict(rows=das.judge(F, self.das/'das_tables.npz'))

    # ---------------------------------------------------------------- arithmetic on saved results
    def finer(self):
        """The one test of the finer measuring on the 105 checking plates."""
        import multiprocessing as mp

        from .finer import CHOSEN, GAIN
        F = [(self.maps/f'checking_{j}_{c}.json'.replace(' ', '_'), w) for j in range(0, 105, 35) for c in LEVELS for w in (None, CHOSEN)]
        with mp.get_context('spawn').Pool(9) as p: Z = p.map(measured_again, F, chunksize=1)
        T = {}
        for (f, w), R in zip(F, Z): T.setdefault('finer' if w else 'whole cells', {}).setdefault(next(c for c in LEVELS if f.stem.endswith(c.replace(' ', '_'))), []).extend(R)
        T = {w: {c: {k: mean_errors([r for r in R if r['count'] in n]) for k, n in (('35 and 70', (35, 70)), ('35', (35,)), ('70', (70,)))} for c, R in v.items()} for w, v in T.items()}; return dict(way=CHOSEN, needed=GAIN, table=T, **finer_verdict(T['whole cells'], T['finer'], GAIN))

    def all_recordings(self):
        """Error against the error with all 280 recordings."""
        from .score import average as over_plates
        R = [r for j in range(0, 105, 35) for r in read_json(self.maps/f'checking_{j}_{MAIN}.json'.replace(' ', '_'))]; out = {}
        for c in LEVELS: r = [q for j in range(0, 105, 35) for q in read_json(self.maps/f'checking_{j}_{c}.json'.replace(' ', '_'))]; out[c] = within(errors_by_count(r))
        for k, n in (('one hole', 1), ('two holes', 2)): out[f'{MAIN}, {k}'] = within(errors_by_count([r for r in R if len(r['defects']) == n]))
        ref = read_json(self.R/'reference.json')['rows']; e = {n: 1-over_plates([r for r in ref if r['count'] == n], lambda r: r['score']) for n in (40, 80, 160, 280)}; at = places(self.s)['work']/'varied_5/results'; S = {}
        rows = [r for r in read_json(at/'first_scans.json')+read_json(at/'longer_scans.json')+read_json(self.R/'pattern_scans.json')['rows'] if (r['condition'], r['senders']) == (MAIN, 'all')]
        for m in ('random', RULE, OLD, NEW_LIST, PATTERN, EXISTING):
            q = [r for r in rows if r['method'] == m]; L = max(len(r['score']) for r in q); q = [r for r in q if len(r['score']) == L]; by = {}; [by.setdefault(r['plate'], []).append(r['score']) for r in q]; c = 1-np.mean([np.mean(v, 0) for v in by.values()], 0); ok = c <= MORE*e[280]+1e-12; first = next((i+1 for i in range(L) if ok[i:].all()), None); S[m] = dict(recordings=first or f'more than {L}', error_after={str(k): float(c[k-1]) for k in (10, 20, 30, 40, 50, 60, 70) if k <= L}, tested_up_to=L)
        return dict(what='error = 1 - average map score', more=MORE, checking_plates_105=out, adaptive_checking_plates_52=dict(random_order=e, limit=MORE*e[280], methods=S))

    def report(self):
        """Pattern against the lists, and DAS against the AI, with the same tables as before."""
        from . import benchmarks
        at = places(self.s)['work']/'varied_5/results'; A = [r for r in read_json(at/'first_scans.json') if r['method'] != PATTERN]+read_json(self.R/'pattern_scans.json')['rows']; out = {}
        for cond, mode in ((MAIN, 'all'), (NONE, 'all'), (MEDIUM, 'all'), (MAIN, 'P1P2')):
            q = [r for r in A if (r['condition'], r['senders']) == (cond, mode)]; v = {}
            for list_ in (OLD, PATTERN): b = benchmarks.report([dict(r, method={list_: 'fixed list', EXISTING: 'adaptive AI'}.get(r['method'], r['method']), score=r['score'][:30], steps=r['steps'][:30]) for r in q if r['method'] in ('random', RULE, list_, EXISTING)]); v[f'adaptive AI against {list_}'] = b
            b = benchmarks.report([dict(r, method={OLD: 'fixed list', PATTERN: 'adaptive AI'}[r['method']], score=r['score'][:30], steps=r['steps'][:30]) for r in q if r['method'] in (OLD, PATTERN)]); v['pattern minus old list'] = {g: z['adaptive_AI_minus_fixed_list'] for g, z in b['groups'].items()}; v['scores'] = {m: average([r for r in q if r['method'] == m]) for m in dict.fromkeys(r['method'] for r in q)}; out[f'{cond}, senders {mode}'] = v
        D = read_json(self.R/'das.json')['rows']; das = {}
        for c in LEVELS:
            R = [r for j in range(0, 105, 35) for r in D[f'checking_{j}_{c}'.replace(' ', '_')]]; das[c] = {str(n): summary([r for r in R if r['count'] == n]) for n in ((*TESTED, 280) if c == MAIN else TESTED)}
        ai = {c: {str(n): summary([r for j in range(0, 105, 35) for r in read_json(self.maps/f'checking_{j}_{c}.json'.replace(' ', '_')) if r['count'] == n]) for n in ((35, 70, 280))} for c in LEVELS}
        orders = {k: {str(n): summary([r for d in range(DRAWS) for r in D[f'order_{k}_{d}'.replace(' ', '_')] if r['count'] == n]) for n in STEPS} for k in ('random', OLD, PATTERN)}; h = {c: {str(n): 100*float(np.mean([r['facts'][2] for r in D[f'check_healthy_{c}'.replace(' ', '_')] if r['count'] == n])) for n in (35, 70)} for c in LEVELS}
        return dict(pattern=out, strict=strict([r for r in A if r['method'] == PATTERN]), das=dict(checking_plates_105=das, ai_on_the_same_recordings=ai, orders_on_52_plates=orders, false_per_100_healthy=h, again=summary(D['again'])))

    def collect(self): self.step('training_plates', self.training); a = self.step('pattern', self.pattern); self.say(f"pattern: {a['chosen']}, {a['score']:.4f} on training plates", True); self.step('checking_plates', self.checking); self.step('reference', self.reference); self.say(f'collect done, {self.spent():.2f} GPU hours of {HOURS:g}', True)

    def compare(self):
        if not (self.das/'das_tables.npz').exists(): raise End('DAS is not chosen yet')
        self.step('pattern_scans', self.play_pattern); self.step('das_scans', self.das_scans); self.step('das', self.das_results); f = self.step('finer', self.finer); self.say(f"finer measuring: width error {f['width_before']:.2f} -> {f['width_after']:.2f} mm: {'used' if f['used'] else 'not used'}", True); self.step('all_recordings', self.all_recordings); self.step('report', self.report); self.say(f'compare done, {self.spent():.2f} GPU hours of {HOURS:g}', True)


# ---------------------------------------------------------------- small helpers
def measured_again(a):
    from adaptive_ai.score import Truth

    from .core import CFG
    from .finer import judged
    f, way = a; R = read_json(f); M = np.load(Path(f).with_suffix('.npy'), mmap_mode='r'); out = []
    for r, m in zip(R, M):
        if r['count'] in (35, 70): e, false, _ = judged(m[0], m[1], Truth(CFG, r['defects']), way); out.append(dict(plate=r['plate'], count=r['count'], draw=r['draw'], each=e, false=false))
    return out


def mean_errors(R):
    """Every found hole of every scan counts once."""
    e = [x for r in R for x in r['each']]; got = np.array([x for x in e if x is not None]); return dict(scans=len(R), holes=len(e), found=100*len(got)/len(e), false_per_100=100*float(np.mean([r['false'] for r in R])), position=float(got[:, 0].mean()), width=float(got[:, 1].mean()), depth=float(got[:, 2].mean()))


def finer_verdict(old, new, gain):
    """The rule of the user, REPORT.md, Later work 34."""
    a, b = old[MAIN]['35 and 70'], new[MAIN]['35 and 70']; e = 1e-9; held = dict(width=a['width']-b['width'] >= gain-e, position=b['position'] <= a['position']+e, depth=b['depth'] <= a['depth']+e, found=all(new[c]['35 and 70']['found'] >= old[c]['35 and 70']['found']-e for c in LEVELS), false=all(new[c]['35 and 70']['false_per_100'] <= old[c]['35 and 70']['false_per_100']+e for c in LEVELS)); return dict(held={k: bool(v) for k, v in held.items()}, used=bool(all(held.values())), width_before=a['width'], width_after=b['width'])


def errors_by_count(rows):
    from .score import average as over_plates
    out = {}
    for n in sorted({r['count'] for r in rows}):
        R = [r for r in rows if r['count'] == n]; m = mean_errors([dict(each=r['each'], false=r['facts'][2]) for r in R]); out[n] = dict(map_score=1-over_plates(R, lambda r: r['score']), missed_holes=100-m['found'], false_per_100=m['false_per_100'], position=m['position'], width=m['width'], depth=m['depth'], outline=over_plates(R, lambda r: r['errors'][1]))
    return out


def within(E, more=MORE):
    """For every error: the smallest tested number of recordings from which on it is at most 10% higher than with all of them, and where it is smallest."""
    N = sorted(E); out = dict(errors={str(n): E[n] for n in N}, enough={}, smallest_at={})
    for k in E[N[-1]]: ok = [E[n][k] <= more*E[N[-1]][k]+1e-9 for n in N]; out['enough'][k] = next(n for i, n in enumerate(N) if all(ok[i:])); out['smallest_at'][k] = min(N, key=lambda n: (E[n][k], n))
    return out


def summary(rows):
    from . import safeguard as G
    from .score import average as over_plates
    from .benchmarks import goals
    m = mean_errors([dict(each=r['each'], false=r['facts'][2]) for r in rows]) if any(e for r in rows for e in r['each']) else {}; g = [goals(r['each'], r['facts'][2]) for r in rows]; return dict(m, map_score=over_plates(rows, lambda r: r['score']), goal_1_met=100*float(np.mean([a for a, _ in g])), goal_2_met=100*float(np.mean([b for _, b in g])), strict=G.groups(rows))


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['one'] and a[1:2] and a[1] in ('collect', 'compare'): p = Extra(apart=True); p.run = getattr(p, a[1]); sys.exit(one(p))
    if a not in (['collect'], ['compare']): raise SystemExit(__doc__)
    p = Extra(); p.say(f'EXTRA START {a[0]} ({p.hours():.2f} GPU hours used)'); sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.extra', 'one', a[0]]))
