"""Finer measuring, DAS without AI, the planned fixed pattern, and all 280 recordings as reference (user, 2026-12-29). Plan and rules, committed before any result: rehearsal/REPORT.md, Later work 34. No training.

  python -B -u -m reconstruction_ai.large.extra collect          (in tmux; given again, it continues; progress: TRAXIS-ai/logs/varied_7/state.txt)

collect: maps and DAS inputs of the 483 adaptive training plates, the choice of the pattern, maps of the 105 checking plates with 10 to 280 recordings (only saved; the finer measuring looks at them once, after it is chosen).
At most 2 GPU hours for all of it, tests included."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from .adaptive_final import DRAWS, MAIN, MEDIUM, Final, average
from .core import OPT, now, places, read_json, save_json
from .repeat import NEW, Repeat, own_places
from .retrain import End, NONE, condition, every, one
from .tune_plan import exact

HOURS, START = 2., 23.561972; LEVELS = (NONE, MAIN, MEDIUM); COUNTS = (10, 20, 35, 40, 50, 60, 70, 80, 100, 120, 160, 200, 240, 280); FEWER = (35, 40, 70, 80, 160, 280); PART, SCANS, FEW = 40, 300, 26; TUNING, CHECK = 'DAS tuning', 'DAS check'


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
        import torch
        f = self.das/f'{name}.pt'.replace(' ', '_')
        if f.exists(): return
        self.spent(g); out = [dict(plate=p, draw=r, defects=np.asarray(D).tolist(), count=n, recordings=o, strength=E.half().cpu(), time=(8*t.clamp(0, 4000)).round().to(torch.int16).cpu()) for p, r, D, n, E, t, o in scans]; torch.save(out, f); print(f'{f.stem}: {len(out)} scans, {g.elapsed():.0f} s', flush=True)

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

    def run(self):
        self.step('training_plates', self.training); a = self.step('pattern', self.pattern); self.say(f"pattern: {a['chosen']}, {a['score']:.4f} on training plates", True); self.step('checking_plates', self.checking); self.step('reference', self.reference); self.say(f'collect done, {self.spent():.2f} GPU hours of {HOURS:g}', True)


if __name__ == '__main__':
    if sys.argv[1:] == ['one']: sys.exit(one(Extra(apart=True)))
    if sys.argv[1:] != ['collect']: raise SystemExit(__doc__)
    p = Extra(); p.say(f'EXTRA START ({p.hours():.2f} GPU hours used)'); sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.extra', 'one']))
