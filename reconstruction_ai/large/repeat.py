"""The tests with real-world differences again, now with other differences in every scan. Mistake, plan and limits, committed before any new result: rehearsal/REPORT.md, Later work 33.

  python -B -u -m reconstruction_ai.large.repeat          (in tmux; given again, it continues; progress: TRAXIS-ai/logs/varied_6/state.txt)

healthy (500 scans per condition), real (copies of P02 to P06, sharp and rounded), smallest (the smallest number of good recordings, on adaptive training plates), strict (the user's targets, also for the saved
results of the 105 checking plates). No training. At most 1.5 GPU hours. Ends with an error if the limit for the new AI doesn't hold."""
from pathlib import Path
import sys

import numpy as np

from . import safeguard as G
from .core import places, read_json, save_json, seed_of
from .crosstalk import with_crosstalk_removed
from .honest import prepared
from .retrain import End, NONE, condition, every, one
from .tune_plan import NEW, Tune, exact

OLD = 'finished AI'; LEVELS = (NONE, 'all small', 'all medium', 'all strong'); LIMITED = LEVELS[:3]; HEALTHY, REAL, N, HOURS, PLATES = 500, 200, 35, 1.5, ('P02', 'P03', 'P04', 'P05', 'P06'); MOST_FALSE, MOST_MORE = 2., 1.; WHICH = 'repeat'


def own_places(which, k, settings):
    """Glue and PZT positions of one healthy scan, made like the saved ones (glue.choose_fixed), but only for this test and never saved."""
    lo, hi = settings['glue']['um']; mm = settings['position_errors']['exact_mm']; r = lambda what, *size: np.random.default_rng(seed_of(what, 'healthy scan', which, k)); a = r('fixed glue').uniform(lo, hi, (2, 8)); p = r('fixed position errors').uniform(-mm, mm, (2, 8, 2)); return dict(tested=a[0].tolist(), healthy=a[1].tolist(), tested_mm=p[0].tolist(), healthy_mm=p[1].tolist())


def verdict(healthy):
    """healthy {AI: {condition: rows}} -> the user's limit for the new AI, with 35 recordings."""
    per = {a: {c: 100*sum(r['false_defects'] for r in R)/len(R) for c, R in v.items()} for a, v in healthy.items()}; held = {c: bool(per[NEW][c] <= MOST_FALSE+1e-9 and per[NEW][c] <= per[OLD][c]+MOST_MORE+1e-9) for c in LIMITED}; return dict(limit=MOST_FALSE, at_most_more_than_the_old=MOST_MORE, false_per_100=per, held=held, stays=all(held.values()))


class Repeat(Tune):
    draws, scans, picked = REAL, HEALTHY, 240

    def __init__(self, **k):
        from .core import load_settings
        s = k.pop('s', None) or load_settings(); at = places(s)['work']; k.setdefault('home', at/'varied_6'); k.setdefault('logs', at/'logs/varied_6'); super().__init__(s=s, **k); self.before = at/'varied_4'; self.files = {OLD: self.old/'reconstruction.pt', NEW: self.before/'work/reconstruction_tuned.pt'}

    def ai(self, name):
        s = with_crosstalk_removed(self.settings_of(self.files[name])); s['differences'] = dict(self.s['differences'], on=False); s['healthy_scans'] = dict(s['healthy_scans'], **{WHICH: self.scans}); return *prepared(self.files[name], s), s

    def part(self, g, name, make):
        """One part, kept in a file. Stops before a part if the hours of this test are used up."""
        f = self.W/f"{name}.json".replace(' ', '_').replace(',', '')
        if not f.exists():
            if self.hours('varied repeat')+g.elapsed()/3600 > HOURS: raise End(f'the {HOURS} GPU hours of this test are used up')
            save_json(f, make()); print(f'{name}: done, {g.elapsed():.0f} s', flush=True)
        return read_json(f)

    def healthy(self):
        from .score import judge_healthy
        exact(); out = {}
        with self.work('repeat healthy') as g:
            P = self.pool(0); P.fixed = dict(P.fixed, healthy_scans=dict(P.fixed['healthy_scans'], **{f'{WHICH} {k}': own_places(WHICH, k, self.s) for k in range(self.scans)}))
            for a in self.files:
                net, p, s = self.ai(a)
                for c in LEVELS: out.setdefault(a, {})[c] = self.part(g, f'healthy, {a}, {c}', lambda: judge_healthy([net], p, P, s, WHICH, (N,), g, ('real life',), condition(c, self.s['differences'])))
        for v in out.values():
            for R in v.values():
                if len(R) != self.scans or len({r['plate'] for r in R}) != self.scans or not np.isfinite([r['highest_probability'] for r in R]).all(): raise End('healthy scans are missing or invalid')
        return dict(verdict(out), scans=self.scans, recordings=N, scans_with_a_false_hole={a: {c: 100*float(np.mean([r['false_defects'] > 0 for r in R])) for c, R in v.items()} for a, v in out.items()}, warned={a: {c: 100*float(np.mean([r['warned'] for r in R])) for c, R in v.items()} for a, v in out.items()}, refused_recordings={a: {c: float(np.mean([r['skipped'] for r in R])) for c, R in v.items()} for a, v in out.items()})

    def copies(self):
        from .real_plates import tell
        from .score import judge
        from .store import Pool, Store
        class Copies(Pool): ids = property(lambda self: [i.split('_rho')[0] for i in super(Copies, self).ids])          # the same random numbers for the sharp and the rounded copy
        exact(); out = {}
        with self.work('repeat real plate copies') as g:
            for k, folder in dict(sharp=Path(str(self.dataset).rstrip('/')+'-real'), rounded=self.before/'work/rounded-real').items():
                S = Store(folder); P = Copies(S, range(len(S)), len(S)); use = [i for i, n in enumerate(P.ids) if n.split(':', 1)[1] in PLATES]
                if len(use) != len(PLATES): raise End(f'{k}: {len(use)} copies instead of {len(PLATES)}')
                for a in self.files:
                    net, p, s = self.ai(a)
                    for c in LIMITED:
                        R = self.part(g, f'real, {k}, {a}, {c}', lambda: [dict(r, plate=r['plate'].split(':', 1)[1]) for r in judge([net], p, P, s, ('real life',), (35, 70), ('all',), self.draws, g, plates=use, differences=condition(c, self.s['differences']))])
                        if len({(r['plate'], r['count'], r['draw']) for r in R}) != len(PLATES)*2*self.draws or not np.isfinite([r['score'] for r in R]).all(): raise End('scans of the real plate copies are missing or invalid')
                        out.setdefault(a, {}).setdefault(c, {})[k] = dict(table=tell(R), strict={q: {str(n): G.groups([r for r in R if r['plate'] == q and r['count'] == n])['all plates'] for n in (35, 70)} for q in PLATES}, both={q: {str(n): 100*float(np.mean([all(r['found']) for r in R if r['plate'] == q and r['count'] == n])) for n in (35, 70)} for q in PLATES})
        return dict(what='simulated copies of the real plates, only a look: nothing was trained or chosen with it', draws=self.draws, senders='all', tables=out)

    def smallest(self):
        import torch

        from .bad import Check
        from .examples import Effects, fixed_scan
        from .prepare import maps_of
        from .score import Judge, order_of
        from .store import Pool
        exact(); S = self.store(); n = S.part('adaptive_training'); n = [n[i] for i in np.linspace(0, len(n)-1, min(self.picked, len(n))).round().astype(int)]; T = {}
        def make(c, net, p, s, g):
            fx = Effects(s, 1.); rows = []
            for j in range(0, len(n), 40):
                P = Pool(S, n[j:j+40], len(n[j:j+40])); fx = Effects(s, P.unit); fx.varied = condition(c, self.s['differences']); check = Check(s['bad_readings'], P.usual_rms)
                for i in range(len(P)):
                    raw, base, have, x, *_ = fixed_scan(P, i, fx, 'real life', 'smallest number'); gr, ph = fx.assumed(p, P.group[i:i+1], P.phase[i:i+1], x); use = check(raw, base, torch.arange(280, device=P.d)) == 0; good = [o for o in order_of(P.ids[i], 'all', have.cpu().numpy(), 'smallest number') if bool(use[o])]; C = [k for k in G.COUNTS if k <= len(good)]; m = maps_of([net], p, raw, base, gr[0], ph[0], [good[:k] for k in C], use); J = Judge(P.defects[i]); rows += [dict(plate=P.ids[i], count=k, defects=P.defects[i].tolist(), **J(m, h)) for h, k in enumerate(C)]
                g.check(); del P; torch.cuda.empty_cache()
            return rows
        with self.work('repeat smallest number') as g:
            net, p, s = self.ai(NEW)
            for c in LIMITED:
                R = self.part(g, f'smallest, {c}', lambda: make(c, net, p, s, g)); T[c] = {}
                for k in G.COUNTS: q = [r for r in R if r['count'] == k]; f = [v for r in q for v in r['found']]; T[c][k] = dict(scans=len(q), found=100*float(np.mean(f)), false_per_100=100*float(np.mean([r['facts'][2] for r in q])))
        return dict(table={c: {str(k): v for k, v in t.items()} for c, t in T.items()}, fewest_good_recordings=G.smallest(T), rule=dict(found=G.FOUND, false_per_100=G.FALSE), plates=len(n), chosen_on='adaptive training plates')

    def strict(self):
        """The saved results of the 105 checking plates (two draws), and how often the safeguard would have held back the map."""
        few = read_json(self.R/'smallest.json')['fewest_good_recordings']; out = {}
        for way, folder in ((OLD, 'baseline'), (NEW, 'fine_tuned')):
            R = [r for f in sorted((self.before/'work'/folder).glob('*.json')) for r in read_json(f)]; R = [r for r in R if way == NEW or 'crosstalk removal' in r['way']]
            for c in LEVELS:
                for n in (10, 35, 70):
                    q = [r for r in R if (r['condition'], r['count']) == (c, n)]
                    if len({(r['plate'], r['draw']) for r in q}) != 210 or len(q) != 210: raise End(f'{way}, {c}, {n}: {len(q)} results instead of 210')
                    out.setdefault(way, {}).setdefault(c, {})[str(n)] = dict(G.groups(q), not_enough=None if few is None else 100*float(np.mean([r['count']-r['skipped'] < few for r in q])))
        return dict(what='105 reconstruction checking plates, 2 draws', tables=out)

    def run(self):
        h = self.step('healthy_scans', self.healthy); self.say('false holes per 100 healthy scans, 35 recordings: '+'; '.join(f"{a}: "+', '.join(f'{c} {v:.1f}' for c, v in q.items()) for a, q in h['false_per_100'].items())+f"; limit {'holds' if h['stays'] else 'DOES NOT HOLD'}", True)
        self.step('real_plate_copies', self.copies); z = self.step('smallest', self.smallest); self.say(f"smallest number of good recordings: {z['fewest_good_recordings']}", True); self.step('strict', self.strict); self.say(f"repeat done, {self.hours('varied repeat'):.2f} GPU hours", True)
        if not h['stays']: raise End('the new reconstruction AI misses the limit on healthy scans: the user decides')


if __name__ == '__main__':
    if sys.argv[1:] == ['one']: sys.exit(one(Repeat(apart=True)))
    p = Repeat(); p.say(f'REPEAT START ({p.hours():.2f} GPU hours used)', True); sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.repeat', 'one']))
