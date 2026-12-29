"""The plan of the user of 2026-12-29: crosstalk removed, a baseline, fine-tuning of the finished AI, and the simulated copies of the real plates. At most 20 GPU hours for all work together, with everything before.

  python -B -u -m reconstruction_ai.large.tune_plan          (in tmux; given again, it continues; progress: TRAXIS-ai/logs/varied_4/state.txt)

1. Crosstalk. crosstalk.py was developed on training plates. Test on the 105 reconstruction checking plates, LIMITS committed before it:
   strong differences: at most 10% of the good recordings refused
   broken recordings: found at most 2 points less often than now. "Now" = today's check on the same recordings without crosstalk, because with strong crosstalk today's check refuses nearly every recording, good or broken;
   the simple comparison with today's check on the recordings with crosstalk is shown too. All seven kinds of broken recordings together, at every level of differences, and without differences
   no extra differences: at most 1 point fewer holes found by the finished AI with 35 recordings than without the removal
2. Baseline: the finished AI (45,000 steps) with the correction for thickness and direction, nothing hidden, and the removal.
3. If it finds at least 92% with medium AND at least 85% with strong differences (35 recordings), nothing is trained.
4. Fine-tuning: 15,000 more steps from the finished AI, learning rate 0.0002 (a fifth), the last step is used (no choice with the checking plates). Half of the examples without extra differences or with small ones (a quarter each),
   35% medium, 15% strong. Half of the examples are chosen evenly; in the other half plates with two holes count three times, and plates with a hole of at most 1.0 mm depth three times.
5. LIMITS against step 2, all 105 plates, 35 recordings: no extra differences: at most 2 points fewer holes and at most 2 more false holes per 100 scans; medium: at least 5 points more holes, or at least 92% found;
   healthy scans: not more false holes in total (50 scans each without, with small, medium and strong differences). All hold: the new version is used. Otherwise the finished AI stays.
6. The chosen AI on the simulated copies of the real plates, sharp and with rounded corners, with the same random numbers. Only a look: nothing is chosen with it. P05 has no rounded copy, P03b neither.
No final test, no adaptive training."""
import copy
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np

from .core import places, read_json
from .cross_plan import TOGETHER, Cross, all_there
from .crosstalk import with_crosstalk_removed
from .honest import full_table, nothing_hidden, prepared
from .retrain import DRAWS, End, NONE, condition, every, now, one, test

MOST_HOURS = 20.; N = '35'
CROSS = dict(refused=10., broken=2., fewer=1.); SKIP = dict(medium=92., strong=85.); TUNED = dict(fewer=2., more_false=2., more=5., enough=92.)
TUNE = dict(steps=15000, lr=.0002, check_every=5000, seed=1, use_last=True); MIX = dict(mix=[.5, .35, .15], small_without=.5)
SHOWN = dict(what='fit.more_often: as_before of the examples are chosen evenly, the rest shows these plates so many times as often', as_before=.5, two_holes=3., small_and_shallow=1., shallow=3.)
WITHOUT, WITH = 'finished AI, correction', 'finished AI, correction and crosstalk removal'; NEW = 'fine-tuned AI'
REAL = Path.home()/'real_plate_rounded_corners'; REAL_DRAWS = 200


def exact():
    """The graphics card adds in the same order every time, so two ways are compared on exactly the same recordings."""
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)


def judge_cross(levels, table):
    """The three limits of step 1. levels {condition: refused/found in percent}."""
    fewer = table['all'][WITHOUT][NONE][N]['found']-table['all'][WITH][NONE][N]['found']; lost = {c: v['broken_found_now_without_crosstalk']-v['broken_found'] for c, v in levels.items()}
    held = dict(refused=levels['all strong']['refused'] <= CROSS['refused']+1e-9, broken=max(lost.values()) <= CROSS['broken']+1e-9, holes=fewer <= CROSS['fewer']+1e-9); return dict(limits=CROSS, refused_with_strong=levels['all strong']['refused'], broken_found_less=lost, fewer_holes_without_crosstalk=fewer, held={k: bool(v) for k, v in held.items()}, go_on=bool(all(held.values())))


def enough_already(table): v = {k: table['all'][WITH][f'all {k}'][N]['found'] for k in SKIP}; return dict(limits=SKIP, found=v, skip=bool(all(v[k] >= SKIP[k]-1e-9 for k in SKIP)))


def judge_tuned(old, new, healthy_old, healthy_new):
    """The limits of step 5. old, new: {condition: {number: found, false_per_100}}; healthy_...: false holes in all healthy scans together (35 recordings)."""
    a, b, m, n = old[NONE][N], new[NONE][N], old['all medium'][N], new['all medium'][N]; e = 1e-9
    held = dict(found=a['found']-b['found'] <= TUNED['fewer']+e, false=b['false_per_100']-a['false_per_100'] <= TUNED['more_false']+e, medium=n['found']-m['found'] >= TUNED['more']-e or n['found'] >= TUNED['enough']-e, healthy=healthy_new <= healthy_old)
    return dict(limits=TUNED, fewer_without=a['found']-b['found'], more_false_without=b['false_per_100']-a['false_per_100'], more_with_medium=n['found']-m['found'], medium=n['found'], healthy_false=[healthy_old, healthy_new], held={k: bool(v) for k, v in held.items()}, use_new=bool(all(held.values())))


def tune_settings(settings, file, ranges):
    from .fit import digest_of
    s = with_crosstalk_removed(settings); s['training'].update(TUNE, start_from=dict(file=str(file), sha256=digest_of(file)), more_often=dict(SHOWN)); s['differences'] = dict(copy.deepcopy(ranges), on=True, **MIX); return s


def refused(pool, settings, ranges, guard, draw=0):
    """Good and broken recordings that the check refuses, with today's check and with crosstalk removed -> {condition: percent}"""
    import torch

    from .bad import Check
    from .examples import BROKEN, Effects, fixed_scan
    from .core import seed_of
    a, b = (Check(s['bad_readings'], pool.usual_rms) for s in (settings, with_crosstalk_removed(settings))); o = torch.arange(280, device=pool.d); none = dict(ranges, crosstalk=[0.]*3); rows = []
    for c in TOGETHER:
        fx = Effects(dict(settings, differences=dict(ranges, on=False)), pool.unit)
        for i in range(len(pool)):
            scans = []
            for r in (ranges, none): fx.varied = condition(c, r); raw, base, have, *_ = fixed_scan(pool, i, fx, 'real life', draw); scans.append((raw, base))
            (raw, base), (raw0, base0) = scans; name = seed_of('broken recordings', pool.ids[i], draw); g = lambda: torch.Generator(pool.d).manual_seed(name); kind = torch.randint(len(BROKEN), (280,), device=pool.d, generator=g()); hurt, hurt0 = (fx.broken(y, kind, g()) for y in (raw, raw0)); n = int(have.sum()); t = lambda k, y, z: (k(y, z, o) > 0)[have]
            v = dict(now=t(a, raw, base), refused=t(b, raw, base), now_without_crosstalk=t(a, raw0, base0), refused_without_crosstalk=t(b, raw0, base0), broken_found_now=t(a, hurt, base), broken_found=t(b, hurt, base), broken_found_now_without_crosstalk=t(a, hurt0, base0), broken_found_without_crosstalk=t(b, hurt0, base0)); k = kind[have]
            rows.append((c, n, {q: int(w.sum()) for q, w in v.items()}, [[int((k == j).sum()), *(int(v[q][k == j].sum()) for q in ('broken_found_now_without_crosstalk', 'broken_found'))] for j in range(len(BROKEN))])); guard.check()
    out = {}
    for c in TOGETHER: R = [r for r in rows if r[0] == c]; m = sum(r[1] for r in R); K = np.array([r[3] for r in R]).sum(0); out[c] = dict(plates=len(R), recordings=m, **{q: 100*sum(r[2][q] for r in R)/m for q in R[0][2]}, kinds={b: dict(now_without_crosstalk=float(100*K[j, 1]/K[j, 0]), found=float(100*K[j, 2]/K[j, 0])) for j, b in enumerate(BROKEN)})
    return out


class Tune(Cross):
    draws = REAL_DRAWS

    def __init__(self, **k):
        from .core import load_settings
        s = k.pop('s', None) or load_settings(); at = places(s)['work']; k.setdefault('home', at/'varied_4'); k.setdefault('logs', at/'logs/varied_4'); super().__init__(s=s, **k); self.finished = self.old/'reconstruction.pt'

    def compare(self, name, files, ways):
        """Holes on all checking plates and false holes on healthy scans, for these ways."""
        from .score import judge_healthy
        n = self.plates(); healthy = {}; exact()
        with self.work(name) as g:
            rows = test(files, self.store(), n, self.s['differences'], self.s['limits'], self.W/name, g, TOGETHER, ways); used = all_there(rows, len(n)); P = self.pool(0)
            for j, (w, (m, how)) in enumerate(ways.items()):
                s = how(self.settings_of(files[m])); s['differences'] = dict(self.s['differences'], on=False); net, p = prepared(files[m], s)
                healthy[w] = {c: {str(k): sum(r['false_defects'] for r in R if r['count'] == k) for k in (10, 35, 70)} for c in TOGETHER for R in [judge_healthy([net], p, P, s, 'checking', (10, 35, 70), g, ('real life',), condition(c, self.s['differences']))]}
        return dict(plates=used, draws=DRAWS, table=full_table(rows), healthy_scans=self.s['healthy_scans']['checking'], healthy_false=healthy)

    def cross(self):
        with self.work('crosstalk check') as g:
            s = nothing_hidden(self.settings_of(self.finished)); out = {}; exact(); P = [self.pool(j) for j in range(0, len(self.plates()), 35)]; T = [refused(p, s, self.s['differences'], g) for p in P]
        for c in TOGETHER:
            m = [t[c]['recordings'] for t in T]; mean = lambda f: float(np.average([f(t[c]) for t in T], weights=m)); out[c] = dict(plates=sum(t[c]['plates'] for t in T), recordings=sum(m), **{q: mean(lambda v: v[q]) for q in T[0][c] if q not in ('plates', 'recordings', 'kinds')}, kinds={b: {k: mean(lambda v: v['kinds'][b][k]) for k in ('now_without_crosstalk', 'found')} for b in T[0][c]['kinds']})
        if any(v['plates'] != len(self.plates()) for v in out.values()): raise End('not all plates were used')
        return dict(levels=out)

    def tuned(self): return self.train('reconstruction_tuned', tune_settings(self.settings_of(self.finished), self.finished, self.s['differences']))

    def total(self, r, way): return sum(v[N] for v in r['healthy_false'][way].values())

    def rounded(self):
        """A dataset of its own for the copies with rounded corners -> folder"""
        from .real_plates import ONLY
        from .store import check, convert_plates
        f = self.W/'rounded-real'; healthy = [p for p in places(self.s)['healthy'] if p.exists()][:1]; r = convert_plates(f, REAL/'plates', healthy, 'real', REAL/'glue_parts', only=ONLY); c = check(f, self.s)
        if r['problems'] or c['problems']: raise End(f"problems with the rounded copies: {r['problems'] or c['problems']}")
        return f

    def real(self, files):
        from .real_plates import healthy, tell
        from .score import judge
        from .store import Pool, Store
        class Copies(Pool): ids = property(lambda self: [i.split('_rho')[0] for i in super(Copies, self).ids])          # the same random numbers for the sharp and the rounded copy
        out = {}; exact(); sets = dict(sharp=Path(str(self.dataset).rstrip('/')+'-real'), rounded=self.rounded())
        with self.work('real plate copies') as g:
            for k, folder in sets.items():
                S = Store(folder); P = Copies(S, range(len(S)), len(S))
                for name, f in files.items():
                    s = with_crosstalk_removed(self.settings_of(f)); s['differences'] = dict(self.s['differences'], on=False); net, p = prepared(f, s)
                    for c in (NONE, 'all medium'):
                        rows = [dict(r, plate=r['plate'].split(':', 1)[1]) for r in judge([net], p, P, s, ('real life',), (10, 35, 70), ('all',), self.draws, g, differences=condition(c, self.s['differences']))]; out.setdefault(name, {}).setdefault(c, {})[k] = tell(rows+(healthy(net, p, P, s, self.draws, g) if c == NONE and k == 'sharp' else [])); print(f'{name}, {c}, {k} copies done', flush=True)
        return dict(what='simulated copies of the real plates, only a look: nothing was trained or chosen with it', draws=self.draws, senders='all', tables=out)

    def run(self):
        L = self.step('crosstalk', self.cross)['levels']; b = self.step('baseline', lambda: self.compare('baseline', dict(old=self.finished), {WITHOUT: ('old', nothing_hidden), WITH: ('old', with_crosstalk_removed)})); j = judge_cross(L, b['table']); self.say(f'crosstalk: {json.dumps(j)}', True)
        if not j['go_on']: raise End('a limit of the crosstalk removal does not hold: the user decides')
        k = enough_already(b['table']); self.say(f'baseline: {json.dumps(k)}', True); chosen, files = 'finished AI', {'finished AI': self.finished}
        if not k['skip']:
            f = self.tuned(); t = self.step('fine_tuned', lambda: self.compare('fine_tuned', dict(new=f), {NEW: ('new', with_crosstalk_removed)})); d = judge_tuned(b['table']['all'][WITH], t['table']['all'][NEW], self.total(b, WITH), self.total(t, NEW)); self.say(f'fine-tuning: {json.dumps(d)}', True); files[NEW] = f; chosen = NEW if d['use_new'] else chosen
        self.say(f'chosen: {chosen}', True); self.step('real_plate_copies', lambda: self.real(files)); self.say(f'ALL DONE, {self.hours():.2f} of {MOST_HOURS:g} GPU hours used, chosen: {chosen}')


if __name__ == '__main__':
    if sys.argv[1:] == ['one']: sys.exit(one(Tune(apart=True)))
    p = Tune(); p.say(f'PLAN START ({p.hours():.2f} of {MOST_HOURS:g} GPU hours used)'); sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.tune_plan', 'one']))
