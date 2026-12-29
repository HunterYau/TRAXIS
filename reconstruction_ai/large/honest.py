"""Nothing hidden: checks what the program knew that nobody knows on a real plate, and what changes without it (asked for by the user on 2026-12-28). No final test.

  python -B -u -m reconstruction_ai.large.honest            (checks; then the same with "night": long training, test, adaptive AI; given again, it continues; progress: TRAXIS-ai/logs/varied_2/state.txt)

Preparation 1 (all AIs so far): the wave speeds were given with an error of up to 1%, in the tests too; training also passed the true speed and trigger difference to the lining up, and kept recordings the tests skip.
Preparation 2 (prepare.steps_version): only the calculated speeds of the nominal plate are given; everything else is estimated from the recordings, by the same steps in training, tests and adaptive AI.

  speeds     wave speeds from the healthy scan alone, planned PZT positions, full real-life effects: how often are they right to 1%? 105 checking plates, 2 draws; with 3, 10, 35, 70 and all recordings
  finished   the finished AI (45,000 steps) with the new correction: speeds given (1), and estimated (2). 105 checking plates, 10, 35 and 70 recordings, 2 draws
  hint       the same recordings with and without the true starting value, 3, 10, 35 and 70 recordings: how much do the corrected signals and the maps change? The correction the finished AI was trained with, and the new one
  short      one training of 6,000 steps like "short_new_mix" (same mix, seed, starting weights, plates, settings), but with preparation 2
  compare    both short AIs on the 105 checking plates and on healthy scans, each with its own preparation; the older one also with preparation 2

RULES, fixed before any result, 35 recordings, for each of: no extra difference, all small, all medium (strong is only reported):
  the version without hidden values is used, unless it finds at least 5 points fewer holes or draws at least 5 more false holes per 100 scans (plates with holes, or healthy scans with full real-life effects): then stop and ask
  hint: it matters if the corrected signals change by more than 5% of the hole signal (median, 10 recordings) or the holes found by 2 points or more (35 recordings)"""
import copy
import json
from pathlib import Path
import sys

import numpy as np

from .core import load_settings, now, places, read_json, save_json
from .retrain import End, NONE, Plan, condition, every, one, test
from .unequal import NAME
from .varied import LEVELS

COUNTS = (3, 10, 35, 70); TOGETHER = (NONE, *(f'all {l}' for l in LEVELS)); DECIDE = TOGETHER[:3]; DRAWS = 2; ONE_START_FROM = 15
RULES = dict(recordings=35, fewer_found=5., more_false=5., hint_share_of_hole_signal=.05, hint_recordings=10, hint_found=2.)


def nothing_hidden(settings, version=2):
    """The same settings with preparation 2 (or 1). one_start_from: scans with so many recordings use one starting point of the correction, now everywhere and not only in training."""
    s = copy.deepcopy(settings); s['other_plate']['plate_difference'] = NAME; s.pop('preparation', None); s['training'].pop('one_start_from', None)
    if version > 1: s['preparation'] = dict(version=version, one_start_from=ONE_START_FROM)
    return s


def prepared(file, settings):
    from .fit import load_model
    from .prepare import Prepare
    net, prep, z = load_model(file); p = Prepare(json.loads(z['scale']), settings, z['model_config']['arrival_mixed']); p.limits = prep.limits; return net, p


# ---------------------------------------------------------------- measurements
def speeds(prep, pool, settings, ranges, conditions=TOGETHER, counts=(*COUNTS, 280), draws=DRAWS, guard=None):
    """Errors (share) of the estimated S0 and A0 group speeds at the five frequencies, and of thickness and direction, from healthy scans alone."""
    import torch

    from .bad import Check
    from .examples import Effects, fixed_scan
    from .score import order_of
    from .store import wave_speeds
    nominal = torch.tensor(wave_speeds()['group'], device=pool.d, dtype=torch.float32)[None]; rows = []; check = Check(settings['bad_readings'], pool.usual_rms); every_ = torch.arange(280, device=pool.d); zero = torch.zeros(1, device=pool.d)
    for c in conditions:
        fx = Effects(settings, pool.unit); fx.varied = condition(c, ranges)
        for i in range(len(pool)):
            for r in range(draws):
                raw, base, have, x, *_ = fixed_scan(pool, i, fx, 'real life', r); fine = check.one(base, every_, None, True) == 0; order = order_of(pool.ids[i], 'all', have.cpu().numpy(), r); n = [k for k in counts if k <= len(order) or k == 280]; h = x['differences']['healthy'] if 'differences' in x else dict(thickness=zero, direction=zero)
                real = prep.other.speeds(prep.warmer(nominal, x['old']['stretch']), dict(base_thickness=h['thickness'], thickness=zero))
                for k in n:
                    o = torch.tensor(order[:k], device=pool.d)[None]; m = fine[o]; b = prep.other.alone(base[o], o, m, nominal); g = prep.other.speeds(prep.own_speeds(nominal, nominal, b)[0], dict(b, thickness=zero)); plain = nominal/real-1
                    rows.append(dict(plate=pool.ids[i], condition=c, draw=r, count=k, used=int(m.sum()), error=(g/real-1)[0].tolist(), not_estimated=plain[0].tolist(), thickness_mm=float(b['base_thickness']-h['thickness']), direction=float(b['base_direction']-h['direction'])))
                if guard: guard.check()
    return rows


def speeds_table(rows):
    out = {}
    for c, k in dict.fromkeys((r['condition'], r['count']) for r in rows):
        R = [r for r in rows if (r['condition'], r['count']) == (c, k)]; e, p = (np.abs([r[q] for r in R]) for q in ('error', 'not_estimated')); f = lambda v: dict(all_ten_below_1_percent=float(100*(v.max((1, 2)) < .01).mean()), **{f'{m}_below_1_percent': float(100*(v[:, j].max(1) < .01).mean()) for j, m in enumerate(('S0', 'A0'))}, **{f'{m}_{n}': float(100*q(v[:, j].max(1))) for j, m in enumerate(('S0', 'A0')) for n, q in (('median', np.median), ('95', lambda z: np.quantile(z, .95)), ('worst', np.max))})
        out.setdefault(c, {})[str(k)] = dict(scans=len(R), **f(e), without_estimating=f(p), thickness_mm_95=float(np.quantile(np.abs([r['thickness_mm'] for r in R]), .95)), direction_percent_95=float(100*np.quantile(np.abs([r['direction'] for r in R]), .95)))
    return out


def hint(net, preps, pool, settings, ranges, conditions=(NONE, 'all medium'), counts=COUNTS, guard=None):
    """preps {name: Prepare 1}. The same recordings, lined up with and without the true starting value."""
    import torch

    from .bad import Check
    from .examples import Effects, fixed_scan
    from .prepare import draw_maps
    from .score import Judge, order_of
    rows = []; keep = pool.signals; check = Check(settings['bad_readings'], pool.usual_rms); yes = torch.ones(1, dtype=torch.bool, device=pool.d)
    for c in conditions:
        fx = Effects(settings, pool.unit); fx.varied = condition(c, ranges)
        for i in range(len(pool)):
            raw, base, have, x, *_ = fixed_scan(pool, i, fx, 'real life', 0); pool.signals = lambda *a, **k: (lambda h, d, b: (h, 0*d, b))(*keep(*a, **k))
            try: without, *_ = fixed_scan(pool, i, fx, 'real life', 0)
            finally: pool.signals = keep
            use = check(raw, base, torch.arange(280, device=pool.d)) == 0; order = order_of(pool.ids[i], 'all', have.cpu().numpy(), 0); g, ph = fx.assumed(next(iter(preps.values())), pool.group[i:i+1], pool.phase[i:i+1], x); J = Judge(pool.defects[i])
            for k in counts:
                if k > len(order): continue
                o = torch.tensor(order[:k], device=pool.d)[None]; m = use[o]; f = fx.freq[o]; u = pool.unit[f][..., None]; size = lambda v: float((v*m[..., None]).norm())
                for name, prep in preps.items():
                    got = []
                    for start in (None, (x['slower'], x['late'])): obs, line = prep(raw[o], base[o], o, m, g, ph, yes, start); p = draw_maps([net], obs); got.append((obs['signals'][:, :, 1]*prep.table[f][..., 1:]/u, p, J(p), float(line['slower'])))
                    (a, p, ja, ea), (b, q, jb, eb) = got; d = size(a-b); rows.append(dict(plate=pool.ids[i], condition=c, correction=name, count=k, of_full=d/max(size(raw[o]/u), 1e-30), of_hole=d/max(size((raw-without)[o]/u), 1e-30), map_change=float((p['probability']-q['probability']).abs().max()), holes=len(ja['found']), found_without=sum(ja['found']), found_with=sum(jb['found']), false_without=int(ja['facts'][2]), false_with=int(jb['facts'][2]), score_without=ja['score'], score_with=jb['score'], slower_changed=abs(ea-eb)))
            if guard: guard.check()
    return rows


def hint_table(rows):
    out = {}
    for n, c, k in dict.fromkeys((r['correction'], r['condition'], r['count']) for r in rows):
        R = [r for r in rows if (r['correction'], r['condition'], r['count']) == (n, c, k)]; q = lambda key: dict(zip(('median', '95', 'worst'), (float(v) for v in np.quantile([r[key] for r in R], (.5, .95, 1.))))); s = lambda key: sum(r[key] for r in R); h = s('holes')
        out.setdefault(n, {}).setdefault(c, {})[str(k)] = dict(scans=len(R), percent_of_full_signal={a: 100*b for a, b in q('of_full').items()}, percent_of_hole_signal={a: 100*b for a, b in q('of_hole').items()}, largest_change_of_the_map=q('map_change'), found_without=100*s('found_without')/h, found_with=100*s('found_with')/h, false_without=100*s('false_without')/len(R), false_with=100*s('false_with')/len(R), score_without=s('score_without')/len(R), score_with=s('score_with')/len(R))
    return out


def hint_matters(t):
    """The two limits of the user, for every correction, with no extra difference."""
    r = RULES; return {n: dict(share_of_hole_signal=v[NONE][str(r['hint_recordings'])]['percent_of_hole_signal']['median'], found=v[NONE]['35']['found_with']-v[NONE]['35']['found_without'], matters=bool(v[NONE][str(r['hint_recordings'])]['percent_of_hole_signal']['median'] > 100*r['hint_share_of_hole_signal'] or abs(v[NONE]['35']['found_with']-v[NONE]['35']['found_without']) >= r['hint_found']-1e-9)) for n, v in t.items()}


def full_table(rows):
    """Per way, condition and number of recordings, for all holes and the hard groups: found, false holes, errors in position, width and depth, map score."""
    small = lambda d: d[3] <= .8; out = {}
    for g, (which, want) in {'all': (lambda D: True, lambda d: True), '20x0.75': (lambda D: any(small(d) and abs(d[2]-20) < .5 for d in D), lambda d: small(d) and abs(d[2]-20) < .5), '0.75 mm deep': (lambda D: any(map(small, D)), small), 'two-hole plates': (lambda D: len(D) == 2, lambda d: True)}.items():
        for w, c, n in dict.fromkeys((r['way'], r['condition'], r['count']) for r in rows):
            R = [r for r in rows if (r['way'], r['condition'], r['count']) == (w, c, n) and which(r['defects'])]
            if R: E = [e for r in R for e, d in zip(r['each'], r['defects']) if want(d)]; got = np.array([e for e in E if e] or [[np.nan]*3]); out.setdefault(g, {}).setdefault(w, {}).setdefault(c, {})[str(n)] = dict(scans=len(R), holes=len(E), found=100*sum(e is not None for e in E)/len(E), false_per_100=100*float(np.mean([r['facts'][2] for r in R])), **dict(zip(('position_mm', 'width_mm', 'depth_mm'), got.mean(0).tolist())), score=float(np.mean([r['score'] for r in R])), skipped=float(np.mean([r['skipped'] for r in R])))
    return out


def decide(t, healthy, old='hint', new='no hidden values'):
    """The user's rule. healthy {way: {condition: false holes per 100 healthy scans with 35 recordings}}"""
    n = str(RULES['recordings']); out = {}
    for c in DECIDE: a, b = (t['all'][w][c][n] for w in (old, new)); out[c] = dict(fewer_found=a['found']-b['found'], more_false=b['false_per_100']-a['false_per_100'], more_false_on_healthy_plates=healthy[new][c]-healthy[old][c])
    worse = [c for c, v in out.items() if v['fewer_found'] >= RULES['fewer_found']-1e-9 or max(v['more_false'], v['more_false_on_healthy_plates']) >= RULES['more_false']-1e-9]; return dict(rule=RULES, each=out, worse=worse, use_it=not worse)


# ---------------------------------------------------------------- one step after the other
class Honest(Plan):
    def __init__(self, first=None, **k): s = k.pop('s', None) or load_settings(); at = places(s)['work']; k.setdefault('home', at/'varied_2'); k.setdefault('logs', at/'logs/varied_2'); k.setdefault('adaptive_hours', 0.); super().__init__(s, **k); self.first = Path(first or at/'varied/work/short_new_mix.pt')

    def pool(self, i=None):
        from .store import Pool
        S = self.store(); n = S.part('reconstruction_checking'); n = n if i is None else n[i:i+35]; return Pool(S, n, len(n))

    def settings_of(self, file):
        import torch
        s = json.loads(torch.load(file, map_location='cpu', weights_only=True)['settings']); s['limits'] = self.s['limits']; return s

    def rows(self, name, do):
        """35 plates at a time, finished parts are kept. do(pool, guard) -> rows"""
        n = len(self.store().part('reconstruction_checking')); files = [self.W/f'{name}_{j}.json' for j in range(0, n, 35)]
        if not all(f.exists() for f in files):
            with self.work(name) as g:
                for j, f in zip(range(0, n, 35), files):
                    if not f.exists(): save_json(f, do(self.pool(j), g)); print(f'{name}: plates {j+1}-{min(j+35, n)} done', flush=True)
        return [r for f in files for r in read_json(f)]

    def step(self, name, make):
        f = self.R/f'{name}.json'
        if not f.exists(): save_json(f, dict(make(), made=now())); self.say(f'{name}: finished ({self.hours():.2f} GPU hours used)')
        return read_json(f)

    def speeds(self):
        def do(P, g):
            s = nothing_hidden(self.settings_of(self.old/'reconstruction.pt')); s['differences'] = dict(self.s['differences'], on=False); return speeds(prepared(self.old/'reconstruction.pt', s)[1], P, s, self.s['differences'], guard=g)
        return dict(table=speeds_table(self.rows('speeds', do)))

    def finished(self):
        S = self.store(); f = self.old/'reconstruction.pt'
        with self.work('finished AI') as g: rows = test(dict(old=f), S, S.part('reconstruction_checking'), self.s['differences'], self.s['limits'], self.W/'finished', g, TOGETHER, {'speeds given': ('old', lambda s: nothing_hidden(s, 1)), 'speeds estimated': ('old', nothing_hidden)})
        return dict(table=full_table(rows))

    def hint(self):
        f = self.old/'reconstruction.pt'
        def do(P, g): s = self.settings_of(f); s['differences'] = dict(self.s['differences'], on=False); net, a = prepared(f, s); _, b = prepared(f, nothing_hidden(s, 1)); return hint(net, {'the one the finished AI was trained with': a, 'new': b}, P, s, self.s['differences'], guard=g)
        t = hint_table(self.rows('hint', do)); return dict(table=t, limits=hint_matters(t))

    def short_settings(self): return nothing_hidden(self.settings_of(self.first))

    def compare(self):
        from .score import judge_healthy
        from .trial import divide
        S = self.store(); frozen = dict(self.frozen, limits=self.s['limits']); a, b = divide(S, frozen); mine = self.train('short_no_hidden_values', self.short_settings(), (a, b)); files = dict(first=self.first, mine=mine); ways = {'hint': ('first', lambda s: nothing_hidden(s, 1)), 'hint, tested without hidden values': ('first', nothing_hidden), 'no hidden values': ('mine', nothing_hidden)}; H = {}
        with self.work('compare') as g:
            rows = test(files, S, S.part('reconstruction_checking'), self.s['differences'], self.s['limits'], self.W/'compare', g, TOGETHER, ways); P = self.pool(0)
            for w, (m, how) in ways.items():
                f = self.W/'compare'/f"healthy_{w.replace(' ', '_').replace(',', '')}.json"
                if not f.exists(): s = how(self.settings_of(files[m])); s['differences'] = dict(s['differences'], on=False); net, p = prepared(files[m], s); save_json(f, {c: judge_healthy([net], p, P, s, 'checking', (10, 35, 70), g, ('real life',), condition(c, self.s['differences'])) for c in TOGETHER})
                H[w] = {c: {str(n): 100*float(np.mean([r['false_defects'] for r in v if r['count'] == n])) for n in (10, 35, 70)} for c, v in read_json(f).items()}
        t = full_table(rows); return dict(table=t, healthy_false_per_100=H, scans_of_healthy_plates=self.s['healthy_scans']['checking'], decision=decide(t, {w: {c: v['35'] for c, v in q.items()} for w, q in H.items()}))

    def run(self):
        self.step('speeds', self.speeds); self.step('finished_ai', self.finished); h = self.step('hint', self.hint); self.say(f"hint: {json.dumps(h['limits'])}", True)
        if not self.first.exists(): raise End('the short training to compare with is not there')
        d = self.step('compare', self.compare)['decision']; self.say(f"decision: {'the version without hidden values is used' if d['use_it'] else 'STOP AND ASK, worse with: '+', '.join(d['worse'])}", True); self.say(f'ALL DONE, {self.hours():.2f} GPU hours used')


OLD_WAYS = {'old AI as it was': ('old', 'speed'), 'old AI, new correction, speeds given': ('old', lambda s: nothing_hidden(s, 1)), 'old AI, new correction, speeds estimated': ('old', nothing_hidden), 'new AI': ('new', nothing_hidden)}


class Night(Honest):
    """Steps 2 to 4 of retrain.py without hidden values, in the folder varied_2: long training, test on the 105 plates, adaptive AI. Starts only if the short check of retrain.py and the comparison of this file say yes."""
    MARGIN = .5          # GPU hours kept for the last checks

    def ways(self): return OLD_WAYS

    def long_settings(self): return self.short_settings()

    def run(self):
        a = read_json(self.first.parent.parent/'results/short_check.json'); b = read_json(self.R/'compare.json')['decision']
        if not a['go_on']: raise End('the short check of the new mix says no')
        if not b['use_it']: raise End('the version without hidden values is worse than allowed: the user decides')
        c = read_json(self.R/'train_short_no_hidden_values.json'); self.adaptive_hours = read_json(self.logs.parent/'varied/adaptive_hours.json')['hours']+self.MARGIN; model = self.long(c['seconds']/c['steps_done']); r = self.test105(model); self.say(f"test on the 105 plates: small differences, 35 recordings: {r['found']:.1f}% found, {r['false_per_100']:.1f} false holes per 100 scans: {'go on' if r['go_on'] else 'STOP'}", True)
        if not r['go_on']: raise End('the new reconstruction AI misses the limits for the adaptive AI')
        r = self.adaptive(model); d = r['senders']['all']['benchmarks']['groups']['all plates']['adaptive_AI_minus_fixed_list']; self.say(f"adaptive AI minus fixed list {d['difference']:+.4f} ({d['low']:+.4f} to {d['high']:+.4f}), {r['senders']['all']['benchmarks']['verdict']} (main opponent: the old fixed list)"); self.say(f'NIGHT DONE, {self.hours():.2f} GPU hours used')


if __name__ == '__main__':
    if sys.argv[1:] in (['one'], ['night', 'one']): sys.exit(one((Night if 'night' in sys.argv else Honest)(apart=True)))
    p = Honest(); p.say(f"{'NIGHT' if 'night' in sys.argv else 'CHECKS'} START ({p.hours():.2f} GPU hours used)"); sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.honest', *sys.argv[1:], 'one']))
