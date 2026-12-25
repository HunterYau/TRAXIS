"""The improved reconstruction AI on the 5 PHYSICS-SIMULATED plates. A demonstration, not a clean final test: S1, S2 and S1S3 were already looked at in Test 4,
and one-defect and two-defects were used to adjust the artificial signal maker.

  python -B -m rehearsal.physics plan        writes down settings and rules before any result
  python -B -m rehearsal.physics show        old and new version on all 5 plates, without more training
  python -B -m rehearsal.physics echoes      do echoes arrive when the lookup expects them?
  python -B -m rehearsal.physics lone        the same with only the recordings in which an echo should stand alone
  python -B -m rehearsal.physics matched     the same by fitting S0 and A0 echoes to all recordings together
  python -B -m rehearsal.physics practice    copies practise on two groups of plates, and are tested on the third
  python -B -m rehearsal.physics summary     does practice help on the group a copy didn't see?
  python -B -m rehearsal.physics tables      small per-plate result files
  python -B -m rehearsal.physics plots"""
import gc
import json
import sys
import time

import numpy as np
import torch

from adaptive_ai.score import SmoothTruth, combine
from plate_recordings.core import load_config as saver_config
from plate_recordings.speeds import entries
from reconstruction_ai.data import Dataset

from . import imperfect
from .common import CFG, DT, KHZ, OPT, OUT, PHYSICS, RESULTS, T, clean, main, now, plain, save_json, save_torch, sealed_ok, seed_of
from .connect import Judge
from .feed import Feed, analytic, judge, maps_for
from .improve import Budget as _Budget, SpeedBatches, give_back_memory, load, speeds_of
from .pick import models_used
from .plates import SEED, SYMMETRY, WORLD, Plates, truth_maps, turn
from .recon import TRAIN, details, loss_of, optimizer_for, table
from .test1 import verdict

HERE = RESULTS/'physics'; STORE = OUT/'physics'; MANIFEST = PHYSICS.parent.parent/'five-plates-v2/manifest.json'; NEW = ['best_arrivals']
GROUPS = {'one-defect and two-defects': ('one-defect', 'two-defects'), 'S1 and S1S3': ('S1', 'S1S3'), 'S2': ('S2',)}; ORDER = ('one-defect', 'two-defects', 'S1', 'S1S3', 'S2')
SETTING = dict(lr=1e-4, steps=1000, physics=.6, warmup=.1, batch=16); SEEDS = (0, 1, 2); DRAWS = 10; COUNTS = (20, 10, 5); KINDS = ('speeds',); LAG = 40.; NEAR = 12.


class Budget(_Budget):
    """Same limits, with a new ledger of 10 GPU hours for Parts A and B together."""

    def __init__(self, task, reserve=0.): super().__init__(task, reserve); self.c = dict(self.c, gpu_seconds=36000.); self.ledger = HERE/'gpu_ledger.jsonl'


class PhysicsPlates:
    """The 5 plates in volts, with the same noise and sensor differences as the artificial plates (Plates.record). Recordings that don't exist stay unavailable."""

    def __init__(self, like):
        sealed_ok(); self.like = like; D = Dataset(MANIFEST); S = {s['id'].split(':')[1]: s for q in ('train', 'test') for s in D.select(q)}; want = entries(saver_config(), CFG['setup']['plate_mm'][2]/1000)['wave_speeds']['modes']
        self.names = list(ORDER); self.ids = [S[n]['id'] for n in ORDER]; self.defects = []; self.options = []; self.raw = []; self.base = []; self.dev = like.dev
        for n in ORDER:
            s = S[n]; R = [r for r in s['records'] if r['valid']]; o = [int(np.flatnonzero((OPT.tx == r['tx']) & (OPT.rx == r['rx']) & (OPT.khz[OPT.freq]*1e3 == r['frequency_hz']))[0]) for r in R]; assert len(set(o)) == len(o)
            for m in ('S0', 'A0'):                              # the lookup's speeds must be the ones saved with this plate
                for k in KHZ: assert abs(s['wave_speeds']['modes'][m][str(k*1000)]['group_m_s']/want[m][str(k*1000)]['group_m_s']-1) < 1e-9
            self.options.append(o); self.defects.append(np.array([(*np.array(q['center_m'])*1e3, q['diameter_m']*1e3, q['depth_m']*1e3) for q in s['defects']]))
            for k, l in (('waveform', self.raw), ('baseline', self.base)): x = torch.zeros(280, T, device=self.dev); x[o] = torch.tensor(np.stack([np.asarray(D.read(r[k]), np.float64) for r in R]), dtype=torch.float32, device=self.dev); l.append(x)

    def __len__(self): return len(self.ids)

    def record(self, raw, base, option, gain, drift, level, gen):
        """raw, base, option [R...]; gain, drift [R, 8, 2]; level [R] -> with sensor strengths, small drift and noise."""
        L = self.like; r = torch.arange(len(option), device=self.dev); tx, rx = L.tx[option], L.rx[option]; g = (gain[r, tx, 0]*gain[r, rx, 1])[:, None]; h = (drift[r, tx, 0]*drift[r, rx, 1])[:, None]; n = L.noise((len(option), 2), gen)*(WORLD['noise']*level)[:, None, None]
        return g*raw+L.volts(n[:, 0], option), g*h*base+L.volts(n[:, 1], option)

    def fixed(self, i, draw):
        """All 280 options of one plate (missing ones: 0 and never used). draw None = without noise and sensor differences."""
        if draw is None: return self.raw[i], self.base[i]
        g = torch.Generator(self.dev).manual_seed(seed_of(SEED, 'physics recording', self.ids[i], draw)); w = WORLD; a = torch.randn(2, 8, 2, device=self.dev, generator=g); level = w['noise_range'][0]+(w['noise_range'][1]-w['noise_range'][0])*torch.rand(1, device=self.dev, generator=g); o = torch.arange(280, device=self.dev); e = lambda v: v[None].expand(280, -1, -1)
        return self.record(self.raw[i], self.base[i], o, e(1+a[0]*w['gain_sd']), e(1+a[1]*w['drift_sd']), level.expand(280), g)


def look(models, F, X, draws=DRAWS, counts=COUNTS, plates=None, keep=None, guard=None):
    """One row per plate, noise draw and number of recordings: all available ones, and random smaller sets (the same for every model)."""
    rows = []
    for i in range(len(X)) if plates is None else plates:
        J = Judge(X.defects[i]); S = SmoothTruth(CFG, X.defects[i], X.dev)
        for r in [None] if draws is None else range(draws):
            raw, base = X.fixed(i, r); jobs = [('all', X.options[i])]+[(str(n), np.random.default_rng(seed_of('physics subset', X.ids[i], n, r)).permutation(X.options[i])[:n].tolist()) for n in counts]; m = maps_for(models, F, raw, base, [s for _, s in jobs]); sm = S.score(S.sums_of_maps(m['probability'], m['loss']))
            for h, (n, s) in enumerate(jobs): q = J(m, h); rows.append(dict(plate=X.names[i], defects=len(X.defects[i]), count=n, recordings=len(s), draw=r, score=float(combine(CFG, np.array(q['errors']))), smooth=float(sm[h]), highest_probability=float(m['probability'][h].max()), **q, **details(J, m, h)))
            if keep is not None and r in (None, 0): keep[X.names[i]] = {k: v[0].half().cpu() for k, v in m.items()}
            if guard: guard.check()
    return rows


def brief(rows):
    out = {}
    for n in dict.fromkeys(r['plate'] for r in rows):
        for c in dict.fromkeys(r['count'] for r in rows):
            R = [r for r in rows if r['plate'] == n and r['count'] == c]; M = [d for r in R for d in r['matched']]; far = [float(np.hypot(d['found'][0]-d['true'][0], d['found'][1]-d['true'][1])) for d in M]; mean = lambda v: float(np.mean(v)) if len(v) else None
            each = {}
            for d in M: each.setdefault(f"{d['true'][0]:.0f},{d['true'][1]:.0f}", []).append(1)
            out.setdefault(n, {})[c] = dict(recordings=R[0]['recordings'], tries=len(R), score=mean([r['score'] for r in R]), smooth_score=mean([r['smooth'] for r in R]), found_share=len(M)/sum(r['defects'] for r in R), found_by_place={k: len(v)/len(R) for k, v in each.items()}, false_alarms=mean([r['facts'][2] for r in R]), dice=mean([1-r['errors'][1] for r in R]), centre_mm=mean(far), diameter_percent=mean([100*(d['found'][2]/d['true'][2]-1) for d in M]), depth_error_mm=mean([d['found'][3]-d['true'][3] for d in M]), all_targets_met=mean([float(r['met']) for r in R]))
    return out


def write_rows(name, rows): STORE.mkdir(parents=True, exist_ok=True); (STORE/f'{name}_rows.jsonl').write_text('\n'.join(json.dumps(clean(r)) for r in rows)+'\n')


def plan():
    f = HERE/'plan.json'
    if f.exists(): print('already written'); return
    save_json(f, dict(written=now(), kind='PHYSICS-SIMULATED PLATES. Demonstration: S1, S2 and S1S3 were already looked at in Test 4; one-defect and two-defects were used to adjust the artificial signal maker', versions=dict(old=models_used(), new=NEW), noise=f'same noise, sensor strengths and drift as the artificial plates; {DRAWS} draws; also once without noise', counts=['all available', *COUNTS], main='map score with all available recordings, average over the noise draws',
        echoes=f'echo of one defect = recording minus healthy recording; the second defect of two-defects = two-defects minus one-defect, the small one of S1S3 = S1S3 minus S1. The strength over time of all recordings of one frequency is shifted by the expected arrival (straight path sender - defect centre - receiver, known group speed, middle of the burst) and averaged. Timing error = highest point within {NEAR:g} us. Clear = higher than at 95% of random places on the plate. The same is done with artificial signals of the same defects.',
        practice=dict(SETTING, seeds=SEEDS, start='the frozen new version', groups=GROUPS, control='the same number of extra steps on artificial plates only', settings_from='Test 4 (chosen there without S plates); not tuned again, same for all three groups'),
        helps='practice helps on a group it did not see, if its main score there (average of the plates of the group) is higher than without practice for all 3 seeds, and on average also higher than after the same number of steps on artificial plates only')); print(f.read_text())


# ---------------------------------------------------------------- 1. without more training
def show():
    with Budget('A1 physics-simulated plates without training') as g:
        X = PhysicsPlates(Plates('validation')); out = dict(made=now(), kind='PHYSICS-SIMULATED PLATES, demonstration', versions={}); keep = {}; rows = []
        for name, group, change in (('old', models_used(), {}), ('new', NEW, {}), ('new, lining up switched off', NEW, dict(lined_up=False))):
            models, link, f, prov = load(group); F = Feed(link, **{**f, **change}); m = {}; a = look(models, F, X, guard=g, keep=m); b = look(models, F, X, None, (), guard=g); keep[name] = m; rows += [dict(r, version=name) for r in a+b]; first = {r['plate']: verdict(r) for r in a if r['count'] == 'all' and r['draw'] == 0}
            out['versions'][name] = dict(models=group, with_noise=brief(a), without_noise=brief(b), first_draw_all_recordings=first)
            if F.lined_up: e = {}; [(F.signals(raw[s], base[s], s), e.setdefault(X.names[i], []).append(100*float(F.slower[0]))) for i in range(len(X)) for r in range(DRAWS) for raw, base in [X.fixed(i, r)] for s in [torch.tensor(X.options[i], device='cuda')]]; out['versions'][name]['estimated_speed_change_percent_true_is_0'] = {k: [min(v), float(np.median(v)), max(v)] for k, v in e.items()}
            print('==', name); [print(p, c, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items()}) for w in ('with_noise', 'without_noise') for p, t in out['versions'][name][w].items() for c, q in t.items() if c == 'all']; print({p: [round(t[c]['score'], 2) for c in map(str, COUNTS)] for p, t in out['versions'][name]['with_noise'].items()}, out['versions'][name].get('estimated_speed_change_percent_true_is_0'), flush=True)
        models, link, _, _ = load(models_used()); guess = link.maps_of([[]], None, [[]], [True]); out['average_guess_score'] = {n: float(combine(CFG, np.array(Judge(d)(guess)['errors']))) for n, d in zip(X.names, X.defects)}; print('average guess', clean(out['average_guess_score']))
        save_torch(STORE/'show_maps.pt', keep); write_rows('show', rows); save_json(HERE/'show.json', clean(out))


# ---------------------------------------------------------------- 2. do echoes arrive when expected?
def echoes_of(X):
    """Every defect alone: (name, x, y, diameter, depth), option numbers, echo [R, T] in volts, without noise."""
    i = {n: k for k, n in enumerate(X.names)}; change = lambda n: X.raw[i[n]]-X.base[i[n]]; at = lambda n, k: tuple(X.defects[i[n]][k]); other = lambda n, m: next(k for k, d in enumerate(X.defects[i[n]]) if not any(np.allclose(d, q) for q in X.defects[i[m]])); same = lambda a, b: assert_same(X.options[i[a]], X.options[i[b]])
    out = [('one-defect', at('one-defect', 0), X.options[i['one-defect']], change('one-defect')), ('two-defects minus one-defect', at('two-defects', other('two-defects', 'one-defect')), same('two-defects', 'one-defect'), X.raw[i['two-defects']]-X.raw[i['one-defect']]), ('S1', at('S1', 0), X.options[i['S1']], change('S1')), ('S1S3 minus S1', at('S1S3', other('S1S3', 'S1')), same('S1S3', 'S1'), X.raw[i['S1S3']]-X.raw[i['S1']]), ('S2', at('S2', 0), X.options[i['S2']], change('S2'))]
    return [(n, d, o, y[o]) for n, d, o, y in out]


def assert_same(a, b):
    if sorted(a) != sorted(b): raise ValueError('the two plates have other recordings')
    return a


def echoes():
    e = entries(saver_config(), CFG['setup']['plate_mm'][2]/1000); v = {m: torch.tensor([e['wave_speeds']['modes'][m][str(k*1000)]['group_m_s'] for k in KHZ], dtype=torch.float64) for m in ('S0', 'A0')}; wait = torch.tensor([e['physics']['packet_delay_s'][str(k*1000)] for k in KHZ], dtype=torch.float64); S = torch.tensor(OPT.sensors, dtype=torch.float64); lag = torch.arange(-LAG, LAG+.1, .2, dtype=torch.float64); v, wait, S, lag = {m: x.cuda() for m, x in v.items()}, wait.cuda(), S.cuda(), lag.cuda(); inside = lag.abs() <= NEAR
    from .signals import Maker, load_fit
    with Budget('A2 echo times') as g:
        X = PhysicsPlates(Plates('validation')); E = echoes_of(X); M = Maker(load_fit()); out = dict(made=now(), kind='PHYSICS-SIMULATED PLATES, without noise', method=json.loads((HERE/'plan.json').read_text())['echoes'], defects={n: list(map(float, d)) for n, d, *_ in E}, results={}, curves={}); rng = np.random.default_rng(0); wrong = torch.tensor(rng.uniform(30, 470, (400, 2)), device='cuda'); torch.set_default_device('cuda')
        def arrival(o, places, mode): o = torch.tensor(o); f = torch.tensor(OPT.freq)[o]; p = places.reshape(-1, 2); far = (S[:, None]-p[None]).norm(dim=-1); return ((far[torch.tensor(OPT.tx)[o]]+far[torch.tensor(OPT.rx)[o]]).T/1e3/v[mode][f]+wait[f])*1e6       # [places, R] us
        def stack(env, t):
            """env [R, T], t [..., R] -> average strength against lag [..., L]; times outside the recording are left out."""
            q = (t[..., None]+lag)/(DT*1e6); ok = (q >= 0) & (q <= T-1); q = q.clamp(0, T-1.001); i = q.long(); w = q-i; r = torch.arange(len(env))[:, None].expand(q.shape); y = (env[r, i]*(1-w)+env[r, i+1]*w)*ok; return y, ok
        average = lambda y, ok: y.sum(-2)/ok.sum(-2).clamp_min(1)
        peak = lambda c: lag[inside][c[..., inside].argmax(-1)]
        for source in ('physics-simulated', 'artificial'):
            envs = [(n, torch.tensor(d[:2]), o, analytic(y if source == 'physics-simulated' else M.change([d])[torch.tensor(OPT.und[o], device='cuda')].float()).abs().double()) for n, d, o, y in E]
            envs = [(n, d, o, y/y.square().mean(1, keepdim=True).sqrt()) for n, d, o, y in envs]
            for part in ('all', '40 mm wide', '20 mm wide'):
                use = [q for q, (_, d, *_ ) in zip(envs, E) if part == 'all' or f'{d[2]:.0f} mm wide' == part]
                for k, khz in enumerate(KHZ):
                    for mode in ('S0', 'A0'):
                        Y, OK, C, N = [], [], 0., 0.
                        for _, d, o, y in use:
                            j = np.flatnonzero(OPT.freq[o] == k); oo = np.array(o)[j].tolist(); a, b = stack(y[j], arrival(oo, d, mode)[0]); Y.append(a); OK.append(b); a, b = stack(y[j], arrival(oo, wrong, mode)); C = C+a.sum(-2); N = N+b.sum(-2)
                        Y, OK = torch.cat(Y), torch.cat(OK); c = average(Y, OK); chance = (C/N.clamp_min(1))[:, inside].amax(-1); top = float(c[inside].max()); B = torch.tensor(rng.integers(0, len(Y), (500, len(Y)))); boot = peak(average(Y[B], OK[B])); t = float(peak(c)); out['results'].setdefault(source, {}).setdefault(part, {})[f'{mode} {khz} kHz'] = dict(recordings=len(Y), timing_error_us=t, low=float(boot.quantile(.025)), high=float(boot.quantile(.975)), at_window_end=bool(abs(t) >= NEAR-.3), strength=top, better_than_random_places=float((chance < top).double().mean()), clear=bool((chance < top).double().mean() >= .95 and abs(t) < NEAR-.3))
                        if part == 'all': out['curves'].setdefault(source, {})[f'{mode} {khz} kHz'] = c[::2].tolist()
            g.check()
        out['lags_us'] = lag[::2].tolist(); save_json(HERE/'echoes.json', clean(out))
        for s, q in out['results'].items():
            for part, r in q.items(): print('==', s, part); [print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in w.items()}) for k, w in r.items()]


def lone(apart=.6):
    """Second method, added after the planned one failed on ARTIFICIAL signals too (there the echo times are right by construction).

    Only recordings are used where no other wave is expected within `apart` x the burst length: one or two edge bounces of the same wave type, and S0 turning into A0
    or back at the defect. The echo's time is the highest point of the signal strength within 10 us of the expected time. Weak S0 bounces under an A0 echo are ignored."""
    e = entries(saver_config(), CFG['setup']['plate_mm'][2]/1000); v = {m: np.array([e['wave_speeds']['modes'][m][str(k*1000)]['group_m_s'] for k in KHZ])/1e3 for m in ('S0', 'A0')}; wait = 2.5e3/np.array(KHZ)     # mm/us, us
    from .signals import Maker, images, load_fit
    xy, bounce = images(2)
    with Budget('A2 echo times, lone echoes') as g:
        X = PhysicsPlates(Plates('validation')); M = Maker(load_fit()); rows = []; noise = WORLD['noise']*X.like.unit.cpu().numpy()
        for n, d, o, y in echoes_of(X):
            far = np.hypot(*(xy-np.array(d[:2])).transpose(2, 0, 1))                                  # [8, images] sensor (or its mirror image) to the defect
            for source, z in (('physics-simulated', y), ('artificial', M.change([d])[torch.tensor(OPT.und[o], device='cuda')].float())):
                env = analytic(z).abs().double().cpu().numpy()
                for r, q in enumerate(o):
                    k = OPT.freq[q]; A, B = far[OPT.tx[q]], far[OPT.rx[q]]; zero = int(np.flatnonzero(bounce == 0)[0]); path = (A[:, None]+B[None])[(bounce[:, None]+bounce[None] <= 2) & ~((bounce[:, None] == 0) & (bounce[None] == 0))]; a, b = A[zero], B[zero]
                    for m in ('S0', 'A0'):
                        t = (a+b)/v[m][k]+wait[k]; mixed = np.array([a/v['S0'][k]+b/v['A0'][k], a/v['A0'][k]+b/v['S0'][k]])+wait[k]; others = np.r_[path/v[m][k]+wait[k], mixed, *([(a+b)/v['A0'][k]+wait[k]] if m == 'S0' else [])]; gap = np.abs(others-t).min(); i = np.arange(max(0, int((t-10)*5)), min(T, int((t+10)*5)+1))
                        if t+10 > 400 or len(i) < 90: continue
                        j = i[env[r, i].argmax()]; rows.append(dict(source=source, defect=n, diameter=d[2], recording=OPT.name(q), khz=KHZ[k], mode=m, expected_us=t, gap_us=gap, alone=bool(gap >= apart*5e3/KHZ[k]), late_us=j/5-t, real_peak=bool(i[0] < j < i[-1]), over_noise=float(env[r, j]/noise[k])))
            g.check()
        out = dict(made=now(), kind='PHYSICS-SIMULATED PLATES, without noise', method=lone.__doc__, apart=apart, results={})
        for source in ('artificial', 'physics-simulated'):
            for m in ('S0', 'A0'):
                for k in (*KHZ, 'all'):
                    R = [r for r in rows if r['source'] == source and r['mode'] == m and r['alone'] and k in (r['khz'], 'all')]; P = [r['late_us'] for r in R if r['real_peak']]; w = np.quantile(P, [.25, .5, .75]) if P else [None]*3; out['results'].setdefault(source, {}).setdefault(m, {})[str(k)] = dict(lone_recordings=len(R), with_a_peak=len(P), late_us=w[1], middle_half=[w[0], w[2]], median_size_of_error_us=float(np.median(np.abs(P))) if P else None, strength_over_noise=float(np.median([r['over_noise'] for r in R])) if R else None, defects=len({r['defect'] for r in R}))
                    print(source, m, k, clean(out['results'][source][m][str(k)]))
        write_rows('lone_echoes', rows); save_json(HERE/'lone_echoes.json', clean(out))


def matched(step=.25, most=10., boots=200):
    """Third method: all recordings of one frequency are explained together as S0 echo + A0 echo, each with its edge bounces, using the wave speeds the lookup uses
    (signals.Maker). Every defect gets its own strength and phase per wave type. One time shift for all S0 parts and one for all A0 parts are changed until the most is
    explained. `shift_us` = later (+) or earlier (-) than in the artificial signals. `artificial_late_us` = how much later than the lookup's formula an echo peaks in the
    artificial signals themselves (sensor response and size of the defect); the AI learned that part. Their sum is the timing error against the formula."""
    from .signals import F as HZ, Maker, load_fit
    e = entries(saver_config(), CFG['setup']['plate_mm'][2]/1000); v = {m: [e['wave_speeds']['modes'][m][str(k*1000)]['group_m_s'] for k in KHZ] for m in ('S0', 'A0')}
    with Budget('A2 echo times, matched echoes') as g:
        X = PhysicsPlates(Plates('validation')); M = Maker(load_fit()); E = echoes_of(X); tau = torch.arange(-most, most+step/2, step, dtype=torch.float64, device='cuda'); n = len(tau); w = 2*torch.pi*torch.tensor(HZ, dtype=torch.float64, device='cuda'); turns = torch.polar(torch.ones((), dtype=torch.float64, device='cuda'), -w[None]*tau[:, None]*1e-6); basis = []; alone = {}
        for name, d, o, y in E:
            parts = M.scatter([d]); u = torch.tensor(OPT.und[o], device='cuda'); q = {}
            for m in ('S0', 'A0'):
                full = M.field({m: parts[m], ({'S0': 'A0', 'A0': 'S0'}[m]): 0.}, M.fit, True); q[m] = torch.stack([torch.stack([M.time(full*t*h)[u] for h in (1, -1j)]) for t in turns])        # [shift, 2, R, T]
                one = analytic(M.time(M.field({m: parts[m][:1], ({'S0': 'A0', 'A0': 'S0'}[m]): 0.}, M.fit, True))[u].float()).abs(); far = np.hypot(*(OPT.sensors-np.array(d[:2])).T); k = OPT.freq[o]; t = (far[OPT.tx[o]]+far[OPT.rx[o]])/np.array(v[m])[k]*1e3+2.5e3/np.array(KHZ)[k]; peak = one.argmax(1).cpu().numpy()*DT*1e6
                for a, b, z in zip(k, t, peak): alone.setdefault((m, int(a)), []).append(float(z-b)) if 0 < b < 390 else None
            basis.append(q); g.check()
        def solve(signals, k, use, boot=0):
            """Best shifts [S0, A0], explained share there and without shifts, and a bootstrap range over recordings."""
            G, B, C = [], [], []
            for i in use:
                j = torch.tensor(np.flatnonzero(OPT.freq[E[i][2]] == k), device='cuda'); y = signals[i][j].double(); s = y.square().mean(1, keepdim=True).sqrt(); y = y/s; A = torch.cat([basis[i][m][:, :, j]/s for m in ('S0', 'A0')]).flatten(0, 1); G.append(torch.einsum('art,brt->rab', A, A)); B.append(torch.einsum('art,rt->ra', A, y)); C.append(y.square().sum(1))
            at = torch.cartesian_prod(torch.arange(n, device='cuda'), torch.arange(n, device='cuda')); col = torch.stack([2*at[:, 0], 2*at[:, 0]+1, 2*n+2*at[:, 1], 2*n+2*at[:, 1]+1], 1); ii, jj = col[:, :, None].expand(-1, 4, 4), col[:, None].expand(-1, 4, 4)
            def share(weights):
                top, all_ = 0., 0.
                for Gi, Bi, Ci, wi in zip(G, B, C, weights): H = torch.einsum('r,rab->ab', wi, Gi); b = (wi@Bi)[col]; K = H[ii, jj]; K = K+1e-9*K.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]*torch.eye(4, dtype=K.dtype, device='cuda'); top = top+(b*torch.linalg.solve(K, b)).sum(1); all_ = all_+wi@Ci
                return top/all_
            f = share([torch.ones(len(c), dtype=torch.float64, device='cuda') for c in C]); i = int(f.argmax()); zero = int(((tau[at]).abs().sum(1)).argmin()); P = []
            for r in range(boot): z = np.random.default_rng([k, r]); P.append(tau[at[int(share([torch.tensor(np.bincount(z.integers(0, len(c), len(c)), minlength=len(c)), dtype=torch.float64, device='cuda') for c in C]).argmax())]].tolist())
            return tau[at[i]].tolist(), float(f[i]), float(f[zero]), (np.quantile(P, [.025, .975], axis=0).T.tolist() if P else None), at[i], f
        real = [y for *_, y in E]; out = dict(made=now(), kind='PHYSICS-SIMULATED PLATES, without noise', method=matched.__doc__, results={}, check={}); every = range(5); rng = np.random.default_rng(1)
        for k, khz in enumerate(KHZ):
            best, a, b, ci, ij, _ = solve(real, k, every, boots); r = {}
            for h, m in enumerate(('S0', 'A0')): r[m] = dict(shift_us=best[h], low=ci[h][0], high=ci[h][1], artificial_late_us=float(np.median(alone[m, k])), timing_error_us=best[h]+float(np.median(alone[m, k])))
            for part, use in (('one-defect and two-defects (used to adjust the signal maker)', (0, 1)), ('S1, S1S3 and S2 (never used)', (2, 3, 4))): t = solve(real, k, use); r[part] = dict(S0=t[0][0], A0=t[0][1], explained=t[1])
            out['results'][f'{khz} kHz'] = dict(r, recordings=sum(int((OPT.freq[q[2]] == k).sum()) for q in E), explained=a, explained_without_shift=b); print(khz, clean(out['results'][f'{khz} kHz']), flush=True)
            # Check: artificial echoes with known shifts, plus everything the fit could not explain in the physics-simulated signals.
            tests = []
            for c in range(6):
                want = rng.integers(8, n-8, 2); fake = []
                for i in every:
                    j = torch.tensor(np.flatnonzero(OPT.freq[E[i][2]] == k), device='cuda'); y = real[i][j].double(); s = y.square().mean(1, keepdim=True).sqrt(); A = lambda p: torch.cat([basis[i]['S0'][p[0]][:, j], basis[i]['A0'][p[1]][:, j]])/s; Z = A([int(q) for q in ij]); x = torch.linalg.lstsq(Z.flatten(1).T, (y/s).flatten()[:, None]).solution[:, 0]; left = y/s-torch.einsum('a,art->rt', x, Z); full = real[i].clone().double(); full[j] = (left+torch.einsum('a,art->rt', x, A(want)))*s; fake.append(full)
                got = solve(fake, k, every)[0]; tests.append(dict(hidden_us=tau[torch.tensor(want, device='cuda')].tolist(), found_us=got))
            out['check'][f'{khz} kHz'] = tests; q = np.array([[t['found_us'][h]-t['hidden_us'][h] for h in (0, 1)] for t in tests]); print('   check, largest error S0, A0:', np.abs(q).max(0), 'middle', np.median(np.abs(q), 0), flush=True); g.check()
        save_json(HERE/'matched_echoes.json', clean(out))


# ---------------------------------------------------------------- 3. a little practice
class Practice:
    """Batches of physics-simulated practice plates: fresh noise, sensor strengths and drift, random recordings, the 8 symmetries of the plate, sometimes no healthy recording."""

    def __init__(self, X, feed, names): self.X, self.feed = X, feed; self.who = [X.names.index(n) for n in names]; self.truth = {i: truth_maps(X.defects[i]) for i in self.who}

    def __call__(self, rng, gen):
        X, F, d, b = self.X, self.feed, self.X.dev, SETTING['batch']; most = max(len(X.options[i]) for i in self.who); m = min(int(np.exp(rng.uniform(0, np.log(70.4)))), most); ok = [i for i in self.who if len(X.options[i]) >= m]; w = [ok[j] for j in rng.integers(0, len(ok), b)]; k, flip, perm = SYMMETRY[rng.integers(8)]; src = np.stack([rng.permutation(X.options[i])[:m] for i in w])
        s = torch.tensor(src, device=d); at = lambda l: torch.stack([l[i][q] for i, q in zip(w, s)]).flatten(0, 1); z = torch.randn(2, b, 8, 2, device=d, generator=gen); lev = WORLD['noise_range'][0]+(WORLD['noise_range'][1]-WORLD['noise_range'][0])*torch.rand(b, device=d, generator=gen); r = lambda v: v.repeat_interleave(m, 0)
        raw, base = X.record(at(X.raw), at(X.base), s.flatten(), r(1+z[0]*WORLD['gain_sd']), r(1+z[1]*WORLD['drift_sd']), r(lev), gen); new = torch.tensor(np.asarray(perm)[src], device=d); x, _ = F.signals(raw, base, new.flatten(), b, torch.zeros(b, device=d)); x = x.reshape(b, m, 2, T); has = torch.rand(b, device=d, generator=gen) >= TRAIN['hide_healthy']; x[:, :, 1] *= has[:, None, None]; mask = torch.ones(b, m, dtype=torch.bool, device=d)
        obs = dict(signals=x, context=F.link.ctx[has.long()[:, None], new], observed=mask, thickness_mm=torch.full((b,), 3.175, device=d)); obs.update(F.observe(x, None, new, mask, has, F.slower)); return obs, turn(torch.stack([self.truth[i] for i in w]), k, flip)


def runs(): return [(f'practised_without_{"_".join(GROUPS[q])}_s{s}'.replace('-', '_'), q, s) for q in GROUPS for s in SEEDS]+[(f'artificial_only_s{s}', None, s) for s in SEEDS]


def practice():
    with Budget('A3 practice') as g:
        if not (HERE/'plan.json').exists(): raise SystemExit('write the plan first')
        P, V = Plates('train'), Plates('validation'); X = PhysicsPlates(V); truths = torch.stack([truth_maps(d) for d in P.defects]); slower = speeds_of('train'); off = imperfect.load('train', KINDS); c = {**TRAIN, 'speed_share': .5, 'imperfect': list(KINDS), 'imperfect_share': .5, **{k: SETTING[k] for k in ('lr', 'steps', 'warmup')}}
        def test(models, F): return look(models, F, X, guard=g), table(judge(models, F, V, (10, 35), ('all',), guard=g))
        for name, out_group, seed in [('new version without practice', None, None), *runs()]:
            f = STORE/f'{name}.json'
            if f.exists(): continue
            models, link, fd, prov = load(NEW); F = Feed(link, **fd); net = models[0]; t0 = time.time(); losses = []
            if seed is not None:
                net.requires_grad_(True); names = [n for q, v in GROUPS.items() if q != out_group for n in v] if out_group else []; torch.manual_seed(seed_of('practice', seed)); rng = np.random.default_rng(seed_of('practice batches', seed)); gen = torch.Generator('cuda').manual_seed(seed_of('practice noise', seed)); A = SpeedBatches(P, F, c, truths, slower, off); H = Practice(X, F, names) if names else None; opt, sched = optimizer_for(net, c); give_back_memory()
                for step in range(c['steps']):
                    net.train(); real = H is not None and rng.random() < SETTING['physics']; obs, maps = H(rng, gen) if real else A(rng, gen)[:2]; L, _ = loss_of(net, obs, maps); opt.zero_grad(set_to_none=True); L.backward(); norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                    if not torch.isfinite(norm): raise ArithmeticError(f'{name} broke at step {step}')
                    opt.step(); sched.step()
                    if step % 10 == 0: g.check()
                    if step % 100 == 0 or step == c['steps']-1: losses.append((step, bool(real), float(L)))
                net.eval(); net.requires_grad_(False); del opt, sched, A, H; save_torch(STORE/f'models/{name}.pt', dict(model={k: v.cpu() for k, v in net.state_dict().items()}, model_config=vars(net.config), scale=json.dumps(link_scale()), start={k: v.cpu() for k, v in link.start.items()}, provenance=json.dumps(dict(name=name, feed=fd, started_from=NEW[0], practised_on=names, held_out=GROUPS.get(out_group), seed=seed, setting=SETTING, training_groups=prov[0]['training_groups']+names, validation_groups=prov[0]['validation_groups']), default=plain)))
            keep = {}; rows, art = test(models, F); [look(models, F, X, 1, (), keep=keep)]; save_torch(STORE/f'maps/{name}.pt', keep); save_json(f, clean(dict(name=name, held_out=out_group, seed=seed, seconds=time.time()-t0, losses=losses, artificial_validation=art, rows=rows))); b = brief(rows); print(f'{name} | {time.time()-t0:.0f} s | score, all recordings:', {n: round(b[n]['all']['score'], 3) for n in ORDER}, '| found:', {n: round(b[n]['all']['found_share'], 2) for n in ORDER}, '| artificial validation', [round(r['score'], 3) for r in art], flush=True)
            del models, link, F, net; gc.collect(); torch.cuda.empty_cache()


def link_scale(): return json.loads((RESULTS/'signal_scales.json').read_text())


def summary():
    R = {n: json.loads((STORE/f'{n}.json').read_text()) for n in ['new version without practice', *[r[0] for r in runs()]]}; write_rows('practice', [dict(r, version=n, held_out=z['held_out'], seed=z['seed']) for n, z in R.items() for r in z['rows']]); B = {n: brief(z['rows']) for n, z in R.items()}; base = B['new version without practice']; art = [n for n, q, s in runs() if q is None]; out = dict(made=now(), kind='PHYSICS-SIMULATED PLATES, demonstration', setting=SETTING, rule=json.loads((HERE/'plan.json').read_text())['helps'], groups={}, plates_seen_in_practice={}, artificial_validation_score={n: [r['score'] for r in z['artificial_validation']] for n, z in R.items()}, seconds={n: z['seconds'] for n, z in R.items()}, losses={n: z['losses'] for n, z in R.items()})
    pick = lambda n, plates, c, k: float(np.mean([v for v in [B[n][p][c][k] for p in plates] if v is not None])) if any(B[n][p][c][k] is not None for p in plates) else None
    for q, plates in GROUPS.items():
        mine = [n for n, h, s in runs() if h == q]; seen = [n for n, h, s in runs() if h is not None and h != q]; t = {}
        for c in ('all', *map(str, COUNTS)): t[c] = {k: dict(without=pick('new version without practice', plates, c, k), practised=[pick(n, plates, c, k) for n in mine], artificial_only=[pick(n, plates, c, k) for n in art]) for k in ('score', 'smooth_score', 'found_share', 'false_alarms', 'dice', 'centre_mm', 'all_targets_met')}
        m = t['all']['score']; out['groups'][q] = dict(held_out_plates=plates, by_recordings=t, helps=bool(all(v > m['without'] for v in m['practised']) and np.mean(m['practised']) > np.mean(m['artificial_only'])), each_plate={p: {n: B[n][p]['all'] for n in ('new version without practice', *mine, *art)} for p in plates}); out['plates_seen_in_practice'][q] = {k: [pick(n, plates, 'all', k) for n in seen] for k in ('score', 'found_share', 'all_targets_met')}
        print('==', q, '| helps:', out['groups'][q]['helps']); [print('  ', c, k, clean(t[c][k])) for c in t for k in ('score', 'found_share')]; print('   when it was practised on:', clean(out['plates_seen_in_practice'][q]))
    print(clean(out['artificial_validation_score'])); save_json(HERE/'practice.json', clean(out))


def tables():
    """Small per-plate result files for Git: averages over the noise draws or repeats."""
    import csv
    from .improve import HERE as IMPROVE, STORE as IMPROVED
    def write(path, rows, keys):
        by = {}; [by.setdefault(tuple(r.get(k) for k in keys), []).append(r) for r in rows]; mean = lambda v: round(float(np.mean(v)), 4) if len(v) else ''
        with path.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n'); w.writerow([*keys, 'defects', 'tries', 'score', 'found', 'false_alarms', 'dice', 'centre_error_mm', 'diameter_error_percent', 'depth_error_mm', 'all_targets_met'])
            for k, R in by.items(): M = [d for r in R for d in r['matched']]; n = R[0]['defects']; w.writerow([*['' if x is None else x for x in k], n, len(R), mean([r['score'] if 'score' in r else combine(CFG, np.array(r['errors'], float)) for r in R]) if n else '', mean([len(r['matched'])/n for r in R]) if n else '', mean([r['facts'][2] for r in R]), mean([1-r['errors'][1] for r in R]) if n else '', mean([np.hypot(d['found'][0]-d['true'][0], d['found'][1]-d['true'][1]) for d in M]), mean([100*abs(d['found'][2]/d['true'][2]-1) for d in M]), mean([abs(d['found'][3]-d['true'][3]) for d in M]), mean([float(r['met']) for r in R])])
        print(path.name, len(by), 'rows', path.stat().st_size//1024, 'KB')
    get = lambda f: [json.loads(l) for l in f.read_text().splitlines()]
    write(HERE/'without_training_per_plate.csv', [dict(r, noise='no' if r['draw'] is None else 'yes') for r in get(STORE/'show_rows.jsonl')], ('version', 'plate', 'count', 'noise')); write(HERE/'practice_per_plate.csv', get(STORE/'practice_rows.jsonl'), ('version', 'held_out', 'plate', 'count'))
    write(IMPROVE/'final_per_plate.csv', [dict(r, version=v, case=r.get('case', 'normal')) for v, f in (('current (3 models)', 'current_(3_models)'), ('current (1 model)', 'current_(1_model)'), ('new', 'new')) for r in get(IMPROVED/f'final_rows_{f}.jsonl') if r['count'] in (10, 35, 70)], ('version', 'plate', 'case', 'senders', 'count'))


# ---------------------------------------------------------------- plots
def plots():
    from . import plots as q
    p, BLUE, ORANGE, AQUA, SOFT = q.p, q.BLUE, q.ORANGE, q.AQUA, q.SOFT; J = lambda n: json.loads((HERE/f'{n}.json').read_text()); K = torch.load(STORE/'show_maps.pt', weights_only=True); D = {n: v for n, v in zip(ORDER, PhysicsPlates(Plates('validation', 'cpu')).defects)}
    held = {n: torch.load(STORE/f'maps/{r}.pt', weights_only=True)[n]['loss'].float() for r, g, s in runs() if g and s == 0 for n in GROUPS[g]}
    q.maps('physics_maps', [(n, D[n], [('old version', K['old'][n]['loss'].float()), ('new version', K['new'][n]['loss'].float()), ('new, after practice', held[n])]) for n in ORDER], 'Physics-simulated plates, all available recordings, first noise draw. Practice: on the other groups of plates. Orange circles: true defects. Demonstration, not a clean final test.')
    E = J('echoes'); f, ax = p.subplots(2, 5, figsize=(12.5, 4.6), sharex=True, sharey='row')
    for r, m in enumerate(('S0', 'A0')):
        for c, k in enumerate(KHZ):
            a = ax[r, c]; a.axvline(0, color=SOFT, lw=1, ls='--')
            for s, col in (('artificial', ORANGE), ('physics-simulated', BLUE)): a.plot(E['lags_us'], E['curves'][s][f'{m} {k} kHz'], color=col, lw=2, label=s)
            a.set_title(f'{m}, {k} kHz', loc='left')
            if r: a.set_xlabel('Later than expected (µs)')
    ax[0, 0].set_ylabel('Average strength'); ax[1, 0].set_ylabel('Average strength'); f.legend(*ax[0, 0].get_legend_handles_labels(), loc='lower right', ncol=2, frameon=False); q.done(f, 'physics_echoes', "The same 5 defects in both. Dashed line: when the lookup expects the echo.", (0, .05, 1, 1))
    S = J('practice')['groups']; f, ax = p.subplots(1, 3, figsize=(9.6, 2.7), sharey=True)
    for a, (g, z) in zip(ax, S.items()):
        t = z['by_recordings']['all']['score']
        for y, (v, col) in enumerate((([t['without']], SOFT), (t['artificial_only'], ORANGE), (t['practised'], BLUE))): a.plot(v, [y]*len(v), 'o', color=col, ms=8, mec='white', mew=1.2, clip_on=False); a.plot([np.mean(v)]*2, [y-.28, y+.28], color=col, lw=2)
        a.set_title(f'Held out: {g}', loc='left'); a.set_xlim(0, 1); a.set_xlabel('Map score'); a.grid(axis='y', visible=False); a.set_ylim(2.5, -.5)
    ax[0].set_yticks(range(3), ['no practice', 'artificial plates only', 'other physics-simulated plates']); q.done(f, 'physics_practice', 'All available recordings. Dots: 3 seeds. Lines: average.', (0, .06, 1, 1))


if __name__ == '__main__': main({'plan': plan, 'show': show, 'echoes': echoes, 'lone': lone, 'matched': matched, 'practice': practice, 'summary': summary, 'tables': tables, 'plots': plots}[sys.argv[1]])
