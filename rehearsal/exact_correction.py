"""Does the correction of PZT positions help, when the position errors are calculated exactly? PHYSICS-SIMULATED plates, nothing is trained.

  python -B -m rehearsal.exact_correction [tuning]          tuning: other random numbers, for finding mistakes; the result file is written without it
  python -B -m rehearsal.exact_correction direct            the same corrections on PZTs that were really moved in a direct simulation (added after the test; only an extra check)

Two plates: the healthy scan comes from one, the scan with the hole from the other. Each has its own exact position errors (up to 0.1 mm in x and in y) and its own random glue (10-60 um).
Compared: a) no correction of positions, b) from the signals only, c) from measured positions only, d) from both. Measured positions of both plates are wrong by 0.02 or 0.05 mm (standard deviation in x and y).
Strength, delay, glue and wave speed are estimated in all of them. The true positions are only used afterwards, to check.

LIMITS, written down and committed before the first result:
  1. position change that is left: at most HALF of a) (median). This is the change of the clean healthy signals that comes from the true position difference, minus the change that the estimated difference gives.
  2. hole signal that is changed by the whole correction: at most 5% (median). The same scan is corrected twice, with and without the hole; the two corrected healthy scans should be the same.
  b) must hold both limits, over all scans with 35 recordings, in both conditions: "errors and glue" (plus normal noise) and "everything" (also all other differences between plates, temperature, trigger).
  If it doesn't, the correction from the signals is switched off. c) and d) are judged in the same way. Results per kind of hole and for 10 and 280 recordings are only reported.
  Also reported: everything that is left of the healthy signal, because errors in glue and position can cancel or add.

No validation or test plate is used. F...: training plates of the simulator's own split. A..., T5, B: plates the simulator session made for its own checks, not in the split of the 510 plates; B is there because no
simulated training plate with a single 40 x 2.0 mm hole is on this computer. Their hole signals have 30 um glue. S1S3_copy2 and Z have glue parts, so there the hole signal has the random glue as well."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from reconstruction_ai.large import glue, store
from reconstruction_ai.large.calculated import Calculated, world as calculated
from reconstruction_ai.large.core import Guard, KHZ, OPT, T, WHERE, load_settings, save_json, seed_of
from reconstruction_ai.large.examples import Effects
from reconstruction_ai.large.sensors import Sensors

from .common import RESULTS, main

SIM = Path(__file__).resolve().parents[2]/'dataset-scattering-tables/outputs/dsm'; SAMPLE = Path('E:/TRAXIS Project Outputs/dataset-510-package'); HEALTHY = SAMPLE/'shared/healthy_response.npz'
PLATES = {'20x0.75': [SAMPLE/'reference/F008.npz', SIM/'dataset/pilot/A1.npz'], '30x1.5': [SAMPLE/'reference/F022.npz', SIM/'dataset/pilot/A2.npz'], '40x2.0': [SIM/'dataset/label_test/B.npz'],
          'two holes': [SAMPLE/'reference/F384.npz', SAMPLE/'reference/F292.npz', SAMPLE/'reference/F296.npz', SIM/'dataset/pilot/T5.npz'], 'hole signal with its own glue': [SIM/'glue/tooltest/Z.npz', SIM/'glue/tooltest/S1S3_copy2.npz']}
SCANS = 24; COUNTS = (35, 10, 280); CONDITIONS = ('errors and glue', 'everything'); LIMITS = dict(position_left=.5, hole_changed=.05); d0 = 'cuda'
METHODS = {'a) no correction of positions': ('off', None), 'b) signals only': ('signals', None), 'c) measured, 0.02 mm': ('off', .02), 'c) measured, 0.05 mm': ('off', .05), 'd) both, 0.02 mm': ('signals', .02), 'd) both, 0.05 mm': ('signals', .05)}
OLD = 'earlier correction (shifts the direct waves)'
QUIET = {'glue.on': False, 'C.all_real_plates.scope_bits': 0}          # for the other effects only; glue and positions are made here


def hole_signal(path):
    """Defect part [280, samples] volts of a simulator plate. Only plates that may be used."""
    with np.load(path, allow_pickle=False) as z:
        m = json.loads(str(z['meta'])); y = z['y']
        if m.get('split') not in (None, 'train'): raise SystemExit(f'{path.stem} is a {m["split"]} plate')
        q = [int(np.flatnonzero(np.isclose(z['burst_hz'], k*1e3))[0]) for k in KHZ]; o = [WHERE[int(i[1:])-1, int(j[1:])-1, k] for i, j in zip(z['transmitter'], z['receiver']) for k in KHZ]; out = np.zeros((280, store.LONG)); out[o] = store.resample(y[:, q].reshape(-1, y.shape[2]).astype(float), z['t'], store.LONG); return out


class World:
    def __init__(self):
        self.o = torch.arange(280, device=d0); v = store.wave_speeds(); self.group, self.phase = (torch.tensor(v[k], dtype=torch.float32, device=d0)[None] for k in ('group', 'phase')); h = store.healthy_from_file(HEALTHY, store.LONG); self.unit = torch.tensor(np.sqrt((h[:, :T]**2).reshape(56, 5, T).mean((0, 2))), dtype=torch.float32, device=d0); s = load_settings(**QUIET); self.fx = Effects(s, self.unit); self.u = self.unit[self.fx.freq][:, None]
        both = PLATES['hole signal with its own glue']; self.G = glue.Glue([glue.read_healthy(HEALTHY)], len(both), store.LONG, self.unit); self.slot = {}
        for i, p in enumerate(both):
            with np.load(p, allow_pickle=False) as z: self.G.put(i, glue.read_parts(p.parent/f'parts/{p.stem}.parts.npz', store.sha(p), *(z[k] for k in ('response', 'response_direct', 'response_drive')))); self.slot[p] = i
        self.D = {p: torch.tensor(hole_signal(p), dtype=torch.float32, device=d0)/self.u for k, v in PLATES.items() for p in v}; self.correct = {}
        for how in ('off', 'signals'):
            for sd in (.02, .05): self.correct[how, sd] = Calculated(load_settings(**{'other_plate.position': how, 'other_plate.measured_error_mm': sd}), d0)
        self.old = Sensors(load_settings(), d0)

    def healthy(self, um, mm):
        """Clean healthy recordings [280, samples], also for differences that are larger than the tool's limit (a bad estimate must be allowed to be bad)."""
        G, E, z = self.G, self.G.moves, 0*self.o; i, a, b = G.pair, G.tx, G.rx; f = G.T.send(um)[z, a]*G.T.receive(um)[z, b]; return G.bursts(G.H[0, i]+((f-1)*E.X[i]+f*(E.moved_receiver(i, mm[z, b])+E.moved_receiver(E.back[i], mm[z, a]))).sum(1), self.o)

    def scan(self, path, condition, seed):
        """One scan: noisy recordings with and without the hole (the same noise), the healthy scan of the other plate, and the clean signals for checking."""
        o, z = self.o, 0*self.o; g = lambda: torch.Generator(d0).manual_seed(seed); r = np.random.default_rng(seed); um = torch.tensor(r.uniform(10, 60, (2, 1, 8)), dtype=torch.float32, device=d0); mm = torch.tensor(r.uniform(-.1, .1, (2, 1, 8, 2)), dtype=torch.float32, device=d0); full = condition == 'everything'
        plate = SimpleNamespace(glue=None, group=self.group, phase=self.phase, spots=torch.full((1, 1, 2), torch.nan, device=d0)); gen = g(); x = self.fx.draw(plate, z[:1], gen, torch.full((1,), full, device=d0), full); x['new'], x['old'] = (dict(q, position=0*q['position']) for q in (x['new'], x['old']))
        H, *_ = self.G.signals(None, z, z, o, um[0], um[0], (mm[0], mm[0])); before, *_ = self.G.signals(None, z, z, o, um[1], um[1], (mm[1], mm[1])); D = self.G.signals(z+self.slot[path], z, z, o, um[0], um[1])[1] if path in self.slot else self.D[path]; state = gen.get_state(); out = []
        for noise, hole in ((1, 1), (1, 0), (0, 1), (0, 0)):
            gen.set_state(state); keep = x['level']; y = dict(x, level=keep*noise); raw, base = self.fx.record(H, D*hole, before, o, z, y, gen); out.append((raw, base))
        old = x['old']['stretch'][:, None, None]; w = SimpleNamespace(raw=out[0][0], none=out[1][0], base=out[0][1], h=out[3][0], b=out[3][1], D=out[2][0]-out[3][0], um=um, mm=mm, group=self.group/(1+old), phase=self.phase/(1+old), order=torch.tensor(r.permutation(280), device=d0), ruler=torch.tensor(r.standard_normal((2, 1, 8, 2)), dtype=torch.float32, device=d0)); w.true = self.healthy(um[0], mm[0]); w.change = (w.true-self.healthy(um[0], mm[1])); return w

    def correction(self, w, q, method, sd):
        """-> what is left of the position change, share of the hole signal that is changed and lost, what is left of the healthy signal, error of the estimated differences (mm)."""
        C = self.old if method == 'old' else self.correct[method, sd or .05]; one = torch.ones(1, len(q), dtype=torch.bool, device=d0); xy = torch.tensor(OPT.sensors, dtype=torch.float32, device=d0)[None]; places = None if sd is None else [xy+w.mm[k]+sd*w.ruler[k] for k in (0, 1)]; u = self.u[q]; n = lambda y: float(y.norm()); line = [C.estimate(y[q][None], w.base[q][None], q[None], one, w.group, w.phase, None, places) for y in (w.raw, w.none)]; b = [C(w.h[q], w.b[q], q, 0*q, k, w.group, w.phase)/u for k in line]; D = w.D[q]/u; e = b[0]-b[1]
        place = line[0]['place'].reshape(1, 8, 2); true = w.mm[0]-w.mm[1]; left = w.true-self.healthy(w.um[0], w.mm[1]+place); by_place = self.healthy(w.um[0], w.mm[1]+place)-self.healthy(w.um[0], w.mm[1]+line[1]['place'].reshape(1, 8, 2))
        return dict(position_left=n(left[q])/n(w.change[q]), hole_changed=n(e)/n(D), hole_lost=float((e*D).sum()/D.square().sum()), hole_changed_by_the_position_part=n(by_place[q])/n(D), healthy_left=n(w.h[q]/u-b[0])/n(w.h[q]/u), healthy_left_against_hole=n(w.h[q]/u-b[0])/n(D), error_mm=float((place-true).square().mean().sqrt()), difference_mm=float(true.square().mean().sqrt()), position_change_against_healthy=n(w.change[q])/n(w.true[q]), position_change_against_hole=n(w.change[q])/n(D), subtracted_only=n((w.h[q]-w.b[q])/u)/n(w.h[q]/u))


def smallest(W):
    """How much of the hole signal looks exactly like moved PZTs? The share of it that can be written as a mix of the 16 calculated position changes (and of the 16 glue changes as well), over whole recordings
    without noise. An estimate from the signals can't tell this share from real position errors; only knowing beforehand that the errors are small keeps it below this."""
    C = W.correct['signals', .05]; r = np.random.default_rng(1); out = []; A = calculated(d0)[1][..., :T]; o = W.o; full = torch.zeros(280, 32, T, device=d0)
    for k in (0, 1): full[o, 2*C.tx+k] += A[:, k]; full[o, 2*C.rx+k] += A[:, 2+k]; full[o, 16+2*C.tx+k] += A[:, 4+k]; full[o, 16+2*C.rx+k] += A[:, 6+k]
    for c in COUNTS:
        for name, n in (('positions', 16), ('positions and glue', 32)):
            v = []
            for k in range(12):
                q = torch.tensor(r.permutation(280)[:c], device=d0); X = (full[q, :n]/W.u[q][:, None]).transpose(1, 2).reshape(-1, n).double(); Y = torch.stack([(D[q, :T]).flatten() for D in W.D.values()], 1).double(); th = torch.linalg.pinv(X.T@X, rtol=1e-10, hermitian=True)@(X.T@Y); v += ((X@th).norm(dim=0)/Y.norm(dim=0)).tolist()
            out.append(dict(recordings=c, unknown=name, share_of_the_hole_signal=float(np.median(v)))); print(out[-1], flush=True)
    return out


def run(kind='test'):
    names = {**METHODS, OLD: ('old', None)}; rows = []
    with Guard(load_settings(), 'correction with exact position errors') as g, torch.no_grad():
        W = World(); W.G.signals(None, 0*W.o, 0*W.o, W.o, *torch.full((2, 1, 8), 30., device=d0), (torch.zeros(1, 8, 2, device=d0),)*2); least = smallest(W); g.check()
        for condition in CONDITIONS:
            for hole, plates in PLATES.items():
                for k in range(SCANS if kind == 'test' else 6):
                    p = plates[k % len(plates)]; w = W.scan(p, condition, seed_of('exact correction', kind, condition, hole, k))
                    for c in COUNTS if k < SCANS//3 else COUNTS[:1]: rows += [dict(condition=condition, hole=hole, plate=p.stem, scan=k, recordings=c, method=m, **W.correction(w, w.order[:c], *how)) for m, how in names.items()]
                g.check()
    facts = [k for k in rows[0] if isinstance(rows[0][k], float)]; table = []
    for condition in CONDITIONS:
        for c in COUNTS:
            for hole in ('all', *PLATES):
                for m in names:
                    R = [r for r in rows if (r['condition'], r['recordings'], r['method']) == (condition, c, m) and hole in ('all', r['hole'])]; v = {k: float(np.median([r[k] for r in R])) for k in facts}; table.append(dict(condition=condition, recordings=c, hole=hole, method=m, scans=len(R), **v, worst_tenth={k: float(np.quantile([r[k] for r in R], .9)) for k in ('position_left', 'hole_changed', 'healthy_left')}, holds=all(v[k] <= x for k, x in LIMITS.items())))
    good = {m: all(t['holds'] for t in table if (t['recordings'], t['hole'], t['method']) == (35, 'all', m)) for m in names}
    for t in table:
        if t['recordings'] == 35 or t['hole'] == 'all': print(f"{t['condition']:16s}{t['recordings']:4d} {t['hole']:30s}{t['method']:46s}position left {t['position_left']:5.0%}  hole changed {t['hole_changed']:6.1%} (position part {t['hole_changed_by_the_position_part']:6.1%}), lost {t['hole_lost']:6.1%}  healthy left {t['healthy_left']:5.1%} of {t['subtracted_only']:5.1%}  error {t['error_mm']:.3f} mm")
    print(json.dumps(good, indent=1)); out = dict(about=__doc__, kind='PHYSICS-SIMULATED', limits=LIMITS, holds_the_limits=good, table=table, smallest_change_of_the_hole_signal=least, scans=rows)
    if kind == 'test': save_json(RESULTS/'exact_correction.json', out)


def direct():
    """In the test above the same formulas make the position errors and take them out. Here the simulator session moved the PZTs in the simulation itself: healthy plate, P1 sends, P2-P8 moved, no noise, 30 um glue.
    Used are the receivers that moved at most 0.3 mm. One sender and 25 recordings are few for an estimate."""
    from .moved_pzts import bursts
    path = SIM/'night/moved_pzt_signals.npz'; z = np.load(path); old, new = (torch.tensor(bursts(z[f'response_{k}'], z)[:, :T], dtype=torch.float32, device=d0) for k in ('reference', 'M_a')); error = torch.tensor(z['pzt_mm_M_a']-z['pzt_mm_reference'], dtype=torch.float32, device=d0)[None]; far = error[0].norm(dim=1)[torch.tensor(OPT.rx[:35], device=d0)]; q = (far < .31).nonzero()[:, 0]; v = store.wave_speeds(); g, p = (torch.tensor(v[k], dtype=torch.float32, device=d0)[None] for k in ('group', 'phase')); xy = torch.tensor(OPT.sensors, dtype=torch.float32, device=d0)[None]
    unit = 1e-3/old.square().mean().sqrt(); a, b = new[q]*unit, old[q]*unit; one = torch.ones(1, len(q), dtype=torch.bool, device=d0); rms = lambda y: float(((y.norm(dim=1)/a.norm(dim=1)).square().mean()).sqrt()); out = {'subtracted only': rms(a-b)}; error[0, error[0].norm(dim=1) > .31] = 0
    for name, C, places in (('a) no correction of positions', Calculated(load_settings(**{'other_plate.position': 'off'}), d0), None), ('b) signals only', Calculated(load_settings(**{'other_plate.position': 'signals'}), d0), None), ('c) positions known', Calculated(load_settings(**{'other_plate.position': 'off'}), d0), [xy+error, xy]), (OLD, Sensors(load_settings(), d0), None)):
        L = C.estimate(a[None], b[None], q[None], one, g, p, None, places); out[name] = rms(a-C(a, b, q, 0*q, L, g, p)); print(f'{name:46s}{out[name]:.1%} of the healthy signal left', flush=True)
    print('subtracted only', f"{out['subtracted only']:.1%}"); save_json(RESULTS/'exact_correction_direct.json', dict(kind='PHYSICS-SIMULATED, healthy plate, PZTs moved in the simulation', about=direct.__doc__, recordings=len(q), left_of_the_healthy_signal=out, sha256=store.sha(path)))


if __name__ == '__main__': main(direct if sys.argv[1:] == ['direct'] else lambda: run(*sys.argv[1:]))
