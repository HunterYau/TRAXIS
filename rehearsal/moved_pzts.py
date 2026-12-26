"""Is the imitation of PZT position errors (sensors.Moved) like the simulator's really moved PZTs?  python -B -m rehearsal.moved_pzts moved_pzt_signals.npz

The file comes from the simulator session (check 3a, docs/dsm-night-protocol.md there): healthy plate, P1 sends, P2-P8 were moved by 0.1-1.0 mm; physics-simulated. It is only read. The imitation gets the same
moves; its echo directions are random, so it is repeated with 40 sets of directions. No training."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from reconstruction_ai.large.core import DT, KHZ, OPT, RESULTS, T, save_json
from reconstruction_ai.large.prepare import MID, analytic, stretch
from reconstruction_ai.large.sensors import Moved
from reconstruction_ai.large.store import LONG, sha, wave_speeds

SETS = 40


def bursts(H, z):
    """[7, 807] -> [35, 2100]: receivers P2-P8, five frequencies, at the AI's times."""
    q = [int(np.flatnonzero(np.isclose(z['burst_hz'], k*1e3))[0]) for k in KHZ]; f = z['frequency_hz']; t = np.arange(LONG)*DT; return float(z['scale'])*np.real((H[:, None]*z['burst_filter'][q][None]).astype(complex)@np.exp(2j*np.pi*np.outer(f, t))).reshape(35, LONG)


def local(new, old, width=100):
    """Best strength and delay for every 20 us section -> share of the change that is left, and rms change of the strength (natural logarithm), weighted by signal power."""
    a, b = (analytic(v).reshape(len(v), -1, width) for v in (new, old)); c = (b.conj()*a).sum(2)/b.abs().square().sum(2).clamp_min(1e-30); left = (a-c[..., None]*b).abs().square().sum((1, 2)).sqrt()/(a-b).abs().square().sum((1, 2)).sqrt(); w = b.abs().square().sum(2); return left, ((c.abs().clamp(.2, 5).log().square()*w).sum(1)/w.sum(1)).sqrt()


def corrected(old, new, error, g, p, places):
    """What the AI program's own correction leaves of the difference, per recording, against the signal. places: with the true positions, as if measured by hand (0.05 mm)."""
    from reconstruction_ai.large.core import load_settings
    from reconstruction_ai.large.sensors import XY, Sensors
    d = 'cpu'; C = Sensors(load_settings(), d); o = torch.arange(35)[None]; m = torch.ones_like(o, dtype=torch.bool); unit = 1e-3/old.square().mean().sqrt(); a, b = (new*unit)[None], (old*unit)[None]; L = C.estimate(a, b, o, m, g, p, None, [XY[None]+error, XY[None]] if places else None); y = C(a[0], b[0], o[0], 0*o[0], L, g, p); return (a[0]-y).norm(dim=1)/a[0].norm(dim=1)


def main(path):
    z = np.load(path); old, new = (torch.tensor(bursts(z[f'response_{k}'], z), dtype=torch.float32) for k in ('reference', 'M_a')); whole, old, new = old, old[:, :T], new[:, :T]; error = torch.tensor(z['pzt_mm_M_a']-z['pzt_mm_reference'], dtype=torch.float32)[None]; o = torch.arange(35); tx, rx, f = (torch.tensor(np.asarray(v))[o] for v in (OPT.tx, OPT.rx, OPT.freq)); v = wave_speeds(); g, p = (torch.tensor(v[k], dtype=torch.float32)[None] for k in ('group', 'phase'))
    size = lambda y: y.norm(dim=1); real = new-old; W = MID[f]; far = torch.tensor(np.linalg.norm(OPT.sensors[OPT.tx]-OPT.sensors[OPT.rx], axis=1)/1e3, dtype=torch.float32)[o]; end = far/g[0, 1, f]+2*W; early = (torch.arange(T)*DT)[None] <= end[:, None]          # until the direct A0 wave has passed
    part = lambda d, w: size(d*w)/size(old*w).clamp_min(1e-30); M = Moved('cpu'); got = {k: [] for k in ('size', 'direct', 'later', 'alike', 'left', 'strength')}
    for s in range(SETS):
        a = np.random.default_rng(100+s).uniform(0, 2*np.pi, (2, 280, 12, 2)); M.turn = torch.tensor(np.stack([np.cos(a), np.sin(a)], -1), dtype=torch.float32); late = M(error, 0*o, o, tx, rx, f, MID[f][:, None], g.expand(35, -1, -1), p.expand(35, -1, -1)); y = stretch(whole, f, torch.zeros(35), late[0], T, late[1]); d = y-old
        q = local(y, old); [got[k].append(x) for k, x in dict(size=size(d)/size(old), direct=part(d, early), later=part(d, ~early), alike=(d*real).sum(1)/size(d)/size(real), left=q[0], strength=q[1]).items()]
    got = {k: torch.stack(x) for k, x in got.items()}; left, strength = local(new, old); same = float(size(stretch(whole, f, torch.zeros(35), torch.zeros(35), T)-old).div(size(old)).max()); R = dict(size=size(real)/size(old), direct=part(real, early), later=part(real, ~early), left=left, strength=strength)
    rows = [dict(receiver=f'P{int(rx[i])+1}', kHz=KHZ[int(f[i])], moved_mm=float(error[0, rx[i]].norm()), real={k: float(x[i]) for k, x in R.items()}, imitation={k: float(x[:, i].mean()) for k, x in got.items()}) for i in range(35)]
    mean = lambda k, w, sel: float(np.sqrt(np.mean([r[w][k]**2 for r in rows if sel(r)]))); table = []
    for name, sel in [(f'{m:g} mm', lambda r, m=m: abs(r['moved_mm']-m) < .01) for m in (.1, .2, .3, .5, 1.)]+[(f'{k} kHz', lambda r, k=k: r['kHz'] == k and r['moved_mm'] < .4) for k in KHZ]+[('0.1-0.3 mm', lambda r: r['moved_mm'] < .4)]:
        table.append(dict(group=name, **{f'{w}_{k}': mean(k, w, sel) for k in ('size', 'direct', 'later', 'left', 'strength') for w in ('real', 'imitation')}, alike=float(np.mean([r['imitation']['alike'] for r in rows if sel(r)])))); r = table[-1]
        print(f"{name:11s} change: real {r['real_size']:.1%} imitation {r['imitation_size']:.1%} | direct {r['real_direct']:.1%} {r['imitation_direct']:.1%} | later {r['real_later']:.1%} {r['imitation_later']:.1%} | not a local shift {r['real_left']:.0%} {r['imitation_left']:.0%} | strength {r['real_strength']:.1%} {r['imitation_strength']:.1%} | alike {r['alike']:.2f}")
    few = [i for i, r in enumerate(rows) if r['moved_mm'] < .4]; rms = lambda v: float(v[few].square().mean().sqrt()); after = {}
    for places in (False, True):
        real_left = rms(corrected(old, new, error, g, p, places)); fake = []
        for s in range(8): a = np.random.default_rng(100+s).uniform(0, 2*np.pi, (2, 280, 12, 2)); M.turn = torch.tensor(np.stack([np.cos(a), np.sin(a)], -1), dtype=torch.float32); late = M(error, 0*o, o, tx, rx, f, MID[f][:, None], g.expand(35, -1, -1), p.expand(35, -1, -1)); fake.append(rms(corrected(old, stretch(whole, f, torch.zeros(35), late[0], T, late[1]), error, g, p, places)))
        k = 'positions measured' if places else 'positions unknown'; after[k] = dict(before=rms(R['size']), real=real_left, imitation=float(np.mean(fake)), imitation_range=[min(fake), max(fake)]); print('left after the correction, moves of 0.1-0.3 mm,', k, after[k])
    save_json(RESULTS/'moved_pzts.json', dict(after_the_correction=after, kind='PHYSICS-SIMULATED, healthy plate, sender P1, receivers moved', source='moved_pzt_signals.npz of the simulator session', sha256=sha(path), direction_sets=SETS, numerical_error_of_the_shifting=same, meaning=dict(size='change against the whole signal, rms 0-400 us', direct='the same until the direct A0 wave has passed', later='afterwards (echoes from the edges)', left='share of the change that no strength and delay per 20 us can explain', strength='rms change of the strength per 20 us', alike='likeness of imitated and real change, 1 = the same'), table=table, rows=rows)); print('numerical error of shifting', same)


if __name__ == '__main__': main(sys.argv[1])
