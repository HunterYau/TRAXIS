"""DAS (delay and sum) without AI: every map point adds up the strength of the change at the times its echo would arrive. Same inputs as the AI: crosstalk removed, corrected healthy scan subtracted,
same calculated arrival times. No neural network. How it was tuned: rehearsal/REPORT.md, Later work 34."""
import numpy as np
import torch

from .bad import Check
from .core import FREQ, OPT, PLATE, T
from .examples import Effects, fixed_scan, healthy_scan
from .prepare import analytic
from .score import order_of

CELLS = 64


def strengths(obs):
    """Inputs of ONE scan [1, M, ...] -> strength of the change at the S0 and A0 arrival time of every cell [M, 2, 4096], and these times in samples (outside the recording: strength 0)."""
    e = analytic(obs['signals'][0, :, 1]).abs(); u = obs['echo_samples'][0, :, :2]; m = len(e); f = u.reshape(m, -1); ok = (f >= 0) & (f <= T-1); i = f.clamp(0, T-1.001).floor().long(); w = f-i; return ((e.gather(1, i)*(1-w)+e.gather(1, i+1)*w)*ok).reshape(u.shape), u


@torch.no_grad()
def inputs(prep, raw, base, group, phase, recordings, use):
    """Exactly what the AI gets for this set of recordings. -> strengths, times, recordings that are good"""
    good = [int(o) for o in recordings if bool(use[o])]; d = raw.device
    if not good: return torch.zeros(0, 2, CELLS**2, device=d), torch.zeros(0, 2, CELLS**2, device=d), good
    o = torch.tensor(good, device=d)[None]; obs, _ = prep(raw[o], base[o], o, torch.ones_like(o, dtype=torch.bool), group[None], phase[None], torch.ones(1, dtype=torch.bool, device=d)); return *strengths(obs), good


def scans(prep, pool, settings, differences, counts, draws=1, guard=None, plates=None, healthy=None):
    """The same scans and recordings as score.judge ('real life', all senders). healthy (name, number): scans of the healthy plate instead. -> (plate, draw, holes, number of recordings, strengths, times, good recordings)"""
    fx = Effects(settings, pool.unit); fx.varied = differences; check = Check(settings['bad_readings'], pool.usual_rms); al = torch.arange(280, device=pool.d)
    for i in range(healthy[1]) if healthy else plates if plates is not None else range(len(pool)):
        for r in range(1 if healthy else draws):
            if healthy: raw, base, have, g, ph, x = healthy_scan(pool, healthy[0], i, fx, 'real life'); name, D = f'healthy {healthy[0]} {i}', np.zeros((0, 4))
            else: raw, base, have, x, *_ = fixed_scan(pool, i, fx, 'real life', r); g, ph, name, D = pool.group[i:i+1], pool.phase[i:i+1], pool.ids[i], pool.defects[i]
            g, ph = fx.assumed(prep, g, ph, x, None); use = check(raw, base, al) == 0; o = order_of(name, 'all', have.cpu().numpy(), r)
            for n in counts:
                if n <= len(o): yield (name, r, D, n, *inputs(prep, raw, base, g[0], ph[0], o[:n], use))
        if guard: guard.check()
