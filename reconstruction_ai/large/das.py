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


# ---------------------------------------------------------------- the image
S = np.asarray(OPT.sensors, float); LINE = (np.arange(CELLS)+.5)*PLATE/CELLS; XY = np.stack(np.meshgrid(LINE, LINE), -1).reshape(-1, 2); FAR = np.hypot(XY[None, :, 0]-S[:, None, 0], XY[None, :, 1]-S[:, None, 1]); STEP = PLATE/CELLS
SENT, HEARD = np.asarray(OPT.tx), np.asarray(OPT.rx); FREQUENCY = np.asarray(FREQ)


def allowed(edge, gap): return ((XY >= edge) & (XY <= PLATE-edge)).all(1) & (FAR.min(0) >= gap)          # places where a hole can be


def weights(rec, c):
    """[M, 2, cells]: how much every recording counts at every cell. spread: makes up for the weakening on the way. direct: cells that lie on the direct way count less (mm), because what is left of the direct wave is strongest there. modes: share of S0."""
    a, b = SENT[rec], HEARD[rec]; r1, r2 = FAR[a], FAR[b]; w = ((r1.clip(20)*r2.clip(20))/200.**2)**(c['spread']/2)
    if c['direct']: w = w*(1-np.exp(-((r1+r2-np.hypot(*(S[a]-S[b]).T)[:, None])/c['direct'])**2))
    k = np.array(c['frequencies'])[FREQUENCY[rec]]; return (w*k[:, None])[:, None]*np.array([c['modes'], 1-c['modes']])[None, :, None]


def image(E, w, c, keep=None):
    """Weighted mean of the strengths. level: every recording is divided by its own usual strength to this power; power: large values count more (>1) or less (<1); keep: 0 where a recording doesn't count (explained by the first hole)."""
    u = np.median(E, (1, 2), keepdims=True).clip(1e-3); q = E/u**c['level']
    if c['background']: q = (q-c['background']*np.median(q, 2, keepdims=True)).clip(0)
    w = w if keep is None else w*keep; return ((w*q**c['power']).sum((0, 1))/np.maximum(w.sum((0, 1)), 1e-9))**(1/c['power'])


def smooth(I, c):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(I.reshape(CELLS, CELLS), c['smooth']/STEP, mode='nearest') if c['smooth'] else I.reshape(CELLS, CELLS)


def peak(I, ok):
    """Highest allowed cell, its place between the cells (parabola), its height, and how far it stands above the rest of the image (in usual deviations)."""
    J = np.where(ok, I.ravel(), -np.inf); k = int(J.argmax()); y, x = divmod(k, CELLS); m = float(np.median(I)); d = float(np.median(np.abs(I-m)))+1e-9; at = [x, y]
    for i, (a, b, z) in enumerate(((I[y, x-1:x+2] if 0 < x < CELLS-1 else None, 0, 0), (I[y-1:y+2, x] if 0 < y < CELLS-1 else None, 0, 0))):
        if a is not None and a[0]-2*a[1]+a[2] < 0: at[i] += float(np.clip(.5*(a[0]-a[2])/(a[0]-2*a[1]+a[2]), -.5, .5))
    return k, [(v+.5)*STEP for v in at], float(I[y, x]), (float(I[y, x])-m)/(1.4826*d)


def features(E, rec, k):
    """What width and depth are calculated from: log of the strength at the peak, for every frequency and S0 / A0 (missing: not a number)."""
    f = FREQUENCY[rec]; return np.array([np.log(E[f == q, m, k].mean()+1e-3) if (f == q).any() else np.nan for q in range(5) for m in (0, 1)])


def find(E, t, rec, c, most=2):
    """Up to two peaks. For the second one every recording is left out at the times that the first one already explains. -> [place, height, contrast, features]"""
    if not len(rec): return []
    rec = np.asarray(rec); w = weights(rec, c); ok = allowed(c['edge'], c['gap']); out = []; keep = None
    for n in range(most):
        I = smooth(image(E, w, c, keep), c); k, at, h, z = peak(I, ok); out.append(dict(at=at, height=h, contrast=z, features=features(E, rec, k)))
        if n+1 == most: break
        near = np.abs(t[:, :, None]-t[:, None, :, k][..., None]).min(2) < c['explained']; keep = (~near).astype(float) if keep is None else keep*~near; ok = ok & (np.hypot(XY[:, 0]-at[0], XY[:, 1]-at[1]) >= c['apart'])
    return out
