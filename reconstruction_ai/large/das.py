"""DAS (delay and sum) without AI. Same inputs as the AI: crosstalk removed, corrected healthy scan subtracted, same calculated arrival times. No neural network. How it was built and tuned: rehearsal/REPORT.md, Later work 34.

For every recording and every map point: how much stronger is the change just AFTER the A0 echo of this point would arrive than just BEFORE? The S0 echo of a hole is far too weak in these plates, and the edge reflections that come later
are stronger than the echo itself, so the plain strength at the arrival time (the simplest DAS) shows nothing. The average picture of many other plates is subtracted, all recordings are added up, and the highest point is the hole.
For a second hole, only what the first one does not explain is added up. Width and depth: a straight-line formula of the strengths at the hole. Holes are given back as discs, so the same scores are used as for the AI."""
import numpy as np
import torch

from .bad import Check
from .core import FREQ, OPT, PLATE, T
from .examples import Effects, fixed_scan, healthy_scan
from .prepare import analytic
from .score import order_of

CELLS, BIN = 64, 10; TIMES = T//BIN; WIDE = 20; STEPS = T//WIDE; MOST = 9.; STEP = PLATE/CELLS
S = np.asarray(OPT.sensors, float); LINE = (np.arange(CELLS)+.5)*STEP; XY = np.stack(np.meshgrid(LINE, LINE), -1).reshape(-1, 2); FAR = np.hypot(XY[None, :, 0]-S[:, None, 0], XY[None, :, 1]-S[:, None, 1])
SENT, HEARD, FREQUENCY = np.asarray(OPT.tx), np.asarray(OPT.rx), np.asarray(FREQ)


# ---------------------------------------------------------------- inputs
def curves(obs):
    """Inputs of ONE scan [1, M, ...] -> log of the strength of the change in steps of 10 samples [M, 200] (nothing where no echo can be), and the arrival time of the A0 echo of every cell in samples [M, 4096]."""
    e = analytic(obs['signals'][0, :, 1]).abs(); u = obs['echo_samples'][0, :, :2]; pad = torch.nn.functional.pad(e, (BIN//2, 0)); e = pad[:, :TIMES*BIN].reshape(len(e), TIMES, BIN); n = torch.full((TIMES,), float(BIN), device=e.device); n[0] = BIN-BIN//2; l = (e.sum(2)/n+1e-3).log()
    at = torch.arange(TIMES, device=e.device)[None]; first, last = ((u.amin((1, 2)), u.amax((1, 2))) if len(e) else (u.new_zeros(0),)*2); l = torch.where((at >= (first/BIN).round()[:, None]) & (at <= (last/BIN).round()[:, None]), l, torch.nan); return l.cpu().numpy(), u[:, 1].cpu().numpy()


@torch.no_grad()
def inputs(prep, raw, base, group, phase, recordings, use):
    """Exactly what the AI gets for this set of recordings. -> curves, times, recordings that are good"""
    good = [int(o) for o in recordings if bool(use[o])]; d = raw.device
    if not good: return np.zeros((0, TIMES), np.float32), np.zeros((0, CELLS**2), np.float32), good
    o = torch.tensor(good, device=d)[None]; obs, _ = prep(raw[o], base[o], o, torch.ones_like(o, dtype=torch.bool), group[None], phase[None], torch.ones(1, dtype=torch.bool, device=d)); return *curves(obs), good


def scans(prep, pool, settings, differences, counts, draws=1, guard=None, plates=None, healthy=None, orders=None):
    """The same scans and recordings as score.judge ('real life', all senders). healthy (name, number): scans of the healthy plate instead. orders {(plate, draw): recordings}: these instead of a random order. draws: how many, or a list of their numbers. -> (plate, draw, holes, number of recordings, curves, times, good recordings)"""
    fx = Effects(settings, pool.unit); fx.varied = differences; check = Check(settings['bad_readings'], pool.usual_rms); al = torch.arange(280, device=pool.d)
    for i in range(healthy[1]) if healthy else plates if plates is not None else range(len(pool)):
        for r in range(1) if healthy else range(draws) if isinstance(draws, int) else draws:
            if healthy: raw, base, have, g, ph, x = healthy_scan(pool, healthy[0], i, fx, 'real life'); name, D = f'healthy {healthy[0]} {i}', np.zeros((0, 4))
            else: raw, base, have, x, *_ = fixed_scan(pool, i, fx, 'real life', r); g, ph, name, D = pool.group[i:i+1], pool.phase[i:i+1], pool.ids[i], pool.defects[i]
            g, ph = fx.assumed(prep, g, ph, x, None); use = check(raw, base, al) == 0; o = orders[name, r] if orders else order_of(name, 'all', have.cpu().numpy(), r)
            for n in counts:
                if n <= len(o): yield (name, r, D, n, *inputs(prep, raw, base, g[0], ph[0], o[:n], use))
        if guard: guard.check()


# ---------------------------------------------------------------- the image
def allowed(edge, gap): return ((XY >= edge) & (XY <= PLATE-edge)).all(1) & (FAR.min(0) >= gap)          # places where a hole can be


def weights(rec, c):
    """[M, cells]. spread: long ways count more (>0) or less (<0). direct: cells near the direct way (detour up to so many mm) count less, because what is left of the direct wave is strongest there."""
    a, b = SENT[rec], HEARD[rec]; r1, r2 = FAR[a], FAR[b]; w = ((r1.clip(20)*r2.clip(20))/200.**2)**(c['spread']/2)
    return w*(1-np.exp(-((r1+r2-np.hypot(*(S[a]-S[b]).T)[:, None])/c['direct'])**2)) if c['direct'] else w


def windows(l, t, c):
    """Mean of the curves after and before the arrival time of every cell, and the mean of the whole curve."""
    ok = np.isfinite(l); z = np.zeros((len(l), 1)); C, N = (np.concatenate([z, np.cumsum(v, 1)], 1) for v in (np.where(ok, l, 0.), ok)); r = np.arange(len(l))[:, None]
    def mean(a, b): i, j = (np.clip(np.round(v/BIN).astype(int), 0, l.shape[1]) for v in (a, b)); n = N[r, j]-N[r, i]; return np.where(n > 0, (C[r, j]-C[r, i])/np.maximum(n, 1), np.nan)
    return mean(t+c['off'], t+c['off']+c['after']), mean(t+c['off']-c['gap']-c['before'], t+c['off']-c['gap']), np.where(ok, l, 0.).sum(1, keepdims=True)/np.maximum(ok.sum(1, keepdims=True), 1)


def rise(l, t, rec, c, usual):
    """How much the change grows when the echo of each cell arrives [M, cells]. usual [5, 200]: average curve of many plates; gain: how much of it is taken off."""
    a, b, m = windows(l-c['gain']*usual[FREQUENCY[rec]], t, c); q = (a-m)-c['beta']*(b-m); return (q.clip(-c['clip'], c['clip']) if c['clip'] else q).astype(np.float32)


def picture(q, w, rec, c, flat):
    """Weighted mean over the recordings minus the average picture [280, cells] of many plates."""
    from scipy.ndimage import gaussian_filter
    k = np.isfinite(q); w = w*k; I = ((np.where(k, q, 0.)-c['flat']*flat[rec])*w).sum(0)/np.maximum(w.sum(0), 1e-6); return gaussian_filter(I.reshape(CELLS, CELLS), c['smooth']/STEP, mode='nearest') if c['smooth'] else I.reshape(CELLS, CELLS)


def peak(I, ok):
    """Highest allowed cell, its place between the cells (parabola), its height, and how far it stands above the rest of the image (in usual deviations)."""
    J = np.where(ok, I.ravel(), -np.inf); k = int(J.argmax()); y, x = divmod(k, CELLS); m = float(np.median(I)); d = float(np.median(np.abs(I-m)))+1e-9; at = [x, y]
    for i, a in enumerate((I[y, x-1:x+2] if 0 < x < CELLS-1 else None, I[y-1:y+2, x] if 0 < y < CELLS-1 else None)):
        if a is not None and a[0]-2*a[1]+a[2] < 0: at[i] += float(np.clip(.5*(a[0]-a[2])/(a[0]-2*a[1]+a[2]), -.5, .5))
    return k, [(v+.5)*STEP for v in at], float(I[y, x]), (float(I[y, x])-m)/(1.4826*d)


def fit(l, t, rec, tables):
    """How well every recording's curve looks like the usual curve of a hole whose echo arrives at that time, read at the arrival time of each cell and averaged -> [cells]. tables.typical [5, 100, 200]: usual curve per frequency and arrival time (steps of 20 samples); tables.scatter [5, 200]: how much single curves differ from it."""
    f = FREQUENCY[rec]; ok = np.isfinite(l); l = l-(np.where(ok, l, 0.).sum(1)/np.maximum(ok.sum(1), 1))[:, None]; d = np.minimum((l[:, None]-tables['typical'][f])**2/tables['scatter'][f][:, None], MOST); k = np.isfinite(d); n = k.sum(2); J = -np.where(k, d, 0.).sum(2)/np.maximum(n, 1); J = np.where(n > 0, J, J.min())
    x = np.clip(t/WIDE-.5, 0, STEPS-1.001); i = np.floor(x).astype(int); w = x-i; r = np.arange(len(l))[:, None]; return (J[r, i]*(1-w)+J[r, i+1]*w).mean(0)


def standard(I): I = I.reshape(CELLS, CELLS); m = np.median(I); return (I-m)/(1.4826*np.median(np.abs(I-m))+1e-9)


def facts(l, t, rec, c, usual, k):
    """What width and depth are calculated from: strength after the arrival at the hole against the usual strength at that time, for every frequency (missing: not a number)."""
    a = windows(l-usual[FREQUENCY[rec]], t[:, k:k+1], c)[0][:, 0]; f = FREQUENCY[rec]; return [float(np.nanmean(a[f == q])) if np.isfinite(a[f == q]).any() else np.nan for q in range(5)]


def candidates(l, t, rec, c, tables):
    """The highest point, and the highest one for a second hole. First hole: rise + share * fit, both in usual deviations. Second hole, rise only: an echo that arrives together with that of the first hole (within `explained` samples)
    doesn't count; one that arrives after it counts only by the share `late`, because the first hole has already made the curve rise. height: of the rise; contrast: how far the point stands above the rest of the image."""
    rec = np.asarray(rec, int)
    if not len(rec): return []
    U = tables['usual']; q = rise(l, t, rec, c, U); w = weights(rec, c); ok = allowed(c['edge'], c['gap_pzt']); P = picture(q, w, rec, c, tables['flat']); I = standard(P)
    if c['share']: I = I+c['share']*standard(fit(l, t, rec, tables))
    k, at, z, _ = peak(I, ok); out = [dict(at=at, height=float(P.flat[k]), contrast=z, facts=facts(l, t, rec, c, U, k))]
    d = t-t[:, k:k+1]; w = w*np.where(np.abs(d) < c['explained'], 0., np.where(d > 0, c['late'], 1.)); ok = ok & (np.hypot(XY[:, 0]-at[0], XY[:, 1]-at[1]) >= c['apart'])
    k, at, h, z = peak(picture(q, w, rec, c, tables['flat']), ok); return out+[dict(at=at, height=h, contrast=z, facts=facts(l, t, rec, c, U, k))]


# ---------------------------------------------------------------- holes and maps
def size(f, c):
    """Width and depth in mm: a + sum of b * strength per frequency; a missing frequency counts as usual. Never outside what the plates here have."""
    x = np.where(np.isfinite(f), f, c['facts_mean']); w, d = (float(b[0]+np.dot(b[1:], x)) for b in (c['width'], c['depth'])); return min(max(w, 20.), 40.), min(max(d, .75), 2.)


def holes(P, c):
    """Candidates -> holes [x, y, width, depth]: those above the limits."""
    if not P or P[0]['height'] < c['height_1'] or P[0]['contrast'] < c['contrast_1']: return []
    return [[*p['at'], *size(p['facts'], c)] for p in P[:1+(P[1]['height'] >= c['height_2'] and P[1]['contrast'] >= c['contrast_2'])]]


def maps(list_of_holes, size_=128):
    """Discs instead of the maps of the AI, with the names that score.Judge needs."""
    from adaptive_ai.world import coverage
    p, d = torch.zeros(len(list_of_holes), size_, size_), torch.zeros(len(list_of_holes), size_, size_)
    for i, H in enumerate(list_of_holes):
        if H: q = coverage(H, size_); p[i] = q.sum(0).clamp(max=1); d[i] = (q*torch.tensor([h[3] for h in H])[:, None, None]).sum(0)/q.sum(0).clamp_min(1e-6)
    return dict(probability=p, loss=p*d, depth=d, variance=0*p)


def make_tables(scans, c):
    """The four tables from adaptive training plates. scans: dicts with l, t, rec, D (holes)."""
    from scipy.ndimage import gaussian_filter
    cell = lambda d: int(np.argmin(np.hypot(XY[:, 0]-d[0], XY[:, 1]-d[1]))); s, n = np.zeros((5, TIMES)), np.zeros((5, TIMES)); one = [z for z in scans if len(z['D']) == 1]; level = lambda l: l-np.nanmean(l, 1, keepdims=True)
    for z in scans: k = np.isfinite(z['l']); f = FREQUENCY[z['rec']]; np.add.at(s, f, np.where(k, z['l'], 0.)); np.add.at(n, f, k)
    usual = s/np.maximum(n, 1); a, b = np.zeros((280, CELLS**2)), np.zeros((280, CELLS**2))
    for z in scans: q = rise(z['l'], z['t'], z['rec'], c, usual); k = np.isfinite(q); a[z['rec']] += np.where(k, q, 0.); b[z['rec']] += k          # a recording occurs once per scan
    m, w = np.zeros((5, STEPS, TIMES)), np.zeros((5, STEPS, TIMES)); at = lambda z: (z['t'][:, cell(z['D'][0])]/WIDE).astype(int).clip(0, STEPS-1)
    for z in one: v = level(z['l']); k = np.isfinite(v); j = FREQUENCY[z['rec']], at(z); np.add.at(m, j, np.where(k, v, 0.)); np.add.at(w, j, k)
    m, w = (gaussian_filter(v, (0, 1, 1)) for v in (m, w)); typical = np.where(w > .3, m/np.maximum(w, 1e-9), np.nan); s, n = np.zeros((5, TIMES)), np.zeros((5, TIMES))
    for z in one: f = FREQUENCY[z['rec']]; v = (level(z['l'])-typical[f, at(z)])**2; k = np.isfinite(v); np.add.at(s, f, np.where(k, v, 0.)); np.add.at(n, f, k)
    return dict(usual=usual.astype(np.float32), flat=(a/np.maximum(b, 1)).astype(np.float32), typical=typical.astype(np.float32), scatter=np.where(n > 0, s/np.maximum(n, 1), 1.).astype(np.float32))


class Das:
    """The finished method: settings and tables from one file."""
    def __init__(self, file):
        import json
        z = np.load(file, allow_pickle=False); self.c = json.loads(str(z['settings'])); self.tables = {k: z[k] for k in ('usual', 'flat', 'typical', 'scatter')}

    def __call__(self, l, t, rec): return holes(candidates(l, t, rec, self.c, self.tables), self.c)


# ---------------------------------------------------------------- saved scans -> results, processor only
def save(file, scans):
    """Curves and times of these scans, small enough to keep: half precision, and times in 1/8 sample."""
    from .core import save_torch
    out = [dict(plate=p, draw=r, D=np.asarray(D, float).reshape(-1, 4), count=n, l=l.astype(np.float16), t=np.round(8*t.clip(0, 4000)).astype(np.int16), rec=np.asarray(o, int)) for p, r, D, n, l, t, o in scans]; save_torch(file, out); return len(out)


def _judge(a):
    from .score import Judge
    file, tables = a; das = Das(tables); out = []
    for z in torch.load(file, weights_only=False):
        H = das(z['l'].astype(np.float32), z['t'].astype(np.float32)/8, z['rec']); q = Judge(z['D'])(maps([H])); out.append(dict(plate=z['plate'], case='real life', senders='all', count=z['count'], draw=z['draw'], defects=z['D'].tolist(), skipped=z['count']-len(z['rec']), warned=False, drawn=H, **q))
    return out


def judge(files, tables, processes=10):
    """Rows like those of score.judge, for all saved scans in these files -> {file name: rows}"""
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(min(processes, len(files))) as p: return dict(zip([f.stem for f in files], p.map(_judge, [(f, tables) for f in files], chunksize=1)))
