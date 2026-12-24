"""ARTIFICIAL PLATES - NOT REALISTIC. Layouts, clean signals (signals.py), and the recordings with noise and sensor differences.

  python -B -m rehearsal.plates make        makes every split on the GPU and stores it compactly on E: (skips finished splits)

Nothing but the signals depends on the defects: plate names are random codes, the order is shuffled, and noise, sensor strength and
healthy recordings come from their own seeds. Every plate has all 280 recordings, so nothing is padded."""
import hashlib
import json

import numpy as np
import torch

from adaptive_ai.setup import symmetries
from adaptive_ai.world import coverage

from .common import CFG, Guard, KHZ, OPT, OUT, RESULTS, T, main, save_json, save_torch, seed_of
from .signals import Maker, load_fit

LABEL = 'ARTIFICIAL - NOT REALISTIC'; SEED = 20261223
# healthy, 1, 2, 3 defects, and how many of the 1-defect plates come as hard pairs (same place, same volume or same echo strength, other size and depth)
SPLITS = dict(train=(30, 90, 90, 90, 30), validation=(4, 12, 12, 12, 6), test=(6, 18, 18, 18, 8), pick_train=(10, 30, 30, 30, 8), pick_validation=(4, 9, 9, 8, 2), pick_test=(6, 18, 18, 18, 6))
WORLD = dict(noise=.02, noise_range=(.7, 1.4), gain_sd=.05, drift_sd=.005, edge_mm=30., sensor_mm=26.5, gap_mm=5., diameter=(10., 40.), depth=(.5, 2.))
HALF = lambda x: x.to(torch.float16)


def place(rng, n):
    """Centres that are allowed for every size, so position says nothing about size."""
    out = []
    while len(out) < n:
        p = rng.uniform(WORLD['edge_mm'], 500-WORLD['edge_mm'], 2)
        if np.linalg.norm(OPT.sensors-p, axis=1).min() >= WORLD['sensor_mm']: out.append(p)
    return out


def layout(rng, n):
    while True:
        d = [(*p, rng.uniform(*WORLD['diameter']), rng.uniform(*WORLD['depth'])) for p in place(rng, n)]
        if all(np.hypot(a[0]-b[0], a[1]-b[1]) > (a[2]+b[2])/2+WORLD['gap_mm'] for i, a in enumerate(d) for b in d[:i]): return d


def hard_pair(rng, maker, kind):
    """Two plates with one defect at the same place: small and deep against wide and shallow."""
    p, = place(rng, 1); wide, shallow = rng.uniform(25, 40), rng.uniform(.5, .9); deep = rng.uniform(1.4, 2.); small = max(10., wide*np.sqrt(shallow/deep))
    if kind == 'echo':                                              # same average echo strength over all recordings
        want = float(maker.change([(*p, wide, shallow)]).square().mean().sqrt()); size = np.linspace(10, wide, 7); r = np.array([float(maker.change([(*p, s, deep)]).square().mean().sqrt()) for s in size]); small = float(np.interp(want, r, size)) if (np.diff(r) > 0).all() else float(size[np.abs(r-want).argmin()])
    return [[(*p, wide, shallow)], [(*p, small, deep)]]


def make(split, maker, guard):
    rng = np.random.default_rng(seed_of(SEED, 'layout', split)); h, a, b, c, hard = SPLITS[split]; L = [([], '') for _ in range(h)]
    for i in range(hard//2): k = ('volume', 'echo')[i % 2]; L += [(d, f'{k}-{i}') for d in hard_pair(rng, maker, k)]
    L += [(layout(rng, 1), '') for _ in range(a-2*(hard//2))]+[(layout(rng, 2), '') for _ in range(b)]+[(layout(rng, 3), '') for _ in range(c)]; L = [L[i] for i in rng.permutation(len(L))]; D = torch.empty(len(L), 140, T, dtype=torch.float16); H = maker.healthy(); unit = H.reshape(28, 5, T).square().mean((0, 2)).sqrt()
    for i, (d, _) in enumerate(L): D[i] = HALF((maker.change(d).reshape(28, 5, T)/unit[None, :, None]).reshape(140, T)).cpu(); guard.check()
    ids = [f'artificial-{hashlib.sha256(json.dumps([SEED, split, i]).encode()).hexdigest()[:12]}' for i in range(len(L))]
    return dict(label=LABEL, split=split, ids=ids, defects=[[list(map(float, q)) for q in d] for d, _ in L], pair=[p for _, p in L], change=D, healthy=(H.reshape(28, 5, T)/unit[None, :, None]).reshape(140, T).float().cpu(), unit=unit.float().cpu())


class Plates:
    """One split on the GPU. Signals are stored in units of the average healthy strength per frequency (`unit`, volts)."""

    def __init__(self, split, device='cuda', data=None):
        z = data or torch.load(OUT/f'artificial/{split}.pt', weights_only=True, mmap=True); self.split = split; self.ids = z['ids']; self.defects = [np.array(d).reshape(-1, 4) for d in z['defects']]; self.pair = z['pair']; self.dev = device; self.D = z['change'].to(device); self.H = z['healthy'].to(device); self.unit = z['unit'].to(device)
        self.und = torch.tensor(OPT.und, device=device); self.freq = torch.tensor(OPT.freq, device=device); self.tx = torch.tensor(OPT.tx, device=device); self.rx = torch.tensor(OPT.rx, device=device); f = torch.fft.rfftfreq(T, 2e-7, device=device); self.band = ((f > 40e3) & (f < 450e3)).float(); self.band /= (self.band.sum()/len(f)).sqrt()

    def __len__(self): return len(self.ids)

    def noise(self, shape, gen=None):
        """Random noise between 40 and 450 kHz with strength 1."""
        return torch.fft.irfft(torch.fft.rfft(torch.randn(*shape, T, device=self.dev, generator=gen))*self.band, T)

    def volts(self, x, option): return x*self.unit[self.freq[option]][..., None]

    def record(self, plate, option, gain, drift, level, gen=None):
        """plate [R], option [R]; gain, drift [R, 8, 2] (sender, receiver strength); level [R] -> recording and healthy recording in volts [R, T]."""
        r = torch.arange(len(option), device=self.dev); u = self.und[option]; g = gain[r, self.tx[option], 0]*gain[r, self.rx[option], 1]; h = drift[r, self.tx[option], 0]*drift[r, self.rx[option], 1]; H = self.H[u]; n = self.noise((len(option), 2), gen)*(WORLD['noise']*level)[:, None, None]
        return self.volts(g[:, None]*(H+self.D[plate, u].float())+n[:, 0], option), self.volts((g*h)[:, None]*H+n[:, 1], option)

    def fixed(self, i, draw=0, noise=1., gain_sd=None, stretched=None):
        """All 280 recordings of one plate: always the same numbers for the same plate and draw. Used for every evaluation and comparison.

        stretched: (healthy, change) made with slower waves; only the recording is stretched, the healthy recording is not (stress test)."""
        g = torch.Generator(self.dev).manual_seed(seed_of(SEED, 'recording', self.ids[i], draw)); w = WORLD; a = torch.randn(2, 8, 2, device=self.dev, generator=g); level = w['noise_range'][0]+(w['noise_range'][1]-w['noise_range'][0])*torch.rand(1, device=self.dev, generator=g); o = torch.arange(280, device=self.dev); keep = self.H, self.D
        gain, drift = (1+a[0]*(gain_sd or w['gain_sd']))[None].expand(280, -1, -1), (1+a[1]*w['drift_sd'])[None].expand(280, -1, -1)
        if stretched is None: return self.record(torch.full((280,), i, device=self.dev), o, gain, drift, level.expand(280)*noise, g)
        n = self.noise((280, 2), g)*WORLD['noise']*level*noise; r = o*0; G = gain[r, self.tx, 0]*gain[r, self.rx, 1]; h = drift[r, self.tx, 0]*drift[r, self.rx, 1]; return self.volts(G[:, None]*(stretched[0]+stretched[1])[self.und]+n[:, 0], o), self.volts((G*h)[:, None]*self.H[self.und]+n[:, 1], o)


def truth_maps(defects, device='cuda', size=128):
    """[4, S, S]: outline (cell at least half covered), depth (mm), centre heatmap, centre validity helper. Rows = y, row 0 at y = 0."""
    s = CFG['map_size'] if size is None else size; d = np.asarray(defects, float).reshape(-1, 4); out = torch.zeros(3, s, s, device=device)
    if len(d):
        c = coverage(d, s, device); out[0] = (c.sum(0) >= .5).float(); out[1] = (c*(c >= .5)*torch.tensor(d[:, 3], device=device, dtype=torch.float32)[:, None, None]).amax(0).where(out[0] > 0, torch.zeros((), device=device)); who = c.argmax(0); out[1] = torch.where(out[0] > 0, torch.tensor(d[:, 3], device=device, dtype=torch.float32)[who], 0.)
        cell = 500/s; line = torch.arange(s, device=device)
        for x, y, *_ in d: px, py = int(x/cell), int(y/cell); out[2] = torch.maximum(out[2], torch.exp(-.5*(((line-px)[None]**2+(line-py)[:, None]**2)*(cell/4.)**2)))
    return out


SYMMETRY = [(k, f, np.asarray(p)) for k, f, p in symmetries(OPT)]


def turn(maps, k, flip): m = torch.rot90(maps, k, (-2, -1)); return m.flip(-1) if flip else m


def fit_scales(P, plates=None):
    """The loader's scale record, fitted on the fixed recordings of artificial TRAINING plates only."""
    if P.split != 'train': raise ValueError('signal scales come from training plates only')
    s = torch.zeros(5, 3, dtype=torch.float64, device=P.dev); n = 0
    for i in plates if plates is not None else range(len(P)):
        a, b = P.fixed(i, 'scale'); s[:, 0].index_add_(0, P.freq, a.double().square().mean(1)); s[:, 1].index_add_(0, P.freq, (a-b).double().square().mean(1)); n += 56
    s = (s/n).cpu(); return dict(domain='traxis-artificial', observable='voltage_v', rms=float(s[:, 0].mean().sqrt()), per_frequency=[dict(frequency_hz=k*1e3, signal_rms=float(s[i, 0].sqrt()), change_rms=float(s[i, 1].sqrt())) for i, k in enumerate(KHZ)], fitted_on='artificial training plates')


def check_layouts():
    """No two plates share a layout, and no name appears twice, across all splits."""
    seen, ids = {}, set()
    for s in SPLITS:
        z = torch.load(OUT/f'artificial/{s}.pt', weights_only=True, mmap=True)
        for i, d in zip(z['ids'], z['defects']):
            if i in ids: raise ValueError('plate name used twice')
            ids.add(i); k = json.dumps(np.round(d, 2).tolist())
            if d and k in seen: raise ValueError(f'same layout in {seen[k]} and {s}')
            seen[k] = s
    return len(ids)


def all_splits():
    with Guard('make artificial plates') as g:
        M = Maker(load_fit()); rows = {}
        for s in SPLITS:
            p = OUT/f'artificial/{s}.pt'
            if not p.exists(): save_torch(p, make(s, M, g)); print('made', s, flush=True)
        P = Plates('train'); ratio, seen = {}, []
        for i, d in enumerate(P.defects):
            if len(d) == 1: seen.append((float(d[0, 2]), float(d[0, 3]), float(P.D[i].float().square().mean().sqrt())))
        seen = np.array(seen); lim = [(10, 20), (20, 30), (30, 40)]; ratio = {f'{a}-{b} mm, {"shallow" if z < 1 else "deep"} ({z}-{z+.75} mm)': round(float(np.median(q)), 4) for a, b in lim for z in (.5, 1.25) for q in [seen[(seen[:, 0] >= a) & (seen[:, 0] < b) & (seen[:, 1] >= z) & (seen[:, 1] < z+.75), 2]] if len(q)}
        save_json(RESULTS/'artificial_plates.json', dict(label=LABEL, seed=SEED, splits=SPLITS, world=WORLD, plates=check_layouts(), change_size_relative_to_healthy_signal=ratio, noise_relative_to_healthy_signal=WORLD['noise'], ids={s: Plates(s, 'cpu').ids for s in ('train', 'validation', 'test', 'pick_train', 'pick_validation', 'pick_test')})); print(json.dumps(ratio, indent=1))


if __name__ == '__main__': main(all_splits)
