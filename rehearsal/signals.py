"""ARTIFICIAL SIGNAL MAKER - NOT REALISTIC. A fast learning environment for the two AIs, not a simulator.

What it does, for one frequency component at a time (1 kHz steps, 20-470 kHz), then turned into a 400 us recording:
* Two plate waves, S0 and A0. Their wavenumber k(frequency, thickness) comes from traxis.dispersion's own equation, so the inside of a
  burst moves with phase speed and the burst as a whole with group speed.
* Edges: mirror images of the sender up to 3 bounces, one fixed reflection factor per wave type.
* Defects: a round disc of thinner plate. Each wave type is treated as a simple scalar wave that crosses into the disc, which gives
  both the echo and the shadow. Depth enters through the disc's thinner-plate wavenumber and thickness, diameter through its shape.
* Sensors: one smooth response per wave type (strength and phase per frequency).
The few free numbers (sensor response, edge factors, defect strength) are fitted to `one-defect` and `two-defects` only.

Left out because nothing here supports it: S0 turning into A0 or SH waves (at defects or edges), echoes between defects, damping per
metre, real PZT size and glue effects, angle-dependent edge reflection, holes seen from the other face.
"""
import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import jv, jvp
import torch

from traxis.config import Material
from traxis.dispersion import _determinant

from .common import DT, KHZ, OPT, OUT, T, save_json, save_torch

PLATE = 500.; H = 3.175; MODES = ('S0', 'A0'); NFFT = 5000                       # 5000 x 0.2 us = 1 ms: late echoes cannot wrap around into the recording
F = np.arange(20, 471)*1e3; W = 2*np.pi*F; KNOTS = np.arange(25e3, 476e3, 50e3)
FIT = OUT/'artificial/fit.pt'
PAIR = torch.tensor([(a, b) for a in range(8) for b in range(a+1, 8)])         # 28 sensor pairs; option number `und` = pair*5 + frequency


# ---------------------------------------------------------------- wave speeds
_TABLE = {}


def _table(top=.49):
    """k*h/2 against frequency*thickness, solved once with the project's equation. That module only searches up to f*h/cT = 0.25
    (244 kHz here); both waves stay single and well defined up to 0.5 (first A1 wave), so the same search is continued to 0.49."""
    if top not in _TABLE:
        cl, ct = Material().bulk_speeds_m_s; x = np.linspace(.004, top, 244 if top == .49 else 248); out = {}
        for m in MODES:
            y = []
            for fd in x:
                w = math.pi*fd; lo, hi = (w*ct/cl*(1+1e-9), w*(1-1e-9)) if m == 'S0' else (w*(1+1e-9), max(10*math.sqrt(w), 20*w)); g = np.geomspace(lo, hi, 256); v = np.array([_determinant(k, w, ct/cl, m) for k in g]); i = np.flatnonzero(v[:-1]*v[1:] < 0)
                if len(i) != 1: raise ArithmeticError(f'{m}: {len(i)} roots at {fd}')
                y.append(brentq(_determinant, g[i[0]], g[i[0]+1], args=(w, ct/cl, m), xtol=1e-13, rtol=1e-12))
            out[m] = np.array(y)/(x if m == 'S0' else np.sqrt(x))               # nearly straight, so interpolation is accurate
        _TABLE[top] = dict(x=x, ct=ct, **out)
    return _TABLE[top]


def wavenumber(mode, f_hz, h_mm):
    """rad/mm for a plate h_mm thick."""
    t = _table(); fd = np.asarray(f_hz, float)*h_mm*1e-3/t['ct']
    if fd.max() > t['x'][-1]: t = _table(.498)                       # only plates thicker than 3.175 mm (imperfect.py); everything else keeps its exact table
    if fd.min() < t['x'][0] or fd.max() > t['x'][-1]: raise ValueError('outside the wave-speed table')
    from scipy.interpolate import CubicSpline
    return CubicSpline(t['x'], t[mode])(fd)*(fd if mode == 'S0' else np.sqrt(fd))/(h_mm/2)


# ---------------------------------------------------------------- geometry
def images(order=3, shift=0.):
    """Mirror images of every sensor: positions [8, I, 2] mm and number of bounces [I]."""
    n = [(a, b) for a in range(-order, order+1) for b in range(-order, order+1) if abs(a)+abs(b) <= order]
    flip = lambda v, a: a*PLATE+(v if a % 2 == 0 else PLATE-v); s = OPT.sensors+shift
    return np.stack([np.column_stack([flip(s[:, 0], a), flip(s[:, 1], b)]) for a, b in n], 1), np.array([abs(a)+abs(b) for a, b in n])


def hankel(x, n_max):
    """Outgoing cylinder waves H_n(x), n = 0..n_max: complex [..., n_max+1]. Upward recurrence is stable for these."""
    b = torch.special; h = [torch.complex(b.bessel_j0(x), -b.bessel_y0(x)), torch.complex(b.bessel_j1(x), -b.bessel_y1(x))]
    for n in range(1, n_max): h.append(2*n/x*h[-1]-h[-2])
    return torch.stack(h[:n_max+1], -1)


def disc(mode, diameter, depth, n_max, H=H):
    """Scattering factors a_n [frequency, n] of a disc of thinner plate. On the rim the wave and g x slope are continuous.

    A0 (sideways motion w): stiffness from k^2 = rho h w^2 / stiffness, so g = (h1/h) (k0/k1)^2.
    S0 (in-plane motion = slope of a potential): motion and in-plane force are continuous, so g = h/h1."""
    R = diameter/2; h1 = H-depth; k0, k1 = wavenumber(mode, F, H)[:, None], wavenumber(mode, F, h1)[:, None]; n = np.arange(n_max+1)[None]; g = (h1/H)*(k0/k1)**2 if mode == 'A0' else H/h1
    from scipy.special import h2vp, hankel2
    top = k0*jvp(n, k0*R)*jv(n, k1*R)-g*k1*jv(n, k0*R)*jvp(n, k1*R); bottom = g*k1*hankel2(n, k0*R)*jvp(n, k1*R)-k0*h2vp(n, k0*R)*jv(n, k1*R); a = np.where(np.isfinite(bottom), top/np.where(np.isfinite(bottom), bottom, 1), 0)
    return np.nan_to_num(a)


def burst_spectrum():
    """Spectrum of the five bursts at F: [5, frequencies]. Same 5-cycle Hann burst as the recordings."""
    from plate_recordings.core import burst
    t = np.arange(NFFT)*DT; return np.stack([np.fft.rfft(burst(t, k*1e3))[20:471] for k in KHZ])


class Maker:
    """Clean signals in volts for a 1 V peak burst (normalized, not a real voltage)."""

    def __init__(self, fit=None, device='cuda', order=3, stretch=1., shift=0., thickness=H):
        """stretch 1.01 = waves 1% slower. shift [8, 2] mm: sensors beside their planned places. thickness in mm."""
        self.dev = device; self.fit = fit; self.h = thickness; xy, self.bounces = images(order, shift); self.k = {m: torch.tensor(wavenumber(m, F, thickness)*stretch, device=device) for m in MODES}; self.xy = torch.tensor(xy, device=device); self.spec = torch.tensor(burst_spectrum(), device=device)
        self.b = torch.tensor(self.bounces, device=device)
        self.zero = int(np.flatnonzero(self.bounces == 0)[0]); d = (self.xy[PAIR[:, 1], self.zero][:, None]-self.xy[PAIR[:, 0]]).norm(dim=-1); orders = range(order+1)
        self.direct = {m: torch.stack([hankel(self.k[m][None, :, None]*d[:, None, self.b == o], 1)[..., 0].sum(-1) for o in orders]) for m in MODES}     # [bounces, 28, frequencies]

    def scatter(self, defects):
        """Echo and shadow of every defect without sensor response or strength: {mode: [bounce power, 28, frequencies]} summed over defects.

        Bounces of the sender's and the receiver's path are added; more than 3 in total are dropped."""
        out = {m: 0. for m in MODES}
        for x, y, dia, dep in np.asarray(defects, float).reshape(-1, 4):
            v = torch.tensor([x, y], device=self.dev)-self.xy; r = v.norm(dim=-1); phi = torch.atan2(v[..., 1], v[..., 0])                             # [8, images]
            for m in MODES:
                n = int(math.ceil(float(self.k[m][-1])*dia/2))+6; a = torch.tensor(disc(m, dia, dep, n, self.h), device=self.dev); a = a*torch.where(torch.arange(n+1, device=self.dev) == 0, 1., 2.)
                h = hankel(self.k[m][None, None]*r[..., None], n); ang = torch.arange(n+1, device=self.dev)*phi[..., None]; c, s = h*ang.cos()[:, :, None], h*ang.sin()[:, :, None]     # [8, images, F, n]
                C, S = (torch.stack([q[:, self.b == o].sum(1) for o in range(int(self.b.max())+1)]) for q in (c, s)); O = len(C); tot = [0.]*O                                        # by bounces [O, 8, F, n]
                for i in range(O):
                    for j in range(O-i): tot[i+j] = tot[i+j]+((C[i][PAIR[:, 0]]*C[j][PAIR[:, 1]]+S[i][PAIR[:, 0]]*S[j][PAIR[:, 1]])*a).sum(-1)
                out[m] = out[m]+torch.stack(tot)
        return out

    def response(self, fit, mode):
        """Smooth complex sensor response at F."""
        x = torch.tensor((F-KNOTS[0])/50e3, device=self.dev); i = x.floor().long().clamp(0, len(KNOTS)-2); w = x-i; c = torch.view_as_complex(fit['sensor'][mode]); return c[i]*(1-w)+c[i+1]*w

    def field(self, parts, fit, strength=False):
        """Adds bounces with the edge factor and both wave types -> [28, frequencies]."""
        out = 0.
        for m in MODES:
            if not torch.is_tensor(parts[m]): continue
            e = torch.view_as_complex(fit['edge'][m]); p = torch.stack([e**o for o in range(len(parts[m]))]); q = (parts[m]*p[:, None, None]).sum(0)*self.response(fit, m); out = out+(q*fit['strength'][m] if strength else q)
        return out

    def time(self, field):
        """[..., 28, frequencies] -> [..., 140, T] recordings in option order `und` = pair*5 + frequency."""
        s = field[..., None, :]*self.spec; full = torch.zeros(*s.shape[:-1], NFFT//2+1, dtype=torch.complex128, device=self.dev); full[..., 20:471] = s; y = torch.fft.irfft(full, NFFT)[..., :T]; return y.flatten(-3, -2)

    def healthy(self, fit=None): fit = fit or self.fit; return self.time(self.field(self.direct, fit))

    def change(self, defects, fit=None): fit = fit or self.fit; return self.time(self.field(self.scatter(defects), fit, True)) if len(defects) else torch.zeros(140, T, dtype=torch.float64, device=self.dev)


# ---------------------------------------------------------------- adjusting it to one-defect and two-defects
def physics_recordings(name):
    """Recorded signal and healthy signal of a training physics-simulated plate: option numbers, [M, T], [M, T]."""
    from reconstruction_ai.data import Dataset
    from .common import PHYSICS
    d = Dataset(PHYSICS); s = next(q for q in d.select('train') if q['id'].endswith(name)); rec = [r for r in s['records'] if r['valid']]
    o = [int(np.flatnonzero((OPT.tx == r['tx']) & (OPT.rx == r['rx']) & (OPT.khz[OPT.freq]*1e3 == r['frequency_hz']))[0]) for r in rec]; x = [np.stack([np.asarray(d.read(r[k]), float) for r in rec]) for k in ('waveform', 'baseline')]
    return np.array(o), *x, [(*np.array(q['center_m'])*1e3, q['diameter_m']*1e3, q['depth_m']*1e3) for q in s['defects']]


def explained(y, x): return float(1-((x-y)**2).sum()/(y**2).sum())


def fit():
    """Sensor response and edge factors from the healthy signals, then one defect strength per wave type from the defect changes."""
    M = Maker(); data = {n: physics_recordings(n) for n in ('one-defect', 'two-defects')}; o, _, h, _ = data['one-defect']; dev = M.dev; und = torch.tensor(OPT.und[o], device=dev); h = torch.tensor(h, device=dev); scale = torch.stack([h[OPT.freq[o] == OPT.freq[k]].square().mean().sqrt() for k in o])[:, None]
    torch.manual_seed(0); p = dict(sensor={m: (1e-3*torch.randn(len(KNOTS), 2, dtype=torch.float64, device=dev)).requires_grad_() for m in MODES}, edge={m: torch.tensor([.7, 0.], dtype=torch.float64, device=dev, requires_grad=True) for m in MODES}, strength={m: torch.ones((), dtype=torch.float64, device=dev, requires_grad=True) for m in MODES})
    unit = float(h.abs().max())
    def solve(params, loss, steps):
        opt = torch.optim.LBFGS(params, lr=1, max_iter=steps, history_size=30, line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-12)
        def closure(): opt.zero_grad(); l = loss(); l.backward(); return l
        opt.step(closure); return float(loss())
    scaled = lambda: dict(p, sensor={m: p['sensor'][m]*unit*1e2 for m in MODES})
    raw = {m: None for m in MODES}; best = (1e9,); bound = lambda v: v/v.norm().clamp_min(1e-9)*torch.tanh(v.norm())      # an edge can never return more than it gets
    for a0 in (1., -1.):                                        # the edge may keep or turn the sign: try all starting points, keep the best fit
        for s0 in (1., -1.):
            for m, v in (('A0', a0), ('S0', s0)): raw[m] = torch.tensor([v, .1], dtype=torch.float64, device=dev, requires_grad=True)
            for m in MODES: p['sensor'][m] = (1e-3*torch.randn(len(KNOTS), 2, dtype=torch.float64, device=dev)).requires_grad_()
            def loss(): p['edge'] = {m: bound(raw[m]) for m in MODES}; return ((M.healthy(scaled())[und]-h)/scale).square().mean()
            solve(list(p['sensor'].values()), loss, 100); a = solve([*p['sensor'].values(), *raw.values()], loss, 250); print('start', a0, s0, 'unexplained', round(a, 4), flush=True)
            if a < best[0]: best = (a, {m: v.detach().clone() for m, v in p['sensor'].items()}, {m: bound(v).detach() for m, v in raw.items()})
    p['sensor'], p['edge'] = best[1], best[2]
    parts = {n: M.scatter(d[3]) for n, d in data.items()}; ch = {n: (torch.tensor(OPT.und[d[0]], device=dev), torch.tensor(d[1]-d[2], device=dev)) for n, d in data.items()}; cs = torch.stack([torch.cat([c[OPT.freq[data[n][0]] == k] for n, (_, c) in ch.items()]).square().mean().sqrt() for k in range(5)])
    fixed = {k: {m: v.detach() for m, v in q.items()} for k, q in scaled().items() if k != 'strength'}
    solve(list(p['strength'].values()), lambda: sum(((M.time(M.field(parts[n], dict(fixed, strength=p['strength']), True))[u]-c)/cs[OPT.freq[data[n][0]]][:, None]).square().mean() for n, (u, c) in ch.items()), 100)
    f = dict(fixed, strength={m: v.detach() for m, v in p['strength'].items()}); H0 = M.healthy(f)[und]; rep = dict(healthy_signal_explained={}, defect_change={}, edge_factor={m: abs(complex(*f['edge'][m].tolist())) for m in MODES}, defect_strength={m: float(f['strength'][m]) for m in MODES}, note='explained = 1 - squared error / squared signal; 1 is perfect, 0 is no better than silence')
    for k in range(5): i = OPT.freq[o] == k; rep['healthy_signal_explained'][f'{KHZ[k]} kHz'] = explained(h[i], H0[i])
    rms = lambda v: float(v.square().mean().sqrt())
    for n, (u, c) in ch.items():
        s = M.change(data[n][3], f)[u]; hh = torch.tensor(data[n][2], device=dev); rep['defect_change'][n] = {f'{KHZ[k]} kHz': dict(explained=explained(c[i], s[i]), size_physics=rms(c[i])/rms(hh[i]), size_artificial=rms(s[i])/rms(H0[i])) for k in range(5) for i in [OPT.freq[data[n][0]] == k]}
        env = lambda v: torch.fft.ifft(torch.fft.fft(v)*torch.tensor(np.r_[1, np.full(T//2-1, 2), 1, np.zeros(T//2-1)], device=dev)).abs(); first = lambda v: (env(v) > .2*env(v).amax(1, keepdim=True)).float().argmax(1)*DT*1e6
        d = (first(s)-first(c)).cpu().numpy(); rep['defect_change'][n]['first_echo_time_difference_us'] = dict(median=float(np.median(d)), middle_half=[float(np.quantile(d, q)) for q in (.25, .75)]); d = (first(M.healthy(f)[u])-first(hh)).cpu().numpy(); rep['healthy_first_arrival_difference_us'] = dict(median=float(np.median(d)), middle_half=[float(np.quantile(d, q)) for q in (.25, .75)])
    save_torch(FIT, {k: {m: v.cpu() for m, v in q.items()} for k, q in f.items()}); return rep


def load_fit(device='cuda'): return {k: {m: v.to(device) for m, v in q.items()} for k, q in torch.load(FIT, weights_only=True).items()}


if __name__ == '__main__':
    import json
    from .common import Guard, RESULTS, main
    def run():
        with Guard('fit artificial signal maker'): r = fit(); save_json(RESULTS/'signal_maker_fit.json', r); print(json.dumps(r, indent=1))
    main(run)
