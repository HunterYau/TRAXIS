"""Real-world differences between two plates, with new random values every time a plate is used (asked for by the user on 2026-12-28). Switched on with settings differences.on; without it nothing changes.

Every scan is one of three kinds: 40% like two plates from one sheet (small), 40% medium, 20% strong. The tested and the healthy plate each get their own values:
  thickness   the difference is up to 0.01 / 0.05 / 0.10 mm (small / medium / strong); besides, both plates share up to 0.05 mm against the simulation
  direction   both share up to 1.5%; the difference is up to 0.1 / 0.3 / 0.5%
  PZTs        every PZT has separate errors for S0 and A0: strength up to 1.5 / 3 / 5%, timing up to 0.01 / 0.03 / 0.05 us. They stand for tilted glue and gaps
  crosstalk   up to 5 / 15 / 30% of the usual peak, own share for every path
  edges       every reflection up to 5 / 15 / 30% weaker, own share for every edge
  pulse       slightly other strength and phase inside the band of the burst: up to 1 / 3 / 6% (rad) at a fifth of the burst frequency beside the middle (a burst has 5 periods)
  noise       up to 1.2 / 1.5 / 2.5 times as strong, and mains hum up to 2 / 5 / 10% of the usual signal strength
Everything the AI practised before (glue, position, temperature, strength, ...) stays in and comes on top.

The physics is that of differences.py, with its approximations, for many scans at once. The correction (unequal.py) uses the same calculated effects for thickness and direction: a test with them is too kind."""
import math

import numpy as np
import torch

from .core import DT, OPT, THICK, seed_of
from .differences import MIXES, Waves

LEVELS = ('small', 'medium', 'strong'); ROLES = ('tested', 'healthy'); HUM = 50.
LONG = 3000          # samples of the inverse FFT for the changes: 600 us


def on(settings): return bool((settings.get('differences') or {}).get('on', False))


class Draw:
    """Random differences for training, from settings['differences']."""

    def __init__(self, settings, device='cuda'): self.c = settings['differences']; self.d = device

    def __call__(self, b, gen, names=None):
        """Values for b scans. names (plate, draw): always the same values for this name, and `gen` stays untouched."""
        if names is not None: gen = torch.Generator(self.d).manual_seed(seed_of('differences', *names))
        c = self.c; R = lambda *n: torch.rand(b, *n, device=self.d, generator=gen); U = lambda *n: 2*R(*n)-1; level = torch.multinomial(torch.tensor(c['mix'], device=self.d), b, True, generator=gen); at = lambda k, n=0: torch.tensor(c[k], device=self.d)[level].reshape(-1, *[1]*n); half = lambda v: (v/2, -v/2)
        t, a = U()*c['shared_thickness_mm'], U()*c['shared_direction']; dt, da = U()*at('thickness_mm'), U()*at('direction'); out = dict(level=level)
        for role, x, y in zip(ROLES, half(dt), half(da)): out[role] = dict(thickness=t+x, direction=a+y, strength=U(8, 2)*at('pzt_strength', 2), delay=U(8, 2)*at('pzt_delay_us', 2), crosstalk=R(56)*at('crosstalk', 1), edges=R(4)*at('edges', 1), pulse=U(3)*at('pulse', 1))
        out = dict(out, noise=1+R()*(at('noise')-1), hum=U(280, 2)*at('hum', 2))
        if c.get('small_without'): none = (level == 0) & (R() < c['small_without']); keep = lambda v: v*(~none).reshape(-1, *[1]*(v.dim()-1)); out = dict(out, none=none, noise=1+keep(out['noise']-1), hum=keep(out['hum']), **{q: {k: keep(v) for k, v in out[q].items()} for q in ROLES})          # this share of the small kind has no extra differences at all
        return out


def fixed(numbers, device='cuda'):
    """The same form from given numbers of one scan: {role: {name: value}}; what is not named is zero."""
    put = lambda v, *n: torch.as_tensor(np.asarray(v, float), dtype=torch.float32, device=device).expand(1, *n) if n else torch.tensor([float(v)], device=device); size = dict(thickness=(), direction=(), strength=(8, 2), delay=(8, 2), crosstalk=(56,), edges=(4,), pulse=(3,)); return dict({r: {k: put(numbers[r].get(k, 0.), *n) for k, n in size.items()} for r in ROLES}, noise=put(numbers.get('noise', 1.)), hum=put(numbers.get('hum', 0.), 280, 2))


class Signals:
    """Stands in for Pool.signals when a scan has differences: many scans at once, every path of a scan only once."""

    def __init__(self, pool):
        from scipy.interpolate import CubicSpline
        self.p = pool; g = self.g = pool.glue; w = self.w = Waves(pool.d); d = self.d = pool.d; put = lambda v, t=torch.float32: torch.tensor(np.asarray(v), dtype=t, device=d); first = np.round(w.f*1800e-6).astype(int); few = first % 3 == 0; self.few = put(np.flatnonzero(few), torch.long); self.bins = put(first[few]//3, torch.long); self.f = put(w.f); self.f3 = put(w.f[few], torch.float64); self.knots = put(w.f, torch.float64); self.k = put(np.stack([CubicSpline(w.f, k).c for k in w.k]), torch.float64); self.cut = [int(np.searchsorted(w.L, far)) for far in (2600., 2600., 2600., 2600., 1560.)]
        o = torch.arange(280, device=d); pair = g.pair.cpu().numpy(); self.first = torch.tensor([int(np.flatnonzero(pair == q)[0]) for q in range(56)], device=d); self.a, self.b = (torch.tensor(OPT.sensors[v[self.first.cpu().numpy()]], dtype=torch.float32, device=d) for v in (OPT.tx, OPT.rx)); H = g.bursts(g.H[0, g.pair[o]], o).abs().amax(1); burst = g.bursts(torch.ones(280, 807, dtype=torch.complex64, device=d)*g.window, o); usual = torch.stack([H[g.freq == f].median() for f in range(5)]); self.burst = (burst/burst.abs().amax(1, keepdim=True)*usual[g.freq][:, None])[torch.tensor([int(np.flatnonzero(OPT.freq == f)[0]) for f in range(5)], device=d)]
        self.old = [torch.polar(torch.ones((), device=d), -torch.remainder(self.wave(i, torch.zeros(1, device=d))[0][:, None]*w.Lt[None, :self.cut[i]].double(), 2*math.pi).float()) for i in range(5)]; from .core import KHZ
        self.middle = torch.tensor(KHZ, device=d)*1e3

    def wave(self, i, thickness):
        """Wave numbers [S, F] of plates that are `thickness` [S] mm thicker, for mix number i."""
        e = thickness.double()[:, None]/THICK; at = self.f3[None]*(1+e); j = torch.bucketize(at, self.knots).sub(1).clamp(0, len(self.knots)-2); u = at-self.knots[j]; c = self.k[:, :, j]; k = ((c[:, 0]*u+c[:, 1])*u+c[:, 2])*u+c[:, 3]; return ((1-MIXES[i])*k[0]+MIXES[i]*k[1])/(1+e)

    def travel(self, P, mix, s, n, factor, turn, block=384):
        """What thickness, direction and edges change in parts P [N, 807] of scans s [N]. mix [N]: number of the mix of S0 and A0. factor, turn [N, distances] from Waves.ways. -> [N, F]"""
        out = torch.zeros(len(P), len(self.f3), dtype=torch.complex64, device=self.d); far = self.w.Lt
        for i in mix.unique().tolist():
            m = self.cut[i]; k = self.wave(i, n['thickness']); base = torch.remainder(k[:, :, None]*far[None, None, :m].double(), 2*math.pi).float(); k = k.float()
            for q in (mix == i).nonzero()[:, 0].split(block): A = P[q] @ self.w.there[MIXES[i]][:, :m]; t = -n['direction'][s[q]][:, None]*turn[q, :m]; E = torch.polar(factor[q, :m][:, None].expand(-1, len(self.f3), -1), -(base[s[q]]+k[s[q]][:, :, None]*t[:, None])); out[q] = torch.bmm(E, A[:, :, None])[:, :, 0]-A @ self.old[i].T
        return out

    def error(self, n, s, pzt):
        """[N, 2, 807]: own strength and delay of S0 and A0 at one PZT."""
        return torch.polar(n['strength'][s, pzt].exp()[:, :, None].expand(-1, -1, 807), -2e-6*math.pi*self.f*n['delay'][s, pzt][:, :, None])

    def healthy(self, key, um, moved, n, s, p):
        g = self.g; o = self.first[p]; a, b = g.tx[o], g.rx[o]; H, new, there = g.healthy_response(key[s], s, o, um, moved); both = g.T.send(um)[s, a]*g.T.receive(um)[s, b]; P = both*g.X[p] if moved is None else both*(g.moves.X[p]+g.moves.healthy(g, key[s], p, moved[s, a], moved[s, b])); rest = there-P.sum(1); P = P*self.error(n, s, a)*self.error(n, s, b); f, c = self.w.ways(self.a[p], self.b[p], None, n['edges'][s]); full = lambda i: torch.full_like(s, i); return H, new, rest+P.sum(1), sum(self.travel(v, full(i), s, n, f, c) for v, i in ((P[:, 0], 0), (P[:, 1], 4), (rest, 2)))

    def recordings(self, whole, change, n, own, back, option, samples):
        """Sum of the signal as simulated [N, 807] and its change [N, F] -> [R, samples], with the pulse shape of the scan."""
        g = self.g; mid = self.middle[g.freq[option]][:, None]; u = ((self.f[None]-mid)/(mid/5)).clamp(-2, 2); v = n['pulse'][own]; shape = torch.polar((v[:, :1]*u+v[:, 1:2]*(u*u-.1)).clamp(-.5, .5).exp(), v[:, 2:]*u*u); y = g.bursts(whole[back]*shape, option); z = torch.zeros(len(option), LONG//2+1, dtype=torch.complex64, device=self.d); z[:, self.bins] = change[back]*shape[:, self.few]*g.S[g.freq[option]][:, self.few]; y[:, :min(samples, LONG)] += torch.fft.irfft(z, LONG)[:, :samples]; return y

    @torch.no_grad()
    def __call__(self, who, own, option, x, damaged=True):
        """As Pool.signals: healthy part and hole part of the tested plate, healthy scan of the other plate."""
        g = self.g; N = x['differences']; code, back = torch.unique(own*56+g.pair[option], return_inverse=True); s, p = code//56, code % 56; key = self.p.key[who]; (ut, uh), (mt, mh) = x['glue'], (tuple(v['position'] for v in (x['new'], x['old'])) if x['exact'] else (None, None)); n, z = N['tested'], N['healthy']; size = g.samples; o = self.first[p]; a, b = g.tx[o], g.rx[o]
        H, new, mine, change = self.healthy(key, ut, mt, n, s, p); there = self.recordings(mine, change, n, own, back, option, size); wire = lambda n: self.burst[g.freq[option]]*n['crosstalk'][own, g.pair[option]][:, None]
        if damaged:
            D = g.defect_response(who[s], s, o, ut, H, new); send, take = g.T.send(ut)[s, a], g.T.receive(ut)[s, b]; ea, eb = self.error(n, s, a), self.error(n, s, b); spots = self.p.spots[who][s]; f, c = self.w.ways(self.a[p], self.b[p], spots, n['edges'][s]); l1, l2 = ((v[p][:, None]-spots).norm(dim=2) for v in (self.a, self.b)); real = ~torch.isnan(l1); q = (1/(l1*l2)).nan_to_num(0.)*real; part = ((l2/(l1+l2)).nan_to_num(0.)*q).sum(1)/q.sum(1).clamp_min(1e-20); change = 0.
            for i in (0, 1):
                for j in (0, 1): P = g.window*send[:, i]*take[:, j]*g.G[who[s], (2*a+i)*16+2*b+j]; e = ea[:, i]*eb[:, j]; D = D+P*(e-1); share = torch.full_like(part, float(i)) if i == j else part if i == 0 else 1-part; change = change+self.travel(P*e, (share*4).round().long(), s, n, f, c)
            hole = self.recordings(D, change, n, own, back, option, size)
        else: hole = torch.zeros_like(there)
        _, _, other, change = self.healthy(key, uh, mh, z, s, p); return there+wire(n), hole, self.recordings(other, change, z, own, back, option, size)+wire(z)


def hum(x, own, option, time):
    """Mains hum of the new and the healthy recordings [R, 2, T], against the usual signal strength 1. The phase of every recording is random."""
    h = x['differences']['hum'][own, option]; turn = 1e3*h; return h[:, :, None].abs()*torch.sin(2*math.pi*HUM*time[None, None]+turn[:, :, None])
