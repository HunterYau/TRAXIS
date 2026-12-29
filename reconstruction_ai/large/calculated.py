"""Differences between the new plate and the plate of the healthy scan, with calculated signals for the PZT positions and the glue.

The simulator's tools say how every healthy recording changes when a PZT sits a little beside its place or has thicker glue (positions.py, glue.py). Here these changes are fitted to the direct S0 and A0
waves of all recordings of a scan at once, together with the strength and delay of every PZT and one change of the wave speeds. Then the whole change, reflections from the edges included, is added to the
healthy recordings, so subtracting takes it out.

Unknown per PZT: the difference in x and in y between the two plates, and two numbers for the glue. Positions measured by hand can be the starting point, as sure as the ruler (other_plate.measured_error_mm).
The calculated healthy signals are first lined up with the measured healthy scan (one change of speed, one fading per scan, one strength and phase per recording), because a real plate is never exactly the
simulated one. True positions are never used here."""
import math

import numpy as np
import torch

from .core import DT, HERE, KHZ, OPT, T
from .glue import PAIR, Glue, Table
from .positions import Exact
from .sensors import A0, S0, Sensors

ONE, AT = 133, 62+54          # unknowns: 62 strengths, 54 delays, 16 positions (mm), 16 glue, 1 speed (%)


def world(device='cuda'):
    """Healthy recordings of the simulated plate, and their changes per mm (sender x, y, receiver x, y) and per usual glue difference (sender 2 numbers, receiver 2). -> [280, T], [280, 8, T] volts"""
    z = np.load(HERE/'glue_tables/move.npz'); q = [int(np.flatnonzero(np.isclose(z['burst_hz'], k*1e3))[0]) for k in KHZ]; G = Glue([dict(response=z['response'].astype(np.complex64), burst=z['burst_filter'][q].astype(np.complex64), window=np.ones(z['response'].shape[1], np.float32), scale=float(z['scale']), frequency_hz=z['frequency_hz'])], 0, T, torch.ones(5), device); E = Exact(device); o = torch.arange(280, device=device); p = torch.tensor(PAIR, device=device)
    B = Table(device); u = torch.linspace(10, 60, 101, device=device); a = torch.stack([B.send(u).log(), B.receive(u).log()], 1); a = a-a.mean(0, keepdim=True); _, s, V = torch.linalg.svd(torch.view_as_real(a).flatten(1), full_matrices=False); v = torch.view_as_complex((V[:2]*s[:2, None]*(2/len(u))**.5).reshape(2, 2, 2, -1, 2).contiguous())          # two numbers describe the glue curves; 1 = the usual difference between two PZTs
    X = E.X[p]; C = [*E.slopes(E.back[p]).sum(2).unbind(1), *E.slopes(p).sum(2).unbind(1), *((X*v[k, 0]).sum(1) for k in (0, 1)), *((X*v[k, 1]).sum(1) for k in (0, 1))]; return G.bursts(G.H[0, p], o), torch.stack([G.bursts(c, o) for c in C], 1)


class Calculated(Sensors):
    def __init__(self, settings, device):
        """settings other_plate.position: 'signals' = estimated from the direct waves (starting from measured positions, if there are any); 'off' = as measured, or as planned."""
        from .prepare import analytic, carrier
        super().__init__(settings, device); self.fixed = settings['other_plate']['position'] == 'off'; f = self.f; _, _, _, carry = carrier(f, T); H, C = world(device); top = H.abs().amax(1, keepdim=True); self.H = analytic(H/top)*carry.conj(); self.C = torch.stack([analytic(c/top)*carry.conj() for c in C.unbind(1)], 1)
        two = settings['C']['between_two_plates']; even = 3**-.5; size = lambda *v: torch.cat([torch.full((k,), 1/max(s, .01)**2, device=device) for k, s in v]); self.own_s = size((1, .1), (16, math.hypot(two['sensor_strength']*even, settings['every_example']['sensor_strength_sd'])), (40, two['by_frequency_strength']), (5, .01)); self.own_t = size((1, .1), (8, two['sensor_delay_us']*even), (40, two['by_frequency_delay_us']), (5, .01))          # without glue, which has numbers of its own here
        n = 280; r = torch.arange(n, device=device); J = torch.zeros(n, 11, ONE+16, device=device); J[:, 0, :62] = self.strength; J[:, 1, 62:AT] = self.delay; J[:, 2, -1] = 1.
        for k in (0, 1): J[r, 3+k, AT+2*self.tx+k] = 1; J[r, 5+k, AT+2*self.rx+k] = 1; J[r, 7+k, AT+16+2*self.tx+k] = 1; J[r, 9+k, AT+16+2*self.rx+k] = 1
        self.J = J

    def like_base(self, B, o, own, S, M, row):
        """Lines the calculated healthy signals up with the measured healthy scan -> change of speed and fading per scan, strength and phase per recording."""
        from .prepare import carrier
        d = self.d; f = self.f[o]; top = min(M, self.top); far = lambda v: torch.zeros(S*M, *v.shape[1:], dtype=v.dtype, device=d).index_copy_(0, row, v); w = torch.zeros(S*M, device=d); w[row] = 1.; n = w.reshape(S, M).cumsum(1); w = (w.reshape(S, M)*(n <= top)); g = torch.zeros(S*M, dtype=torch.long, device=d); g[row] = f; e, fade = self.whole(far(B)[:, ::8], far(self.H[o]), g, w, S, M, None); w0, mid, x, _ = carrier(f, T); y = self.like_new(self.H[o], f, e[own], torch.zeros(len(o), 1, device=d), fade[own], x, w0, mid)
        return e, fade, (y.conj()*B).sum(1)/y.abs().square().sum(1).clamp_min(1e-20)

    def changes(self, o, own, place, glue):
        """How much of the 8 calculated changes every recording has [R, 8]."""
        a, b = self.tx[o], self.rx[o]; p, g = place.reshape(-1, 8, 2), glue.reshape(-1, 8, 2); return torch.cat([p[own, a], p[own, b], g[own, a], g[own, b]], 1)

    def with_changes(self, B, o, own, line, c):
        """Healthy envelopes B plus the calculated changes."""
        from .prepare import carrier
        k = self.changes(o, own, line['place'], line['glue']); A = torch.cat([torch.einsum('rk,rkt->rt', k[q].to(self.C.dtype), self.C[o[q]]) for q in torch.arange(len(o), device=self.d).split(600)]); w0, mid, x, _ = carrier(self.f[o], T); return B+c[:, None]*self.like_new(A, self.f[o], line['sim_slower'][own], torch.zeros(len(o), 1, device=self.d), line['sim_fade'][own], x, w0, mid)

    def version(self, B, option, own, line, group, phase, x, w0, mid, carry): return super().version(B, option, own, dict(line, place=0*line['place']), group, phase, x, w0, mid, carry)

    def together(self, Y, B, o, own, row, S, M, line, group, phase, guess, sure, w0, mid, x, carry):
        """All numbers of a scan at once (Gauss-Newton), from two windows per recording: the direct S0 and the direct A0 wave, each with its own weight."""
        from .prepare import analytic
        c, d = self.c, self.d; far = self.far[o][:, None]; f = self.f[o]; r = torch.arange(len(o), device=d); x8 = x[:, ::8]; quiet = c['noise']**2*Y.abs().square().mean(1); J = self.J[o]; e0, fade0, like = self.like_base(B, o, own, S, M, row); K = J.shape[2]
        mean = torch.cat([torch.zeros(S, AT, device=d), guess, torch.zeros(S, 16, device=d), 100*line['slower'][:, None]], 1).double(); prior = torch.cat([self.own_s[None].expand(S, -1), self.own_t[None].expand(S, -1), sure, torch.ones(S, 16, device=d), torch.full((S, 1), self.prior_e, device=d)], 1).double(); th = mean.clone(); th[:, :62], th[:, 62:AT] = line['strength'], line['delay']; Z = Y[:, ::8]
        def numbers(th): th = th.float(); return dict(slower=th[:, -1]/100, late=th[:, 62]*1e-6, fade=line['fade'], strength=th[:, :62], delay=th[:, 62:AT], place=th[:, AT:AT+16], glue=th[:, AT+16:AT+32], sim_slower=e0, sim_fade=fade0)
        v = group[own]/(1+line['slower'][own])[:, None, None]; s, a = (far/v[r, k, f][:, None]-mid for k in (S0, A0)); long = 2*mid*c['second_wave_periods']/5; edge = lambda t, lo, hi: ((t-lo)/3e-6+.5).clamp(0, 1)*((hi-t)/3e-6+.5).clamp(0, 1); W = torch.stack([edge(x8, s, torch.minimum(s+c['first_wave_us']*1e-6, a.clamp_min(s+15e-6))), edge(x8, a, a+long)], 1); W[:, 1] *= 1-W[:, 0]
        P = (W*Z.abs().square()[:, None]).sum(2); there = P > 1e-12; P = P.clamp_min(1e-12); low = quiet[:, None]*W.sum(2)/P; one = torch.ones((), device=d); i0 = 1j*w0
        for _ in range(c['rounds']+1):
            q = numbers(th); y, _, _ = self.version(self.with_changes(B, o, own, q, like), o, own, q, group, phase, x, w0, mid, carry); y = analytic(y)*carry.conj(); dy = torch.gradient(y, spacing=DT, dim=1)[0][:, ::8]; y = y[:, ::8]; left = Z-y
            e = ((1+e0)*(1+q['slower'])-1)[own][:, None]; u = ((x8/(1+e)+mid)/DT).clamp(0, T-1.001); i = u.long(); z = (u-i)[:, None]; k = torch.arange(8, device=d)[None, :, None]; C = self.C[o[:, None, None], k, i[:, None]]*(1-z)+self.C[o[:, None, None], k, i[:, None]+1]*z
            size = like*torch.polar((self.strength[o]*q['strength'][own]).sum(1).exp(), -w0[:, 0]*(self.delay[o]*q['delay'][own]).sum(1)*1e-6); C = C*(size[:, None]*torch.exp((fade0+q['fade'])[own][:, None]*(x8+mid)/(T*DT))*torch.polar(one, -w0*e*x8/(1+e)))[:, None]
            D = torch.cat([torch.stack([y, -(dy+i0*y)*1e-6, -(dy+i0*y)*x8*1e-2], 1), C], 1)
            miss = (W*left.abs().square()[:, None]).sum(2)/P; m = torch.full((S*M, 2), torch.nan, device=d); m[row] = torch.where(there, miss, torch.nan); usual = m.reshape(S, -1).nanmedian(1).values.nan_to_num(1.)[own][:, None]+low+1e-4; u = there*c['evidence']/(usual*(1+miss/usual))/P
            weigh = (D*torch.einsum('rk,rkt->rt', u, W)[:, None]).conj(); G, b = torch.einsum('rat,rbt->rab', weigh, D).real.double(), torch.einsum('rat,rt->ra', weigh, left).real.double(); JJ = torch.zeros(S*M, 11, K, device=d, dtype=torch.float64); GJ = torch.zeros_like(JJ); JJ[row] = J.double(); GJ[row] = G@J.double(); bb = torch.zeros(S*M, 11, 1, device=d, dtype=torch.float64); bb[row] = b[..., None]
            JT = JJ.reshape(S, -1, K).transpose(1, 2); A = JT@GJ.reshape(S, -1, K)+torch.diag_embed(prior); th = th+torch.linalg.solve(A, (JT@bb.reshape(S, -1, 1))[..., 0]-prior*(th-mean))
        return numbers(th)

    def __call__(self, raw, base, option, own, line, group, phase):
        """Flat [R, T] volts -> the healthy recordings as the PZTs of the new plate would have recorded them."""
        from .prepare import analytic, at_time, carrier
        f = self.f[option]; w0, mid, x, carry = carrier(f, T); scale = base.abs().amax(1, keepdim=True).clamp_min(1e-30); B = analytic(base/scale)*carry.conj(); y = self.like_new(self.H[option], f, line['sim_slower'][own], torch.zeros(len(f), 1, device=self.d), line['sim_fade'][own], x, w0, mid); c = (y.conj()*B).sum(1)/y.abs().square().sum(1).clamp_min(1e-20)
        y, _, _ = self.version(self.with_changes(B, option, own, line, c), option, own, line, group, phase, x, w0, mid, carry); _, ok = at_time(B, (x/(1+line['slower'][own])[:, None]+mid)/DT); return torch.where(ok, y*scale, raw)


class Held(Sensors):
    """Positions are not estimated from the signals (other_plate.position "off"). Without measured positions only strength, delay and speed are corrected, with the faster method of sensors.py: what is left
    is the same within 0.7% of the healthy signal. As soon as positions were measured, the calculated signals take their effect out."""
    fixed = True

    def __init__(self, settings, device): super().__init__(settings, device); self.settings = settings; self.exact = None

    def calculated(self): self.exact = self.exact or Calculated(self.settings, self.d); return self.exact

    def estimate(self, raw, base, option, mask, group, phase, start=None, places=None):
        known = places is not None and any(p is not None and not bool(torch.isnan(p).all()) for p in places); return self.calculated().estimate(raw, base, option, mask, group, phase, start, places) if known else super().estimate(raw, base, option, mask, group, phase, start)

    def __call__(self, raw, base, option, own, line, group, phase): return (self.calculated() if 'glue' in line else super()).__call__(raw, base, option, own, line, group, phase)


def corrector(settings, device):
    """The correction that fits the way position errors are made."""
    from .glue import on
    from .positions import method
    if method(settings) != 'exact' or not on(settings): return Sensors(settings, device)
    how = settings['other_plate']['position']; from . import unequal
    if how not in ('signals', 'off'): raise SystemExit('other_plate.position: signals or off')
    if unequal.on(settings):
        if how != 'signals': raise SystemExit('other_plate.plate_difference "thickness and direction" needs other_plate.position "signals"')
        return unequal.Unequal(settings, device)
    return (Calculated if how == 'signals' else Held)(settings, device)
