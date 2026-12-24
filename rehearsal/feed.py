"""Turns recordings into model inputs on the GPU, the same way for training and for every check of the improved models.

* line_up: matches the healthy recording and the new one when waves run a little slower or faster, before subtracting.
* physics maps: the same four maps as reconstruction_ai.physics.physics_maps, made for many recordings at once.
* the extra inputs of the accuracy model (wave speeds, delays, material), as reconstruction_ai.accuracy_context makes them."""
import json
import math

import numpy as np
import torch

from adaptive_ai.score import SmoothTruth
from plate_recordings.core import load_config as saver_config
from plate_recordings.speeds import entries
from reconstruction_ai.uncertainty import predict

from .common import CFG, DT, KHZ, OPT, T
from .connect import KEYS, Judge
from .recon import OPTIONS, details, recording_order

PROPERTIES = dict(density_kg_m3=2700., young_modulus_pa=68.9e9, poisson_ratio=.33, source='simulator default values, not measured')


def physics_entry(): return entries(saver_config(), CFG['setup']['plate_mm'][2]/1000)['physics']


# ---------------------------------------------------------------- lining up
W0 = 2*math.pi*1e3*torch.tensor(KHZ, dtype=torch.float32); MID = 2.5e-3/torch.tensor(KHZ, dtype=torch.float32)     # carrier (rad/s), middle of the burst (s)


def analytic(y):
    s = torch.fft.fft(y.float()); n = y.shape[-1]; s[..., n//2+1:] = 0; s[..., 1:n//2] *= 2; return torch.fft.ifft(s)


def at_time(B, u):
    """Complex envelope B [R, T] (sample spacing DT, starting at u0 = 0) read at sample positions u [R, N]; outside: 0 and marked."""
    ok = (u >= 0) & (u <= B.shape[1]-1); i = u.clamp(0, B.shape[1]-1.001).floor().long(); w = u-i; return (B.gather(1, i)*(1-w)+B.gather(1, i+1)*w)*ok, ok


def same_burst(v, e, turn, mid, dt=DT):
    """Stretching time also stretches every burst a little (envelope by 1+e, inner waves by `turn` rad/s). The burst is known, so one filter
    turns all stretched bursts back into the original one. Without a speed change the filter is exactly 1."""
    x = (torch.arange(T, device=v.device)-T//2)[None]*dt; hann = lambda u: torch.where(u.abs() <= mid, torch.cos(math.pi*u/(2*mid))**2, 0.); spec = lambda y: torch.fft.fft(torch.fft.ifftshift(y, dim=1)); P0 = spec(hann(x)+0j); P1 = spec(hann(x/(1+e[:, None]))*torch.polar(torch.ones((), device=v.device), turn[:, None]*x)); r = 1e-3*P1.abs().square().amax(1, keepdim=True)
    return torch.fft.ifft(torch.fft.fft(v)*(P0*P1.conj()+r)/(P1.abs().square()+r))


def line_up(raw, base, freq, clock='new', biggest=.015):
    """raw, base [R, T] volts, freq [R] -> lined-up (raw, base), estimated slow-down [R] (0.01 = waves 1% slower than in the healthy recording).

    If waves are slower by e, a burst that arrived after the time t arrives after t(1+e), and its inner waves shift by e * carrier * r * t with
    r = group speed / phase speed. e and r are fitted per recording: first a grid, then least squares. Both wave types are in one recording
    and have different r, so the match can't be perfect. clock 'new': the healthy recording is changed; 'healthy': the new one is, so
    all arrival times fit the known wave speeds again."""
    d = raw.device; w0, mid = W0.to(d)[freq][:, None], MID.to(d)[freq][:, None]; t = torch.arange(T, device=d)*DT; scale = base.abs().amax(1, keepdim=True).clamp_min(1e-30); carry = torch.polar(torch.ones((), device=d), w0*(t-mid)); Y, B = analytic(raw/scale)*carry.conj(), analytic(base/scale)*carry.conj(); s = torch.arange(0, T, 8, device=d); ts = t[s][None]-mid; Ys = Y[:, s]
    def model(e, g): v, _ = at_time(B, (ts/(1+e[:, None])+mid)/DT); return v*torch.polar(torch.ones((), device=d), -g[:, None]*w0*ts)          # g = e * r
    fit = lambda m: (Ys.conj()*m).real.sum(1)/m.abs().square().sum(1).clamp_min(1e-20).sqrt(); best = torch.full((len(raw),), -1e9, device=d); e, g = torch.zeros(2, len(raw), device=d)
    for a in torch.linspace(-biggest, biggest, 61).tolist():
        v, _ = at_time(B, (ts/(1+a)+mid)/DT); n = v.abs().square().sum(1).clamp_min(1e-20).sqrt()
        for r in (.85, 1., 1.15, 1.3, 1.5, 1.7, 1.95): q = (Ys.conj()*v*torch.polar(torch.ones((), device=d), -a*r*w0*ts)).real.sum(1)/n; hit = q > best; best = torch.where(hit, q, best); e = torch.where(hit, a, e); g = torch.where(hit, a*r, g)
    h = 1e-5; lam = torch.full((len(raw),), 1e-3, device=d)
    for _ in range(8):
        m = model(e, g); D = torch.stack([(model(e+h, g)-m)/h, (model(e, g+h)-m)/h], 1); R = Ys-m; A = torch.einsum('rit,rjt->rij', D.conj(), D).real; b = torch.einsum('rit,rt->ri', D.conj(), R).real; A = A+torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2)*lam[:, None]+1e-12); x = torch.linalg.solve(A, b); ne, ng = (e+x[:, 0]).clamp(-1.2*biggest, 1.2*biggest), (g+x[:, 1]).clamp(-3*biggest, 3*biggest); better = (Ys-model(ne, ng)).abs().square().sum(1) < R.abs().square().sum(1); e, g = torch.where(better, ne, e), torch.where(better, ng, g); lam = torch.where(better, lam/5, lam*10)
    x = t[None]-mid
    if clock == 'new': v, _ = at_time(B, (x/(1+e[:, None])+mid)/DT); return raw, (same_burst(v*torch.polar(torch.ones((), device=d), -g[:, None]*w0*x), e, -g*w0[:, 0], mid)*carry).real*scale, e
    u = x*(1+e[:, None]); v, ok = at_time(Y, (u+mid)/DT); back = 1/(1+e)-1; y = (same_burst(v*torch.polar(torch.ones((), device=d), g[:, None]*w0*u), back, g*(1+e)*w0[:, 0], mid)*carry).real*scale; return torch.where(ok, y, base), base, e


# ---------------------------------------------------------------- inputs
class Feed:
    def __init__(self, link, maps=False, accuracy=False, lined_up=False, clock='healthy', wave=None):
        """link: connect.Linked (scales, sensor table). wave: 'S0' or 'A0' instead of the wave type stored with the plates (comparison only)."""
        self.link = link; d = self.d = link.device; self.maps = maps; self.accuracy = accuracy; self.lined_up = lined_up; self.clock = clock; self.freq = link.freq
        if maps or accuracy:
            c = saver_config(); c['wave_speeds']['physics_mode_used'] = wave or c['wave_speeds']['physics_mode_used']; p = entries(c, CFG['setup']['plate_mm'][2]/1000)['physics']; self.entry = p; g = lambda k: torch.tensor([p[k][str(q*1000)] for q in KHZ], dtype=torch.float64); self.speed, self.delay = g('group_velocity_m_s').to(d), g('packet_delay_s').to(d)
            a = (torch.arange(128, dtype=torch.float64)+.5)*500/128; s = torch.tensor(OPT.sensors, dtype=torch.float64); far = torch.stack([torch.hypot(a[None]-x, a[:, None]-y).flatten() for x, y in s]); path = far[OPT.tx]+far[OPT.rx]; f = torch.tensor(OPT.freq); pos = (path/1e3/self.speed.cpu()[f][:, None]+self.delay.cpu()[f][:, None])/DT
            self.ok = ((pos >= 0) & (pos <= T-1)).to(d); i = pos.clamp(0, T-1.001).floor(); self.at = i.to(torch.int16).to(d); self.part = (pos.clamp(0, T-1)-i).float().to(d); beta = p['rapid_beta']; self.weight = ((beta-path/(s[OPT.tx]-s[OPT.rx]).norm(dim=1)[:, None])/(beta-1)).clamp(0, 1).float().to(d); t = torch.arange(T)*DT; self.window = ((t >= p['correlation_window_s'][0]) & (t <= p['correlation_window_s'][1])).to(d)
        if accuracy:
            from reconstruction_ai.accuracy_context import attach_accuracy_context
            from reconstruction_ai.model import ModelConfig
            one = dict(context=link.ctx[1, :1][None].cpu(), observed=torch.ones(1, 1, dtype=torch.bool)); self.physical = attach_accuracy_context(one, dict(material='aluminium', material_properties=PROPERTIES, domain_type='simulation', observable='voltage_v', physics=self.entry), ModelConfig(architecture='accuracy', accuracy_version=2, output_size=128, physics_mode='both'))['physical_context'].to(d)

    @torch.no_grad()
    def signals(self, raw, base, option):
        """Volts -> [R, 2, T] and the similarity change per recording (needs both signals, so it is made here). base None = no healthy recordings."""
        self.slower = None
        if base is not None and self.lined_up: raw, base, self.slower = line_up(raw, base, self.freq[option], self.clock)
        x = self.link.inputs(raw, base, option); di = None
        if self.maps and base is not None: a, b = raw[:, self.window].double(), base[:, self.window].double(); a, b = a-a.mean(1, keepdim=True), b-b.mean(1, keepdim=True); di = (1-((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-300)).clamp(-1, 1)).float()
        return x, di

    @torch.no_grad()
    def parts(self, x, di, option, chunk=400):
        """Every recording's own share of the maps: echo strength, valid cells, similarity change, coverage: 4 x [R, cells]."""
        out = []
        for j in range(0, len(x), chunk): o = option[j:j+chunk]; env = analytic(x[j:j+chunk, 1]).abs(); i = self.at[o].long(); w = self.part[o]; k = self.ok[o]; e = (env.gather(1, i)*(1-w)+env.gather(1, i+1)*w)*k; out.append((e, k.float(), di[j:j+chunk, None]*self.weight[o], self.weight[o]))
        return [torch.cat(v) for v in zip(*out)]

    @staticmethod
    def join(total, n):
        """Sums over recordings [4 x (B, cells)] and numbers of recordings [B] -> maps [B, 4, 128, 128]."""
        e, k, r, c = total; n = n[:, None].clamp_min(1); return torch.stack([torch.where(k > 0, e/k.clamp_min(1), 0.), k/n, r/n, c/n], 1).reshape(-1, 4, 128, 128)

    def extras(self, option, mask):
        """Accuracy model inputs for option numbers [B, M] and mask."""
        f = self.freq[option]; b, m = option.shape; clock = torch.zeros(b, m, 2, dtype=torch.float64, device=self.d); clock[..., 0] = DT; return dict(physical_context=self.physical.expand(b, -1), group_velocity_m_s=(self.speed[f]*mask).float(), phase_velocity_m_s=torch.zeros(b, m, device=self.d), packet_delay_s=self.delay[f]*mask, velocity_valid=mask, clock_s=clock)


@torch.no_grad()
def maps_for(models, feed, x, di, sets, healthy=True, most=1200):
    """Maps of many subsets of ONE plate's 280 prepared recordings. Same prediction code and output names as connect.Linked."""
    d = feed.d; out = [None]*len(sets); order = sorted(range(len(sets)), key=lambda i: len(sets[i])); every = torch.arange(280, device=d); P = feed.parts(x, di, every) if feed.maps and healthy else None
    while order:
        m = len(sets[order[-1]]); q = [order.pop() for _ in range(min(len(order), max(1, most//m)))]; b = len(q); o = torch.zeros(b, m, dtype=torch.long, device=d); mask = torch.zeros(b, m, dtype=torch.bool, device=d)
        for j, i in enumerate(q): s = sets[i]; o[j, :len(s)] = torch.tensor(s, device=d); mask[j, :len(s)] = True
        obs = dict(signals=x[o]*mask[..., None, None], context=feed.link.ctx[int(healthy), o]*mask[..., None], observed=mask, thickness_mm=torch.full((b,), 3.175, device=d))
        if feed.maps:
            if P is None: obs['physics_maps'] = torch.zeros(b, 4, 128, 128, device=d)
            else: S = torch.zeros(b, 280, device=d).scatter_add_(1, o, mask.float()); obs['physics_maps'] = feed.join([S@p for p in P], mask.sum(1))
        if feed.accuracy: obs.update(feed.extras(o, mask))
        p = predict(models, obs); r = dict(zip(KEYS, (p['footprint'][:, 0], p['depth_mm'][:, 0], p['conditional_depth_mm'][:, 0], p['total_variance_mm2'][:, 0])))
        for j, i in enumerate(q): out[i] = {k: v[j] for k, v in r.items()}
    return {k: torch.stack([v[k] for v in out]) for k in KEYS}


def judge(models, feed, P, counts=(3, 10, 35, 70), modes=('all', 'P1', 'P1P2'), repeats=1, guard=None, plates=None, slower=None, keep=None, healthy=True):
    """Like recon.judge_split (same recordings, noise, order and scoring), for any model. slower [plates, 280 signals]: recordings made with other wave speeds."""
    rows = []
    for i in plates if plates is not None else range(len(P)):
        J = Judge(P.defects[i]); S = SmoothTruth(CFG, P.defects[i], P.dev); raw, base = P.fixed(i, 0, **({} if slower is None else dict(stretched=(slower[i].to(P.dev).float(), 0.)))); x, di = feed.signals(raw, base if healthy else None, torch.arange(280, device=P.dev)); jobs = []
        for mode in modes:
            for r in range(repeats): o = recording_order(P.ids[i], mode, r); jobs += [(mode, r, n, o[:n]) for n in counts if n <= len(o)]
        m = maps_for(models, feed, x, di, [s for *_, s in jobs], healthy); sm = S.score(S.sums_of_maps(m['probability'], m['loss']))
        for h, (mode, r, n, _) in enumerate(jobs): rows.append(dict(plate=P.ids[i], index=i, defects=len(P.defects[i]), senders=mode, repeat=r, count=n, smooth=float(sm[h]), **J(m, h), **details(J, m, h)))
        if keep is not None: h = next(h for h, q in enumerate(jobs) if q[:3] == ('all', 0, 35)); keep[P.ids[i]] = {k: m[k][h].half().cpu() for k in ('probability', 'loss', 'variance')}
        if guard: guard.check()
    return rows
