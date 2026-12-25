"""Turns recordings into model inputs on the GPU, the same way for training and for every check of the improved models.

* line_up: matches the healthy recording and the new one when waves run a little slower or faster, before subtracting.
* physics maps: the same four maps as reconstruction_ai.physics.physics_maps, made for many recordings at once.
* echo positions: where S0 and A0 echoes from every map cell would be in every recording (reconstruction_ai/arrivals.py).
* the extra inputs of the accuracy model (wave speeds, delays, material), as reconstruction_ai.accuracy_context makes them."""
import json
import math

import numpy as np
import torch

from adaptive_ai.score import SmoothTruth
from plate_recordings.core import load_config as saver_config
from plate_recordings.speeds import entries, material_of, table
from reconstruction_ai.uncertainty import predict

from .common import CFG, DT, KHZ, OPT, T
from .connect import KEYS, Judge
from .recon import OPTIONS, details, recording_order

PROPERTIES = dict(density_kg_m3=2700., young_modulus_pa=68.9e9, poisson_ratio=.33, source='simulator default values, not measured')


def physics_entry(): return entries(saver_config(), CFG['setup']['plate_mm'][2]/1000)['physics']


def echo_table(size, device):
    """Travel time sender -> cell -> receiver for S0 and A0 [280, 2, cells] and the middle of the burst [280, 2], both in samples. Known group speeds of the healthy plate."""
    e = entries(saver_config(), CFG['setup']['plate_mm'][2]/1000); v = torch.tensor([[e['wave_speeds']['modes'][m][str(k*1000)]['group_m_s'] for k in KHZ] for m in ('S0', 'A0')], dtype=torch.float64); f = torch.tensor(OPT.freq); wait = torch.tensor([e['physics']['packet_delay_s'][str(k*1000)] for k in KHZ], dtype=torch.float64)[f]/DT
    a = (torch.arange(size, dtype=torch.float64)+.5)*500/size; far = torch.stack([torch.hypot(a[None]-x, a[:, None]-y).flatten() for x, y in torch.tensor(OPT.sensors, dtype=torch.float64)]); path = (far[OPT.tx]+far[OPT.rx])/1e3; return (path[:, None]/v[:, f].T[..., None]/DT).float().to(device), wait[:, None].expand(-1, 2).float().to(device)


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


def envelopes(raw, base, w0, mid):
    d = raw.device; t = torch.arange(T, device=d)*DT; scale = base.abs().amax(1, keepdim=True).clamp_min(1e-30); carry = torch.polar(torch.ones((), device=d), w0*(t-mid)); return analytic(raw/scale)*carry.conj(), analytic(base/scale)*carry.conj(), t, scale, carry


def ratios(freq, device):
    """Group speed / phase speed of S0 and A0 for every recording: the saved wave speeds."""
    M = _RATIO.get('table')
    if M is None: c = saver_config(); q = table(material_of(c), c['wave_speeds']['thickness_m'], [k*1000 for k in KHZ]); M = _RATIO['table'] = torch.tensor([[q[m][str(k*1000)]['group_m_s']/q[m][str(k*1000)]['phase_m_s'] for k in KHZ] for m in ('S0', 'A0')], dtype=torch.float32)
    return M.to(device)[:, freq]


_RATIO = {}


def estimate(raw, base, freq, scans=1, centre=None, most=12, biggest=.015):
    """How much slower the waves are than in the healthy recordings, one number per scan [scans] (0.01 = 1% slower).

    raw, base [R, T]: the recordings of `scans` scans, one after the other and equally long. The temperature is the same for the whole scan,
    so all recordings (at most `most` per scan) are fitted together: the speed change that lets the healthy recordings explain the new
    ones best, with the known speeds of both wave types. centre [scans]: search only near this value (training knows it; saves time)."""
    d = raw.device; m = len(raw)//scans; n = min(m, most); keep = (torch.arange(scans, device=d)[:, None]*m+torch.arange(n, device=d)[None]).flatten(); f = freq[keep]; w0, mid = W0.to(d)[f][:, None], MID.to(d)[f][:, None]; Y, B, t, _, _ = envelopes(raw[keep], base[keep], w0, mid); s = torch.arange(0, T, 8, device=d); ts = t[s][None]-mid; Y = Y[:, s]; r = ratios(f, d); power = Y.abs().square().sum(1); one = torch.ones((), device=d)
    def left(E):
        """E [K, scans]: K tries at once."""
        k = len(E); e = E.repeat_interleave(n, 1).reshape(-1, 1); many = lambda q: q.repeat(k, *[1]*(q.dim()-1)); x, w, Z = many(ts), many(w0), many(Y); v, _ = at_time(many(B), (x/(1+e)+many(mid))/DT); S, A = (v*torch.polar(one, -e*many(q)[:, None]*w*x) for q in r); y = blend(Z, S, A, 19); return ((Z-y).abs().square().sum(1)/many(power).clamp_min(1e-20)).sqrt().reshape(k, scans, n).mean(2)
    def search(c, steps, h): J = left(c[None]+h*torch.arange(-steps, steps+1, device=d)[:, None]); i = J.argmin(0); return c+(i-steps)*h, J.gather(0, torch.stack([(i-1).clamp(0), i, (i+1).clamp(max=2*steps)]))
    e, _ = search(torch.zeros(scans, device=d), round(biggest/5e-4), 5e-4) if centre is None else search(centre.float(), 4, 5e-4); e, J = search(e, 4, 1e-4); a, b, c = J; return e+1e-4*(.5*(a-c)/(a-2*b+c).clamp_min(1e-9)).clamp(-.5, .5)


def blend(goal, S, A, width):
    """Mix of the S0 version and the A0 version that fits `goal` best around each moment."""
    D = S-A; k = torch.hann_window(2*width+1, periodic=False, device=S.device)[None, None]; smooth = lambda y: torch.nn.functional.conv1d(y[:, None], k/k.sum(), padding=width)[:, 0]
    return A+((smooth((D.conj()*(goal-A)).real)+.5*NOISE)/(smooth(D.abs().square())+NOISE)).clamp(0, 1)*D


def line_up(raw, base, freq, e, width=150):
    """raw, base [R, T] volts, freq [R], e [R] = speed change of the scan -> the healthy recording as it would look with the new wave speeds.

    Both wave types are corrected with their own known speeds. Which one is stronger at each moment is found by comparing the two corrected
    versions with the new recording over about 30 us. Without a speed change both versions are equal, so nothing can be fitted and no
    defect signal is lost. The new recording itself is never changed."""
    d = raw.device; w0, mid = W0.to(d)[freq][:, None], MID.to(d)[freq][:, None]; Y, B, t, scale, carry = envelopes(raw, base, w0, mid); one = torch.ones((), device=d); x = t[None]-mid; e = e[:, None]; v, ok = at_time(B, (x/(1+e)+mid)/DT)
    S, A = (same_burst(v*torch.polar(one, -e*q[:, None]*w0*x), e[:, 0], -e[:, 0]*q*w0[:, 0], mid) for q in ratios(freq, d)); return torch.where(ok, (blend(Y, S, A, width)*carry).real*scale, raw)


NOISE = 1e-5            # keeps the share at one half where the two versions hardly differ; in units of the strongest healthy signal squared


# ---------------------------------------------------------------- inputs
class Feed:
    def __init__(self, link, maps=False, accuracy=False, lined_up=False, wave=None, arrivals=False):
        """link: connect.Linked (scales, sensor table). wave: 'S0' or 'A0' instead of the wave type stored with the plates (comparison only)."""
        self.link = link; d = self.d = link.device; self.maps = maps; self.accuracy = accuracy; self.lined_up = lined_up; self.freq = link.freq; self.arrivals = arrivals; self.slower = None
        if arrivals: self.travel, self.wait = echo_table(64, d)
        if maps or accuracy:
            c = saver_config(); c['wave_speeds']['physics_mode_used'] = wave or c['wave_speeds']['physics_mode_used']; p = entries(c, CFG['setup']['plate_mm'][2]/1000)['physics']; self.entry = p; g = lambda k: torch.tensor([p[k][str(q*1000)] for q in KHZ], dtype=torch.float64); self.speed, self.delay = g('group_velocity_m_s').to(d), g('packet_delay_s').to(d)
            a = (torch.arange(128, dtype=torch.float64)+.5)*500/128; s = torch.tensor(OPT.sensors, dtype=torch.float64); far = torch.stack([torch.hypot(a[None]-x, a[:, None]-y).flatten() for x, y in s]); path = far[OPT.tx]+far[OPT.rx]; f = torch.tensor(OPT.freq); self.path = (path/1e3/self.speed.cpu()[f][:, None]/DT).float().to(d); self.start = (self.delay/DT).float()[self.freq]; beta = p['rapid_beta']; self.weight = ((beta-path/(s[OPT.tx]-s[OPT.rx]).norm(dim=1)[:, None])/(beta-1)).clamp(0, 1).float().to(d); t = torch.arange(T)*DT; self.window = ((t >= p['correlation_window_s'][0]) & (t <= p['correlation_window_s'][1])).to(d)
        if accuracy:
            from reconstruction_ai.accuracy_context import attach_accuracy_context
            from reconstruction_ai.model import ModelConfig
            one = dict(context=link.ctx[1, :1][None].cpu(), observed=torch.ones(1, 1, dtype=torch.bool)); self.physical = attach_accuracy_context(one, dict(material='aluminium', material_properties=PROPERTIES, domain_type='simulation', observable='voltage_v', physics=self.entry), ModelConfig(architecture='accuracy', accuracy_version=2, output_size=128, physics_mode='both'))['physical_context'].to(d)

    @torch.no_grad()
    def signals(self, raw, base, option, scans=1, centre=None):
        """Volts -> [R, 2, T] and the similarity change per recording (needs both signals, so it is made here). base None = no healthy recordings.
        scans: the recordings belong to this many scans, one after the other and equally long; each scan gets one speed change."""
        self.slower = None
        if base is not None and self.lined_up:
            f = self.freq[option]; self.slower = estimate(raw, base, f, scans, centre); base = line_up(raw, base, f, self.slower.repeat_interleave(len(raw)//scans))
        x = self.link.inputs(raw, base, option); di = None
        if self.maps and base is not None: a, b = raw[:, self.window].double(), base[:, self.window].double(); a, b = a-a.mean(1, keepdim=True), b-b.mean(1, keepdim=True); di = (1-((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)).clamp_min(1e-300)).clamp(-1, 1)).float()
        return x, di

    @torch.no_grad()
    def parts(self, x, di, option, slow=None, chunk=400):
        """Every recording's own share of the maps: echo strength, valid cells, similarity change, coverage: 4 x [R, cells].
        slow [R]: measured speed change of the scan (0.01 = 1% slower); echoes then arrive later."""
        out = []
        for j in range(0, len(x), chunk): o = option[j:j+chunk]; env = analytic(x[j:j+chunk, 1]).abs(); pos = self.path[o]*(1 if slow is None else 1+slow[j:j+chunk, None])+self.start[o][:, None]; k = pos <= T-1; i = pos.clamp(0, T-1.001).long(); w = pos.clamp(0, T-1)-i; e = (env.gather(1, i)*(1-w)+env.gather(1, i+1)*w)*k; out.append((e, k.float(), di[j:j+chunk, None]*self.weight[o], self.weight[o]))
        return [torch.cat(v) for v in zip(*out)]

    @staticmethod
    def join(total, n):
        """Sums over recordings [4 x (B, cells)] and numbers of recordings [B] -> maps [B, 4, 128, 128]."""
        e, k, r, c = total; n = n[:, None].clamp_min(1); return torch.stack([torch.where(k > 0, e/k.clamp_min(1), 0.), k/n, r/n, c/n], 1).reshape(-1, 4, 128, 128)

    @torch.no_grad()
    def physics(self, x, di, option, mask, slow=None):
        """x [B, M, 2, T], di [B, M], option [B, M], mask [B, M] -> maps [B, 4, 128, 128], a few recordings at a time to save GPU memory."""
        b, m = option.shape; tot = [torch.zeros(b, 128*128, device=self.d) for _ in range(4)]; r = mask.flatten().nonzero()[:, 0]
        for q in r.split(400):
            for a, p in zip(tot, self.parts(x.flatten(0, 1)[q], di.flatten()[q], option.flatten()[q], None if slow is None else slow[q//m])): a.index_add_(0, q//m, p)
        return self.join(tot, mask.sum(1))

    def observe(self, x, di, option, mask, has, slow=None):
        """Everything a design needs besides the recordings. has [B]: the plate has healthy recordings. slow [B]: measured speed change; without healthy recordings it is unknown, so 0 is used."""
        obs = {}; slow = torch.zeros(len(option), device=self.d) if slow is None else slow*has
        if self.maps: obs['physics_maps'] = self.physics(x, torch.zeros(option.shape, device=self.d) if di is None else di, option, mask, slow)*has[:, None, None, None]
        if self.arrivals: obs['echo_samples'] = (self.travel[option]*(1+slow)[:, None, None, None]+self.wait[option][..., None])*mask[..., None, None]
        if self.accuracy: obs.update(self.extras(option, mask)); obs['group_velocity_m_s'] = obs['group_velocity_m_s']/(1+slow)[:, None]
        return obs

    def extras(self, option, mask):
        """Accuracy model inputs for option numbers [B, M] and mask."""
        f = self.freq[option]; b, m = option.shape; clock = torch.zeros(b, m, 2, dtype=torch.float64, device=self.d); clock[..., 0] = DT; return dict(physical_context=self.physical.expand(b, -1), group_velocity_m_s=(self.speed[f]*mask).float(), phase_velocity_m_s=torch.zeros(b, m, device=self.d), packet_delay_s=self.delay[f]*mask, velocity_valid=mask, clock_s=clock)


@torch.no_grad()
def maps_for(models, feed, raw, base, sets, most=1200):
    """Maps of many subsets of ONE plate's 280 recordings (volts; base None = no healthy recordings). Every subset sees only its own recordings,
    also for lining up. Same prediction code and output names as connect.Linked."""
    d = feed.d; out = [None]*len(sets); order = sorted(range(len(sets)), key=lambda i: len(sets[i])); every = torch.arange(280, device=d); X = None if feed.lined_up and base is not None else feed.signals(raw, base, every); healthy = base is not None
    while order:
        m = len(sets[order[-1]]); q = [order.pop() for _ in range(min(len(order), max(1, most//m)))]; b = len(q); o = torch.zeros(b, m, dtype=torch.long, device=d); mask = torch.zeros(b, m, dtype=torch.bool, device=d); x = torch.zeros(b, m, 2, T, device=d); di = torch.zeros(b, m, device=d); slow = torch.zeros(b, device=d); has = torch.full((b,), healthy, device=d)
        for j, i in enumerate(q):
            s = torch.tensor(sets[i], device=d); n = len(s); o[j, :n] = s; mask[j, :n] = True; v, w = (X[0][s], X[1][s] if X[1] is not None else None) if X else feed.signals(raw[s], base[s], s); x[j, :n] = v
            if w is not None: di[j, :n] = w
            if not X: slow[j] = feed.slower
        obs = dict(signals=x, context=feed.link.ctx[int(healthy), o]*mask[..., None], observed=mask, thickness_mm=torch.full((b,), 3.175, device=d))
        obs.update(feed.observe(x, di, o, mask, has, slow))
        p = predict(models, obs); r = dict(zip(KEYS, (p['footprint'][:, 0], p['depth_mm'][:, 0], p['conditional_depth_mm'][:, 0], p['total_variance_mm2'][:, 0])))
        for j, i in enumerate(q): out[i] = {k: v[j] for k, v in r.items()}
    return {k: torch.stack([v[k] for v in out]) for k in KEYS}


def judge(models, feed, P, counts=(3, 10, 35, 70), modes=('all', 'P1', 'P1P2'), repeats=1, guard=None, plates=None, slower=None, keep=None, healthy=True, source=None):
    """Like recon.judge_split (same recordings, noise, order and scoring), for any model. slower [plates, 280 signals]: recordings made with other wave speeds. source(i) -> volts, healthy volts: other recordings of plate i."""
    rows = []
    for i in plates if plates is not None else range(len(P)):
        J = Judge(P.defects[i]); S = SmoothTruth(CFG, P.defects[i], P.dev); raw, base = source(i) if source else P.fixed(i, 0, **({} if slower is None else dict(stretched=(slower[i].to(P.dev).float(), 0.)))); jobs = []
        for mode in modes:
            for r in range(repeats): o = recording_order(P.ids[i], mode, r); jobs += [(mode, r, n, o[:n]) for n in counts if n <= len(o)]
        m = maps_for(models, feed, raw, base if healthy else None, [s for *_, s in jobs]); sm = S.score(S.sums_of_maps(m['probability'], m['loss']))
        for h, (mode, r, n, _) in enumerate(jobs): rows.append(dict(plate=P.ids[i], index=i, defects=len(P.defects[i]), senders=mode, repeat=r, count=n, smooth=float(sm[h]), **J(m, h), **details(J, m, h)))
        if keep is not None: h = next(h for h, q in enumerate(jobs) if q[:3] == ('all', 0, 35)); keep[P.ids[i]] = {k: m[k][h].half().cpu() for k in ('probability', 'loss', 'variance')}
        if guard: guard.check()
    return rows
