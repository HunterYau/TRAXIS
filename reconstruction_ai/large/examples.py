"""Makes training and checking examples from finished plates on the GPU: every example gets new noise, senders, recordings and one of the 8 turned or mirrored positions.

Temperature, trigger and small timing differences are in every example. Groups C (other real-life effects) and D (robustness) can be switched on. All of them change finished
recordings, so no new simulations are needed, and all are applied to the new and the healthy recording BEFORE these are lined up and subtracted. What can't be made this way: real PZT positions
(a small time shift stands in), and damping by its own law (the fading by time stands in)."""
import math

import numpy as np
import torch

from adaptive_ai.setup import symmetries
from adaptive_ai.world import coverage

from .bad import Check
from .core import DT, FREQ, KHZ, OPT, PLATE, T, seed_of
from .prepare import MID, stretch

SYM = [(k, f, np.argsort(p)) for k, f, p in symmetries(OPT)]; KNOTS = (50e3, 150e3, 250e3, 350e3, 450e3); PAD = 2304
BROKEN = ('dead', 'clipped', 'very noisy', 'stops early', 'wrong strength', 'swapped wires', 'loose contact')


def truth_maps(defects, device='cuda', size=128):
    """[3, S, S]: outline (cell at least half covered), depth (mm), centre heatmap. Rows = y, row 0 at y = 0."""
    d = np.asarray(defects, float).reshape(-1, 4); out = torch.zeros(3, size, size, device=device)
    if len(d):
        c = coverage(d, size, device); out[0] = (c.sum(0) >= .5).float(); out[1] = torch.where(out[0] > 0, torch.tensor(d[:, 3], device=device, dtype=torch.float32)[c.argmax(0)], 0.); cell = PLATE/size; line = torch.arange(size, device=device)
        for x, y, *_ in d: px, py = int(x/cell), int(y/cell); out[2] = torch.maximum(out[2], torch.exp(-.5*(((line-px)[None]**2+(line-py)[:, None]**2)*(cell/4.)**2)))
    return out


def turn(maps, k, flip): m = torch.rot90(maps, k, (-2, -1)); return m.flip(-1) if flip else m


# ---------------------------------------------------------------- always on: temperature, trigger, timing; C: other real-life effects
class Effects:
    def __init__(self, settings, unit, device='cuda'):
        self.every = settings['every_example']; self.c = settings['C']; self.always = settings['always_on']; self.d = device; self.unit = unit; self.freq, self.tx, self.rx = (torch.tensor(v, device=device) for v in (FREQ, OPT.tx, OPT.rx)); f = torch.fft.rfftfreq(T, DT, device=device); b = ((f > 40e3) & (f < 450e3)).float(); self.band = b/(b.sum()/len(f)).sqrt()

    def noise(self, shape, gen): return torch.fft.irfft(torch.fft.rfft(torch.randn(*shape, T, device=self.d, generator=gen))*self.band, T)

    def draw(self, b, gen, on=None, always=True):
        """Random sizes for b scans. on [B]: which of them get group C. always False: also without temperature, trigger and timing, so only noise and small sensor differences are left."""
        d, e, s, t, a = self.d, self.every, self.c['same_in_both_scans'], self.c['different_between_scans'], self.always; on = torch.zeros(b, dtype=torch.bool, device=d) if on is None else on; U = lambda *n: 2*torch.rand(b, *n, device=d, generator=gen)-1; N = lambda *n: torch.randn(b, *n, device=d, generator=gen); w = on[:, None, None]; z = N(2, 8, 2); lo, hi = e['noise_range']
        x = dict(on=on, level=lo+(hi-lo)*torch.rand(b, device=d, generator=gen), gain=1+torch.where(w, U(8, 2)*s['sensor_strength'], z[:, 0]*e['sensor_strength_sd']), drift=1+z[:, 1]*torch.where(w, t['sensor_drift'], e['sensor_drift_sd']))
        low, high = s['fading_at_the_end']; fade = torch.rand(b, device=d, generator=gen)*(math.log(high)-math.log(low))+math.log(low); size = torch.exp(math.log(5e-4)+(math.log(a['temperature'])-math.log(5e-4))*torch.rand(b, device=d, generator=gen)) if a['temperature'] > 5e-4 else torch.zeros(b, device=d)
        x.update({k: v*on.reshape(-1, *[1]*(v.dim()-1)) for k, v in dict(stretch=U()*s['time_stretch'], speed_error=U()*s['assumed_speed_error'], fade=fade, delay=U(8)*s['sensor_time_us']*1e-6, curve=N(9, len(KNOTS), 2)*torch.tensor([s['by_frequency_strength'], s['by_frequency_delay_us']*1e-6], device=d)).items()}); x.update({k: v*float(always) for k, v in dict(warmer=torch.sign(U())*size, late=U()*a['trigger_us']*1e-6, timing=torch.full((b,), a['recording_timing_us']*1e-6, device=d)).items()}); x['moved'] = bool(always); lo, hi = s['scope_room']; x['room'] = lo+(hi-lo)*torch.rand(b, device=d, generator=gen); return x

    def through(self, y, x, own, tx, rx):
        """PZT, solder, cable and scope: strength and delay that change smoothly with frequency (curve 8 belongs to cable and scope), and the time shift of each PZT."""
        v = x['curve'][own, tx]+x['curve'][own, rx]+x['curve'][own, 8]; f = torch.fft.rfftfreq(PAD, DT, device=self.d); q = ((f-KNOTS[0])/1e5).clamp(0, len(KNOTS)-1.001); i = q.long(); w = (q-i)[None, :, None]; c = v[:, i]*(1-w)+v[:, i+1]*w; late = c[..., 1]+(x['delay'][own, tx]+x['delay'][own, rx])[:, None]
        return torch.fft.irfft(torch.fft.rfft(y, PAD)*torch.polar(c[..., 0].exp(), -2*torch.pi*f*late), PAD)[:, :T]

    @torch.no_grad()
    def record(self, H, D, option, own, x, gen):
        """Clean healthy signal H and defect part D [R, N >= T] in units of `unit`, recording number [R], scan [R] -> new and healthy recording in volts [R, T]."""
        tx, rx, f = self.tx[option], self.rx[option], self.freq[option]; new = (H+D)[:, :T]; old = H[:, :T]; on = x['on'][own].nonzero()[:, 0]; own_shift = torch.randn(len(option), 2, device=self.d, generator=gen)*x['timing'][own][:, None]
        if x['moved'] or len(on): s = x['stretch'][own]; old = stretch(H, f, s, own_shift[:, 1], T); e = x['warmer'][own]; new = stretch(H+D, f, s+e*(1+s), x['late'][own]+own_shift[:, 0], T)
        if len(on): o = own[on]; g = torch.exp(x['fade'][o][:, None]*torch.arange(T, device=self.d)/T); new[on], old[on] = (self.through(y[on], x, o, tx[on], rx[on])*g for y in (new, old))
        n = self.noise((len(option), 2), gen)*(self.every['noise']*x['level'][own])[:, None, None]; G = x['gain'][own, tx, 0]*x['gain'][own, rx, 1]; h = x['drift'][own, tx, 0]*x['drift'][own, rx, 1]; raw, base = G[:, None]*new+n[:, 0], (G*h)[:, None]*old+n[:, 1]
        bits = self.c['same_in_both_scans']['scope_bits']
        if len(on) and bits: k = 2**(bits-1); step = base[on].abs().amax(1, keepdim=True)*x['room'][own[on]][:, None]/k; raw[on], base[on] = ((y[on]/step).round().clamp(-k, k-1)*step for y in (raw, base))
        u = self.unit[f][:, None]; return raw*u, base*u

    def assumed(self, prep, group, phase, x):
        """The speeds the AI is told: right for the stretched plate, except for a small error."""
        e = x['stretch']+x['speed_error']; g = prep.warmer(group, e); return g, phase*(g/group)

    # ---------------------------------------------------------------- D: broken recordings
    def broken(self, y, kind, gen):
        """y [R, T] volts, kind [R]: number in BROKEN."""
        r = lambda: torch.rand(len(y), 1, device=self.d, generator=gen); top = y.abs().amax(1, keepdim=True); rms = y.square().mean(1, keepdim=True).sqrt(); n = self.noise((len(y),), gen); t = torch.arange(T, device=self.d)[None]/T; cut = .1+.4*r(); gone = (torch.nn.functional.interpolate((torch.rand(len(y), 1, 40, device=self.d, generator=gen) < .5).float(), size=T, mode='nearest')[:, 0] > 0)
        V = [n*rms*.02, y.clamp(-cut*top, cut*top), y+n*rms*(.5+1.5*r()), y*(t < .2+.6*r()), y*torch.exp((r()*2-1).sign()*(1+r())), -y, y*~gone]; return torch.stack(V)[kind, torch.arange(len(y), device=self.d)]


def difficulty(settings, done):
    """Group E: 0.1 at the start, 1 from 40% of the training on. done = finished share of the training."""
    e = settings['E']; return 1. if not settings['switches']['E'] else min(1., e['start_difficulty']+(1-e['start_difficulty'])*done/e['full_difficulty_at'])


# ---------------------------------------------------------------- training examples
class Batches:
    def __init__(self, pool, prep, settings):
        """pool: store.Pool (plates on the GPU). prep: prepare.Prepare."""
        self.p = pool; self.prep = prep; self.s = settings; self.fx = Effects(settings, pool.unit); self.sym = [(k, f, torch.tensor(i, device=pool.d)) for k, f, i in SYM]; self.check = Check(settings['bad_readings'], pool.usual_rms); self.last = {}

    def senders(self, rng):
        c = self.s['training']['senders']; m = rng.choice(list(c), p=list(c.values())); tx = OPT.tx; return dict(all=tx >= 0, P1=tx == 0, P1P2=tx <= 1).get(m, np.isin(tx, rng.permutation(8)[:rng.integers(2, 6)]))

    def __call__(self, rng, gen, done=1.):
        """One batch. done: finished share of the training (group E). -> inputs, true maps [B, 3, S, S]"""
        p, s, c, d = self.p, self.s, self.s['training'], self.p.d; every, on = s['every_example'], s['switches']; k, flip, inv = self.sym[rng.integers(8)] if c['turned_plates'] else self.sym[0]
        ok = torch.tensor(self.senders(rng), device=d); m = int(min(ok.sum(), round(math.exp(rng.uniform(math.log(c['fewest']), math.log(c['most']+.49)))), c['most'])); b = min(c['batch'], max(2, c['recordings_per_step']//m)); who = p.choose(b, gen); R = lambda *n: torch.rand(b, *n, device=d, generator=gen)
        share = difficulty(s, done); room = 1-every['free_of_C_and_D']; may = R() < room; some = lambda x, *n: may.reshape(-1, *[1]*len(n)) & (R(*n) < share*x/room); C = some(s['C']['share_of_examples']) if on['C'] else may & False
        have = p.available[who][:, inv]; sent = have & ok; lost = torch.zeros(b, 280, dtype=torch.bool, device=d)
        if on['D']: D = s['D']; z = torch.randint(8, (b, 1), device=d, generator=gen); lost |= some(D['missing_pzt'])[:, None] & ((self.fx.tx[None] == z) | (self.fx.rx[None] == z)); lost |= some(D['missing_frequency'])[:, None] & (self.fx.freq[None] == torch.randint(5, (b, 1), device=d, generator=gen))
        can = torch.where((sent & ~lost).any(1, keepdim=True), sent & ~lost, torch.where((have & ~lost).any(1, keepdim=True), have & ~lost, have))      # a plate without these senders, or whose only sender would be lost, uses what it has
        score, pick = R(280).masked_fill(~can, -1.).topk(m, 1); mask = score >= 0; src = inv[pick]; own = torch.arange(b, device=d).repeat_interleave(m); o = src.flatten(); x = self.fx.draw(b, gen, C); healthy = R() < every['healthy_plates']
        raw, base = self.fx.record(p.healthy(who[own], o), p.change(who[own], o)*~healthy[own][:, None], o, own, x, gen); trust = None; hurt = torch.zeros(b, m, dtype=torch.bool, device=d)
        if on['D']:
            lo, hi = D['broken_recordings']; count = some(D['broken_examples'])*torch.randint(lo, hi+1, (b,), device=d, generator=gen); count = torch.minimum(count, (mask.sum(1)-1).clamp_min(0)); hurt = mask & (R(m).masked_fill(~mask, 2.).argsort(1).argsort(1) < count[:, None]); h = hurt.flatten().nonzero()[:, 0]
            if len(h): raw[h] = self.fx.broken(raw[h], torch.randint(len(BROKEN), (len(h),), device=d, generator=gen), gen); trust = ~hurt | (self.check(raw, base, o).reshape(b, m) == 0)          # those the check finds don't count for lining up, as in real use
        g, ph = self.fx.assumed(self.prep, p.group[who], p.phase[who], x); has = R() >= every['hidden_healthy_scan']; raw, base = raw.reshape(b, m, T), base.reshape(b, m, T); blocked = torch.zeros(b, m, dtype=torch.bool, device=d)
        if on['D']:                                                  # the same sections are missing in the new and the healthy recording, so lining up can't see them either
            blocked = some(D['blocked_recordings'], m) & mask; n = int(blocked.sum()); lo, hi = D['blocked_us']; t = torch.arange(T, device=d)*DT; L = 1e-6*(lo+(hi-lo)*torch.rand(n, D['blocked_sections'][1], 1, device=d, generator=gen)); a = torch.rand(L.shape, device=d, generator=gen)*(T*DT-L); used = torch.arange(L.shape[1], device=d)[None, :, None] < torch.randint(D['blocked_sections'][0], L.shape[1]+1, (n, 1, 1), device=d, generator=gen)
            hide = lambda a, z: ((t >= a) & (t < z) & used).any(1); cut = hide(a, a+L); raw[blocked] = raw[blocked]*~cut; base[blocked] = base[blocked]*~cut
        obs, slower, late = self.prep(raw, base, pick, mask, g, ph, has, (x['warmer'], x['late']), trust=trust)
        if blocked.any():                                            # lining up moves the gap of the healthy recording a little; what has no partner there stays hidden
            i = blocked.nonzero()[:, 0]; mid = MID.to(d)[self.fx.freq[pick[blocked]]][:, None, None]; new = lambda v: mid+(v-mid)*(1+slower[i])[:, None, None]+late[i][:, None, None]; q = obs['signals']; q[blocked] = q[blocked]*~(cut | hide(new(a)-2*DT, new(a+L)+2*DT))[:, None]
        self.last = dict(C=C, lost=lost.any(1), hurt=hurt, blocked=blocked, healthy=healthy, mask=mask, slower=slower, late=late, x=x, has=has, who=who, pick=pick)
        return obs, turn(p.truth[who]*~healthy[:, None, None, None], k, flip)


# ---------------------------------------------------------------- always the same recordings, for checks
CASES = ('normal', 'real life', 'one broken recording', 'one missing PZT')


def fixed_scan(pool, i, fx, case='normal', draw=0):
    """All 280 recordings of plate i in volts: the same numbers every time for the same plate, draw and case. 'noise only': without temperature, trigger and timing.
    -> raw, base, available [280], sizes, random numbers"""
    gen = torch.Generator(pool.d).manual_seed(seed_of('fixed recordings', pool.ids[i], draw)); o = torch.arange(280, device=pool.d); w = torch.full((280,), i, device=pool.d); x = fx.draw(1, gen, torch.full((1,), case == 'real life', device=pool.d), case != 'noise only'); raw, base = fx.record(pool.healthy(w, o), pool.change(w, o), o, 0*o, x, gen); have = pool.available[i].clone(); rng = np.random.default_rng(seed_of('fixed trouble', pool.ids[i], draw))
    if case == 'one missing PZT':                              # never the only sender
        tx = [k for k in range(8) if not (have & (fx.tx != k) & (fx.rx != k)).any()]; z = int(rng.choice([k for k in range(8) if k not in tx])); have &= (fx.tx != z) & (fx.rx != z)
    return raw, base, have, x, rng, gen


HEALTHY_CASES = ('noise only', 'normal', 'real life')            # normal = with temperature, trigger and timing, which are always on


def healthy_scan(pool, which, k, fx, case):
    """Scan number k of the simulated HEALTHY plate, all recordings. which: 'checking' or 'final_test'. Its random numbers come from its own name, so no training example and no scan of the
    other list has them. The three cases of a scan share their noise. The plate itself is always the same simulated one. -> raw, base, available, speeds [2, 5] twice"""
    gen = torch.Generator(pool.d).manual_seed(seed_of('healthy scan', which, k)); j = k % len(pool.keys); i = int((pool.key == j).nonzero()[0, 0]) if (pool.key == j).any() else 0; o = torch.arange(280, device=pool.d); H = pool.H[j]; x = fx.draw(1, gen, torch.full((1,), case == 'real life', device=pool.d), case != 'noise only'); raw, base = fx.record(H, 0*H, o, 0*o, x, gen); return raw, base, H.any(1), pool.group[i:i+1], pool.phase[i:i+1], x
