"""Makes training and checking examples from finished plates on the GPU: every example gets new noise, senders, recordings and one of the 8 turned or mirrored positions.

Temperature, trigger and small timing differences are in every example. Groups C (other real-life effects) and D (robustness) can be switched on. All of them change finished
recordings, so no new simulations are needed, and all are applied to the new and the healthy recording BEFORE these are lined up and subtracted. What can't be made this way: real PZT positions
(positions.py), and damping by its own law (the fading by time stands in).

Glue: with the simulator's glue parts (glue.py) every PZT of both plates gets its own thickness every time a plate is shown. Validation and test plates keep thicknesses that were chosen once."""
import math

import numpy as np
import torch

from adaptive_ai.setup import symmetries
from adaptive_ai.world import coverage

from . import positions, varied
from .bad import Check
from .core import DT, FREQ, KHZ, OPT, PLATE, T, seed_of
from .glue import on as glue_on
from .prepare import MID, steps_version, stretch
from .sensors import Moved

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
    """Two kinds of difference. What all real plates share (simulation against reality) is the same in both scans. What differs between two real plates is added to the tested plate: x['new'] are the
    numbers of the tested plate, x['old'] those of the plate of the healthy scan (mode "same plate": the same ones). The new recordings don't depend on the mode, so the modes can be compared on
    exactly the same scans. Stress test: two plates that share nothing, with wide ranges."""

    def __init__(self, settings, unit, device='cuda'):
        self.settings = settings; self.every = settings['every_example']; self.c = settings['C']; self.always = settings['always_on']; self.same = settings['healthy_scan']['mode'] == 'same plate'; self.d = device; self.unit = unit; self.freq, self.tx, self.rx = (torch.tensor(v, device=device) for v in (FREQ, OPT.tx, OPT.rx)); f = torch.fft.rfftfreq(T, DT, device=device); b = ((f > 40e3) & (f < 450e3)).float(); self.band = b/(b.sum()/len(f)).sqrt(); self.moved = Moved(device); self.exact = bool(position_checks(settings)); self.exact_mm = settings.get('position_errors', {}).get('exact_mm', 0.); self.glue = settings['glue']['um'] if glue_on(settings) else None; self.mid = MID.to(device); self.varied = varied.Draw(settings, device) if varied.on(settings) else None          # real-world differences between two plates; a check may put its own here

    def noise(self, shape, gen): return torch.fft.irfft(torch.fft.rfft(torch.randn(*shape, T, device=self.d, generator=gen))*self.band, T)

    def numbers(self, s, b, gen, on, size):
        """Numbers of b plates from the ranges s. on [b]: group C, full size; otherwise size [b] times as large (0 = no difference)."""
        d = self.d; get = lambda k: s.get(k, 0.); U = lambda *n: 2*torch.rand(b, *n, device=d, generator=gen)-1; N = lambda *n: torch.randn(b, *n, device=d, generator=gen); low, high = map(math.log, s['fading_at_the_end']); k = lambda v: v*size.reshape(-1, *[1]*(v.dim()-1)); w = on[:, None, None]
        return dict(gain=1+torch.where(w, U(8, 2)*get('sensor_strength'), N(8, 2)*self.every['sensor_strength_sd']*('sensor_strength' in s)), stretch=k(U()*s['time_stretch']), fade=k(low+(high-low)*torch.rand(b, device=d, generator=gen)), delay=k(U(8)*get('sensor_delay_us')*1e-6), position=k(U(8, 2)*get('position_mm')),
                    curve=k(N(9, len(KNOTS), 2)*torch.tensor([s['by_frequency_strength'], s['by_frequency_delay_us']*1e-6], device=d)))          # 0-7: PZTs, 8: cable and scope

    def two_plates(self, b, gen, on, size, stress=False):
        """-> numbers of the tested plate and of the plate of the healthy scan."""
        c = self.c
        if stress: a, z = (self.numbers(c['stress_test'], b, gen, on, size) for _ in range(2)); return a, a if self.same else z
        z, a = self.numbers(c['all_real_plates'], b, gen, on, size), self.numbers(c['between_two_plates'], b, gen, on, size); own = torch.ones(9, device=self.d); own[8] = 0; z['curve'] = z['curve']*(1-own)[None, :, None, None]; a['curve'] = a['curve']*own[None, :, None, None]          # cable and scope belong to all plates, solder to each PZT
        a = dict(gain=z['gain']*a['gain'], stretch=(1+z['stretch'])*(1+a['stretch'])-1, **{k: z[k]+a[k] for k in ('fade', 'delay', 'position', 'curve')}); return a, a if self.same else z

    def thickness(self, pool, b, gen, always=True, fixed=None):
        """Glue of the tested plate and of the plate of the healthy scan, each [b, 8] um. fixed: thicknesses chosen before. A perfect measurement (always False) has the same glue in both scans."""
        if self.glue and not pool.glue: raise SystemExit('this dataset has no glue parts: convert the plates with them, or switch glue off (glue.on=false)')
        if not pool.glue: return None
        lo, hi = self.glue or (30., 30.); a, z = lo+(hi-lo)*torch.rand(2, b, 8, device=self.d, generator=gen)
        if self.glue and fixed: a, z = (torch.tensor([fixed[k]]*b, dtype=torch.float32, device=self.d) for k in ('tested', 'healthy'))
        return a, z if always and not self.same else a

    def draw(self, pool, who, gen, on=None, always=True, stress=False, fixed=None, moves=1., names=None):
        """Random numbers for scans of the plates `who` [b] in the pool. on [b]: which of them get group C at full size. always False: a perfect measurement with only noise and small sensor differences. fixed: glue thicknesses and position errors chosen before. moves: the exact position errors so many times as large (0 = none), all other numbers stay the same. names (plate, draw): fixed values for the real-world differences."""
        b = len(who); d, e, s, a = self.d, self.every, self.c['all_real_plates'], self.always; on = torch.zeros(b, dtype=torch.bool, device=d) if on is None else on; U = lambda *n: 2*torch.rand(b, *n, device=d, generator=gen)-1; lo, hi = e['noise_range']; size = torch.where(on, 1., self.c['size_without_C']*float(always))
        new, old = self.two_plates(b, gen, on, size, stress); x = dict(on=on, new=new, old=old, speed_error=size*U()*s['assumed_speed_error'], group=pool.group[who], phase=pool.phase[who], spots=pool.spots[who], moved=bool(always)); x['level'] = lo+(hi-lo)*torch.rand(b, device=d, generator=gen); x['drift'] = 1+torch.randn(b, 8, 2, device=d, generator=gen)*torch.where(on[:, None, None], self.c['different_between_scans']['sensor_drift'], e['sensor_drift_sd'])
        hot = torch.exp(math.log(5e-4)+(math.log(a['temperature'])-math.log(5e-4))*torch.rand(b, device=d, generator=gen)) if a['temperature'] > 5e-4 else torch.zeros(b, device=d)
        x.update({k: v*float(always) for k, v in dict(warmer=torch.sign(U())*hot, late=U()*a['trigger_us']*1e-6, timing=torch.full((b,), a['recording_timing_us']*1e-6, device=d)).items()}); lo, hi = s['scope_room']; x['room'] = lo+(hi-lo)*torch.rand(b, device=d, generator=gen); x['slower'] = x['warmer'] if self.same else (1+new['stretch'])*(1+x['warmer'])/(1+x['old']['stretch'])-1; x['exact'] = self.exact and not stress and bool(always)
        if x['exact']:
            p, z = (U(8, 2)*self.exact_mm for _ in range(2))
            if fixed: p, z = (torch.tensor([fixed[k]]*b, dtype=torch.float32, device=d) for k in ('tested_mm', 'healthy_mm'))
            new['position'] = p*moves; old['position'] = new['position'] if self.same else z*moves
        x['glue'] = self.thickness(pool, b, gen, always, fixed)
        if self.varied and always and not stress: x['differences'] = self.varied(b, gen, names)
        return x

    def through(self, y, p, own, tx, rx):
        """PZT, solder, cable and scope of plate p: strength and delay that change smoothly with frequency (curve 8 belongs to cable and scope), the delay of each PZT, and the fading."""
        v = p['curve'][own, tx]+p['curve'][own, rx]+p['curve'][own, 8]; f = torch.fft.rfftfreq(PAD, DT, device=self.d); q = ((f-KNOTS[0])/1e5).clamp(0, len(KNOTS)-1.001); i = q.long(); w = (q-i)[None, :, None]; c = v[:, i]*(1-w)+v[:, i+1]*w; late = c[..., 1]+(p['delay'][own, tx]+p['delay'][own, rx])[:, None]
        return torch.fft.irfft(torch.fft.rfft(y, PAD)*torch.polar(c[..., 0].exp(), -2*torch.pi*f*late), PAD)[:, :T]*torch.exp(p['fade'][own][:, None]*torch.arange(T, device=self.d)/T)

    @torch.no_grad()
    def record(self, H, D, before, option, own, x, gen):
        """Clean healthy part H and defect part D of the tested plate and healthy scan `before` of the other plate [R, N >= T] (pool.signals) in units of `unit`, recording number [R], scan [R]
        -> new and healthy recording in volts [R, T]."""
        tx, rx, f = self.tx[option], self.rx[option], self.freq[option]; a, b = x['new'], x['old']; new = (H+D)[:, :T]; old = before[:, :T]; on = x['on'][own]; own_shift = torch.randn(len(option), 2, device=self.d, generator=gen)*x['timing'][own][:, None]
        if x['moved']:
            at = lambda p, spots=None: self.moved(p['position']*(not x['exact']), own, option, tx, rx, f, self.mid[f][:, None], x['group'][own], x['phase'][own], spots); e = x['warmer'][own]; s = a['stretch'][own]; late = (x['late'][own]+own_shift[:, 0])[:, None]; go = lambda y, shift: stretch(y, f, s+e*(1+s), late+shift[0], T, late+shift[1]); direct = at(a)
            new = self.through(go(H, direct)+go(D, at(a, x['spots'][own])), a, own, tx, rx); there = direct if b is a else at(b); old = self.through(stretch(before, f, b['stretch'][own], own_shift[:, 1:]+there[0], T, own_shift[:, 1:]+there[1]), b, own, tx, rx)
        n = self.noise((len(option), 2), gen)*(self.every['noise']*x['level'][own])[:, None, None]; g = lambda p: p['gain'][own, tx, 0]*p['gain'][own, rx, 1]; h = x['drift'][own, tx, 0]*x['drift'][own, rx, 1]; 
        if 'differences' in x: n = n*x['differences']['noise'][own][:, None, None]+varied.hum(x, own, option, torch.arange(T, device=self.d)*DT)
        raw, base = g(a)[:, None]*new+n[:, 0], (g(b)*h)[:, None]*old+n[:, 1]
        bits = self.c['all_real_plates']['scope_bits']
        if on.any() and bits: k = 2**(bits-1); step = lambda y: y.abs().amax(1, keepdim=True)*x['room'][own][:, None]/k; p = step(raw); q = p if self.same else step(base); raw, base = (torch.where(on[:, None], (y/z).round().clamp(-k, k-1)*z, y) for y, z in ((raw, p), (base, q)))
        u = self.unit[f][:, None]; return raw*u, base*u

    def assumed(self, prep, group, phase, x, has=None):
        """The speeds the AI is told. Preparation 2: the calculated ones of the nominal plate, nothing of this plate. Preparation 1: right for the plate of the healthy scan (without one: for the tested plate), except for a small error."""
        if steps_version(self.settings) > 1: return group, phase
        old = x['old']['stretch']; known = old if has is None else torch.where(has, old, x['new']['stretch']); e = known+x['speed_error']; g = prep.warmer(group, e); return g, phase*(g/group)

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
        ok = torch.tensor(self.senders(rng), device=d); m = int(min(ok.sum(), round(math.exp(rng.uniform(math.log(c['fewest']), math.log(c['most']+.49)))), c['most'])); many = c.get('many')
        if many and rng.random() < many['share']: ok = torch.ones_like(ok); m = int(rng.integers(c['most']+1, many['most']+1))          # night of 2026-12-30: some examples with up to 160 recordings, all senders
        b = min(c['batch'], max(2, c['recordings_per_step']//m)); who = p.choose(b, gen); R = lambda *n: torch.rand(b, *n, device=d, generator=gen)
        share = difficulty(s, done); room = 1-every['free_of_C_and_D']; may = R() < room; some = lambda x, *n: may.reshape(-1, *[1]*len(n)) & (R(*n) < share*x/room); C = some(s['C']['share_of_examples']) if on['C'] else may & False
        have = p.available[who][:, inv]; sent = have & ok; lost = torch.zeros(b, 280, dtype=torch.bool, device=d)
        if on['D']: D = s['D']; z = torch.randint(8, (b, 1), device=d, generator=gen); lost |= some(D['missing_pzt'])[:, None] & ((self.fx.tx[None] == z) | (self.fx.rx[None] == z)); lost |= some(D['missing_frequency'])[:, None] & (self.fx.freq[None] == torch.randint(5, (b, 1), device=d, generator=gen))
        can = torch.where((sent & ~lost).any(1, keepdim=True), sent & ~lost, torch.where((have & ~lost).any(1, keepdim=True), have & ~lost, have))      # a plate without these senders, or whose only sender would be lost, uses what it has
        score, pick = R(280).masked_fill(~can, -1.).topk(m, 1); mask = score >= 0; src = inv[pick]; own = torch.arange(b, device=d).repeat_interleave(m); o = src.flatten(); x = self.fx.draw(p, who, gen, C); healthy = R() < every['healthy_plates']
        H, defect, before = p.signals(who, own, o, x); raw, base = self.fx.record(H, defect*~healthy[own][:, None], before, o, own, x, gen); trust = None; hurt = torch.zeros(b, m, dtype=torch.bool, device=d)
        if on['D']:
            lo, hi = D['broken_recordings']; count = some(D['broken_examples'])*torch.randint(lo, hi+1, (b,), device=d, generator=gen); count = torch.minimum(count, (mask.sum(1)-1).clamp_min(0)); hurt = mask & (R(m).masked_fill(~mask, 2.).argsort(1).argsort(1) < count[:, None]); h = hurt.flatten().nonzero()[:, 0]
            if len(h): raw[h] = self.fx.broken(raw[h], torch.randint(len(BROKEN), (len(h),), device=d, generator=gen), gen); trust = ~hurt | (self.check(raw, base, o).reshape(b, m) == 0)          # those the check finds don't count for lining up, as in real use
        has = R() >= (1. if self.prep.mode == 'none' else every['hidden_healthy_scan']); g, ph = self.fx.assumed(self.prep, p.group[who], p.phase[who], x, has); raw, base = raw.reshape(b, m, T), base.reshape(b, m, T); blocked = torch.zeros(b, m, dtype=torch.bool, device=d); chosen = mask
        if on['D']:                                                  # the same sections are missing in the new and the healthy recording, so lining up can't see them either
            blocked = some(D['blocked_recordings'], m) & mask; n = int(blocked.sum()); lo, hi = D['blocked_us']; t = torch.arange(T, device=d)*DT; L = 1e-6*(lo+(hi-lo)*torch.rand(n, D['blocked_sections'][1], 1, device=d, generator=gen)); a = torch.rand(L.shape, device=d, generator=gen)*(T*DT-L); used = torch.arange(L.shape[1], device=d)[None, :, None] < torch.randint(D['blocked_sections'][0], L.shape[1]+1, (n, 1, 1), device=d, generator=gen)
            hide = lambda a, z: ((t >= a) & (t < z) & used).any(1); cut = hide(a, a+L); raw[blocked] = raw[blocked]*~cut; base[blocked] = base[blocked]*~cut
        few = self.prep.version < 2 and c.get('one_start_from') and m >= c['one_start_from'] and hasattr(self.prep.other, 'describe')          # unequal.py: with this many recordings its second starting point changes almost nothing; checks always use both
        try:
            if few: self.prep.other.starts = 1
            if self.prep.version > 1:                               # exactly what the tests do: recordings that the check rejects are left out, and nothing else is told
                healthy_too = has[own] if self.prep.mode != 'none' else has[own] & False; reason = torch.where(healthy_too, self.check(raw.flatten(0, 1), base.flatten(0, 1), o), self.check(raw.flatten(0, 1), None, o)).reshape(b, m); chosen = mask; mask = mask & (reason == 0); obs, line = self.prep(raw, base, pick, mask, g, ph, has)
            else: obs, line = self.prep(raw, base, pick, mask, g, ph, has, (x['slower'], x['late']), trust=trust)
        finally:
            if few: self.prep.other.starts = 2
        if blocked.any():                                            # lining up moves the gap of the healthy recording a little; what has no partner there stays hidden
            i = blocked.nonzero()[:, 0]; mid = MID.to(d)[self.fx.freq[pick[blocked]]][:, None, None]; far = self.prep.other; late = far.shift(pick[blocked], i, line) if far else line['late'][i]; edge = (5 if far else 2)*DT; new = lambda v: mid+(v-mid)*(1+line['slower'][i])[:, None, None]+late[:, None, None]; q = obs['signals']; q[blocked] = q[blocked]*~(cut | hide(new(a)-edge, new(a+L)+edge))[:, None]
        self.last = dict(turned=(k, flip), C=C, lost=lost.any(1), hurt=hurt, blocked=blocked, healthy=healthy, mask=mask, slower=line['slower'], late=line['late'], line=line, x=x, has=has, who=who, pick=pick, raw=raw, base=base, chosen=chosen)
        return obs, turn(p.truth[who]*~healthy[:, None, None, None], k, flip)


# ---------------------------------------------------------------- always the same recordings, for checks
CASES = ('normal', 'real life', 'one broken recording', 'one missing PZT'); STRESS = 'stress test'            # the stress test is only a check, never in training or in a decision
PLANNED = 'no position errors'; LARGER = 'larger position errors'            # the normal case without PZT position errors, and with errors up to position_errors.check_mm per plate: only checks too


def position_checks(settings): return (PLANNED, LARGER) if positions.method(settings) == 'exact' and glue_on(settings) else ()


def moves_in(case, settings): return {PLANNED: 0., LARGER: settings['position_errors']['check_mm']/settings['position_errors']['exact_mm']}.get(case, 1.) if position_checks(settings) else 1.


def fixed_glue(pool, i):
    """Glue thicknesses and position errors of a validation or test plate, chosen once and saved. Training plates have none: theirs come from the random numbers."""
    p = pool.store.plates[pool.now[i]]
    if pool.glue is None or p.get('split') not in ('validation', 'test'): return None
    if p['id'] not in pool.fixed['plates']: raise SystemExit(f"{p['id']} has no fixed glue thicknesses: run split again")
    return pool.fixed['plates'][p['id']]


def fixed_scan(pool, i, fx, case, draw=0):
    """All 280 recordings of plate i in volts: the same numbers every time for the same plate, draw and case. 'noise only': without temperature, trigger and timing.
    case has no default on purpose: 'normal' has most real-life effects at a quarter of their size only. -> raw, base, available [280], sizes, random numbers"""
    if case not in ('noise only', *CASES, STRESS, PLANNED, LARGER): raise ValueError(f'unknown conditions: {case}')
    gen = torch.Generator(pool.d).manual_seed(seed_of('fixed recordings', pool.ids[i], draw)); o = torch.arange(280, device=pool.d); w = torch.full((280,), i, device=pool.d); x = fx.draw(pool, w[:1], gen, torch.full((1,), case in ('real life', STRESS), device=pool.d), case != 'noise only', case == STRESS, fixed_glue(pool, i), moves_in(case, fx.settings), (pool.ids[i], draw)); raw, base = fx.record(*pool.signals(w[:1], 0*o, o, x), o, 0*o, x, gen); have = pool.available[i].clone(); rng = np.random.default_rng(seed_of('fixed trouble', pool.ids[i], draw))
    if case == 'one missing PZT':                              # never the only sender
        tx = [k for k in range(8) if not (have & (fx.tx != k) & (fx.rx != k)).any()]; z = int(rng.choice([k for k in range(8) if k not in tx])); have &= (fx.tx != z) & (fx.rx != z)
    return raw, base, have, x, rng, gen


HEALTHY_CASES = ('noise only', 'normal', 'real life')            # normal = with temperature, trigger and timing, which are always on


def healthy_scan(pool, which, k, fx, case):
    """Scan number k of the simulated HEALTHY plate, all recordings. which: 'checking' or 'final_test'. Its random numbers come from its own name, so no training example and no scan of the
    other list has them. The three cases of a scan share their noise. The plate itself is always the same simulated one. -> raw, base, available, speeds [2, 5] twice"""
    gen = torch.Generator(pool.d).manual_seed(seed_of('healthy scan', which, k)); j = k % len(pool.keys); i = int((pool.key == j).nonzero()[0, 0]) if (pool.key == j).any() else 0; o = torch.arange(280, device=pool.d); H = pool.H[j]; saved = pool.fixed['healthy_scans'].get(f'{which} {k}')
    if fx.glue and pool.glue and not saved: raise SystemExit(f'healthy scan {which} {k} has no fixed glue thicknesses: run split again')
    x = fx.draw(pool, 0*o[:1]+i, gen, torch.full((1,), case == 'real life', device=pool.d), case != 'noise only', fixed=saved, moves=moves_in(case, fx.settings), names=(f'healthy {which}', k)); raw, base = fx.record(*(pool.signals(0*o[:1]+i, 0*o, o, x, False) if 'differences' in x else (H, 0*H, H) if pool.glue is None else pool.glue.signals(None, 0*o+j, 0*o, o, *x['glue'], tuple(q['position'] for q in (x['new'], x['old'])) if x['exact'] else (None, None))), o, 0*o, x, gen); return raw, base, H.any(1), pool.group[i:i+1], pool.phase[i:i+1], x
