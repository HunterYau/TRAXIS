"""Healthy scan from ANOTHER plate: its PZTs are other pieces, glued at slightly other places, and the plate is not exactly the same.

What is estimated, always from recordings, never from the defect map:
  whole scan   how much slower the waves are, and how the strength changes along the recording (fading). A constant strength and phase per recording are left open here, so unknown sensors don't disturb it.
  per sensor   strength and delay of every PZT, how both change with frequency, and how far it is beside its place in x and y. A first rough fit finds the right period of the wave. Then all numbers
               and the one wave speed of the plate are fitted together to the direct S0 and A0 arrivals of all paths. A shifted PZT changes S0 and A0 by different times and every path by its own
               angle, a delay changes all by the same time; that tells them apart. PZT positions measured by hand replace the guess "at its place".
An echo takes a detour and comes later than the direct wave of its kind. But an S0 echo can reach the direct A0 wave, and a defect ON the straight line has no detour. Therefore one PZT is always judged
by all its paths together, and arrivals that don't fit the others count less. With few recordings the numbers are pulled towards "no difference"."""
import json
import math
from pathlib import Path

import numpy as np
import torch

from .core import DT, OPT, T
from .glue import Table, on as glue_on
from .positions import method as exact

S0, A0 = 0, 1
XY = torch.tensor(OPT.sensors, dtype=torch.float32)


def slowness(arrival, metres, group, phase, freq):
    """Seconds per metre [R, n] of the wave that travelled `metres` [R, 1] and arrives `arrival` [.., n] seconds after the burst started, between S0 and A0. Two values: of the burst (group speed) and of
    the oscillation inside it (phase speed). A longer way delays them differently, for A0 by 36-66%. group, phase [R, 2, 5] m/s."""
    r = torch.arange(len(freq), device=freq.device); s, a, ps, pa = (1/v[r, k, freq][:, None] for v in (group, phase) for k in (S0, A0)); mix = ((arrival.clamp_min(1e-6)/metres-s)/(a-s)).clamp(0, 1); return s+mix*(a-s), ps+mix*(pa-ps)


def read_places(path):
    """PZT positions measured by hand: {"P1": [x, y], ...} in mm from the lower left corner of the plate; a PZT that was not measured may be missing. -> [8, 2], NaN = not measured"""
    q = json.loads(Path(path).read_text(encoding='utf-8')); out = torch.full((8, 2), torch.nan)
    for k, v in q.items():
        if k not in (names := [f'P{i}' for i in range(1, 9)]): raise ValueError(f'{path}: unknown PZT {k}')
        v = torch.tensor([float(z) for z in v]); i = names.index(k)
        if v.shape != (2,) or not bool(((v-XY[i]).abs() <= 5).all()): raise ValueError(f'{path}: {k} is more than 5 mm from its place {XY[i].tolist()}; positions are [x, y] in mm')
        out[i] = v
    return out


class Moved:
    """Makes recordings of PZTs that sit a little beside their place. A finished recording can only be shifted in time, so: the direct wave by its true change of path at the speed of the wave that arrives
    at that moment; the wave to the defect and back by its own true change of path; everything later (reflections from the edges) by the same position error seen from other, random directions."""

    def __init__(self, device):
        self.xy = XY.to(device); a = np.random.default_rng(11).uniform(0, 2*np.pi, (2, 280, 12, 2)); self.turn = torch.tensor(np.stack([np.cos(a), np.sin(a)], -1), dtype=torch.float32, device=device); self.d = device

    def __call__(self, error, own, option, tx, rx, freq, mid, group, phase, spots=None):
        """error [B, 8, 2] mm, spots [R, k, 2] mm (missing: NaN) -> delay of the burst and of the oscillation inside it, each [R, T] seconds."""
        a, b = self.xy[tx], self.xy[rx]; p, q = error[own, tx], error[own, rx]
        if spots is None: far = (b-a).norm(dim=1); more = (b+q-a-p).norm(dim=1)-far; late = self.turn[0]
        else: go = lambda u, v: (spots-u[:, None]).norm(dim=2)+(spots-v[:, None]).norm(dim=2); far = go(a, b); more = torch.nan_to_num((go(a+p, b+q)-far).nanmean(1)); far = torch.nan_to_num(far.nanmean(1), nan=1.); late = self.turn[1]
        t = (torch.arange(T, device=self.d)*DT)[None]-mid; far, more = far[:, None]/1e3, more[:, None]/1e3; r = torch.arange(len(freq), device=self.d); slow = [1/v[r, A0, freq][:, None] for v in (group, phase)]
        w = ((t-far*slow[0]-mid)/20e-6).clamp(0, 1); at = ((t+mid)/40e-6).clamp(0, 10.999); i = at.long(); z = (at-i); late = late[option]; path = (late*torch.stack([p, q], 1)[:, None]).sum((2, 3))/1e3; path = path.gather(1, i.expand(len(tx), -1))*(1-z)+path.gather(1, (i+1).expand(len(tx), -1))*z
        return tuple(more*first*(1-w)+w*path*last for first, last in zip(slowness(t, far, group, phase, freq), slow))


class Sensors:
    """All numbers of one scan against the healthy scan of another plate. signals are [R, T] volts, flat over scans; own [R] = number of the scan."""
    fixed = False

    def __init__(self, settings, device):
        from .prepare import MID, W0
        self.c = settings['other_plate']; self.d = device; self.w0, self.mid = W0.to(device), MID.to(device); self.top = settings['lining_up']['recordings']; two = settings['C']['between_two_plates']; self.fading = (math.log(two['fading_at_the_end'][1])-math.log(two['fading_at_the_end'][0]))/12**.5; f, a, b = (torch.tensor(v, device=device) for v in (OPT.freq, OPT.tx, OPT.rx)); n = 280; one = torch.nn.functional.one_hot; self.f, self.tx, self.rx = f, a, b
        xy = XY.to(device); u = xy[b]-xy[a]; self.far = u.norm(dim=1)/1e3; u = u/u.norm(dim=1, keepdim=True); pf = one(a*5+f, 40).float()+one(b*5+f, 40).float(); cable = one(f, 5).float(); ones = torch.ones(n, 1, device=device); place = torch.zeros(n, 16, device=device); r = torch.arange(n, device=device)
        for k in (0, 1): place[r, 2*a+k] -= u[:, k]; place[r, 2*b+k] += u[:, k]                        # change of the direct path in mm per mm of position error
        self.strength = torch.cat([ones, one(a, 8).float(), one(b, 8).float(), pf, cable], 1); self.delay = torch.cat([ones, one(a, 8).float()+one(b, 8).float(), pf, cable], 1); self.place = place
        size = lambda *v: torch.cat([torch.full((k,), 1/max(s, .01)**2, device=device) for k, s in v]); even = 3**-.5             # standard deviation of "anything up to 1"
        g = Table('cpu').usual_differences(*settings['glue']['um']) if glue_on(settings) else dict.fromkeys(('send', 'receive', 'by_frequency', 'delay_us', 'delay_by_frequency_us'), 0.); both = math.hypot                # what different glue adds
        usual = (8, both(two['sensor_strength']*even, g['send'])), (8, both(two['sensor_strength']*even, g['receive'])), (40, both(two['by_frequency_strength'], g['by_frequency'])); times = (8, both(two['sensor_delay_us']*even, g['delay_us'])), (40, both(two['by_frequency_delay_us'], g['delay_by_frequency_us'])); self.prior_s = size((1, .1), *usual, (5, .01)); self.prior_t = size((1, .1), *times, (5, .01), (16, (settings['position_errors']['exact_mm']*2**.5 if exact(settings) == 'exact' and glue_on(settings) else two['position_mm'])*even)); self.prior_e = 1/.1**2
        self.all = torch.zeros(n, 4, 62+54+16+1, device=device); self.all[:, 0, :62] = self.strength; self.all[:, 1, 62:116] = self.delay; self.all[:, 2, 116:132] = place; self.all[:, 3, 132] = 1.               # log strength, delay (us), way (mm), slower (%) of every recording from all numbers of a scan

    # ------------------------------------------------------------ whole scan
    def whole(self, Y, B, freq, w, S, n, start):
        """Y, B [S*n, ..] envelopes of new and healthy recordings (Y every 8th sample), w [S, n] -> slower [S], fading [S] (natural logarithm at the end of the recording)."""
        from .prepare import at_time
        c = self.c; d = self.d; w0, mid = self.w0[freq][:, None], self.mid[freq][:, None]; t = (torch.arange(0, T, 8, device=d)*DT)[None]; x = t-mid; one = torch.ones((), device=d); power = Y.abs().square().sum(1).clamp_min(1e-20)
        def version(e): e = e[:, None]; v, _ = at_time(B, (x/(1+e)+mid)/DT); return v*torch.polar(one, -w0*e*x/(1+e))
        def miss(E):
            """1 - (how alike)^2 for every try [K, S], with an open strength and phase for every recording."""
            out = []
            for e in E.split(max(1, 6000//(S*n))): k = len(e); v = self.many(B, x, w0, mid, e, S, n); a = (v.conj()*Y).sum(2).abs().square()/(v.abs().square().sum(2).clamp_min(1e-20)*power); out.append(((1-a).reshape(k, S, n)*w).sum(2)/w.sum(1).clamp_min(1))
            return torch.cat(out)+.01*(E/c['largest_change'])**2
        def best(at, steps, h): E = (at[None]+h*torch.arange(-steps, steps+1, device=d)[:, None]).clamp(-c['largest_change'], c['largest_change']); J = miss(E); i = J.argmin(0)[None]; a, b, z = (J.gather(0, (i+k).clamp(0, 2*steps))[0] for k in (-1, 0, 1)); return E.gather(0, i)[0]+h*(.5*(a-z)/(a-2*b+z).clamp_min(1e-9)).clamp(-.5, .5)
        e = best(torch.zeros(S, device=d), round(c['largest_change']/2.5e-3), 2.5e-3) if start is None else start.float(); e = best(e, 4, 6e-4); e = best(e, 4, 1.5e-4)
        cut = lambda z: z[:, :z.shape[1]//10*10].reshape(len(z), 10, -1).sum(2); v = version(e.repeat_interleave(n)); quiet = lambda z: 25*2*(c['noise']**2)*z.mean(1, keepdim=True)/2; s, u = (cut(z)-quiet(z) for z in (Y.abs().square(), v.abs().square())); r = .5*(s.clamp_min(1e-12)/u.clamp_min(1e-12)).log()          # energy, not likeness: a defect sends waves elsewhere and makes them less alike, but it hardly removes energy
        tb = (torch.arange(10, device=d)+.5)/10; q = (u/u.sum(1, keepdim=True).clamp_min(1e-20))*((s > 0) & (u > 0))*w.flatten()[:, None]; k = torch.zeros(S, device=d); o = torch.zeros(S*n, 1, device=d); h = q
        for _ in range(4):                                         # straight line through log(strength), one slope per scan, one height per recording; parts that don't fit count less
            m = h.sum(1, keepdim=True).clamp_min(1e-9); tm, rm = (h*tb).sum(1, keepdim=True)/m, (h*r).sum(1, keepdim=True)/m; g = lambda z: z.sum(1).reshape(S, n).sum(1); k = g(h*(tb-tm)*(r-rm))/(g(h*(tb-tm)**2)+.02*(.4/max(self.fading, 1e-3))**2); o = rm-k.repeat_interleave(n)[:, None]*tm; z = r-o-k.repeat_interleave(n)[:, None]*tb; h = q/(1+(z/.2)**2)
        ok = w.sum(1) > 0; return e*ok, k*ok

    def many(self, B, x, w0, mid, e, S, n):
        from .prepare import at_time
        k = len(e); q = e[:, :, None, None].expand(-1, -1, n, 1).reshape(k, S*n, 1); at = (x[None]/(1+q)+mid[None])/DT; ok = (at >= 0) & (at <= T-1); i = at.clamp(0, T-1.001).floor().long(); z = at-i; b = B[None].expand(k, -1, -1); v = (b.gather(2, i)*(1-z)+b.gather(2, i+1)*z)*ok; return v*torch.polar(torch.ones((), device=self.d), -w0[None]*q*x[None]/(1+q))

    # ------------------------------------------------------------ per sensor
    def start_of_direct(self, Y, y, freq, far, fast):
        """Strength (log) and delay (us) of every recording from the first part of its direct arrival. Y, y [R, T] envelopes of the new and the already stretched healthy recording.
        -> likeness [R, tries], strength, delay for every try, how sure"""
        c = self.c; d = self.d; n = round(c['first_wave_us']*1e-6/DT); tries = torch.arange(-c['largest_delay_us'], c['largest_delay_us']+1e-6, .1, device=d); w0 = self.w0[freq][:, None]; first = (far/fast/DT).long()[:, None]; i = (first+torch.arange(-5, n+5, device=d)[None]).clamp(0, T-1); taper = torch.ones(n+10, device=d); taper[-5:] = torch.linspace(.9, .1, 5, device=d); Z = Y.gather(1, i)*taper; R = len(Y)
        at = i[:, None]-tries[None, :, None]*1e-6/DT; j = at.clamp(0, T-1.001).floor().long(); z = at.clamp(0, T-1.001)-j; v = (y[:, None].expand(-1, len(tries), -1).gather(2, j)*(1-z)+y[:, None].expand(-1, len(tries), -1).gather(2, j+1)*z)*taper*torch.polar(torch.ones((), device=d), -w0*tries[None]*1e-6)[:, :, None]
        a = (v.conj()*Z[:, None]).sum(2); p = v.abs().square().sum(2); quiet = (c['noise']**2)*(Y.abs().square().mean(1)+y.abs().square().mean(1))*(n+10); like = a.real/(p*Z.abs().square().sum(1)[:, None]).sqrt().clamp_min(1e-30); return tries, like, a, p, quiet

    def fit(self, X, prior, y, sure, own, S, guess=None, rounds=6):
        """Most likely numbers of every scan: y [R] = X [R, K] * numbers, with the usual sizes (prior [S, K], around guess) as prior; paths that don't fit count less. -> [S, K]"""
        K = X.shape[1]; X, y, sure, P = X.double(), y.double(), sure.double(), torch.diag_embed(prior.double()); g = torch.zeros(S, K, device=self.d, dtype=torch.float64) if guess is None else guess.double(); y = y-(X*g[own]).sum(1); w = 1/sure**2
        for _ in range(rounds): A = torch.zeros(S, K, K, dtype=torch.float64, device=self.d).index_add_(0, own, X[:, :, None]*X[:, None]*w[:, None, None])+P; b = torch.zeros(S, K, dtype=torch.float64, device=self.d).index_add_(0, own, X*(w*y)[:, None]); th = torch.linalg.solve(A, b); r = (y-(X*th[own]).sum(1))/sure; w = 1/sure**2/(1+(r/2.)**2)
        return (th+g).float()

    def estimate(self, raw, base, option, mask, group, phase, start=None, places=None):
        """raw, base [S, M, T], option, mask [S, M], group, phase [S, 2, 5] of the healthy plate; start [S]: training knows roughly how much slower the waves are; places: measured PZT positions of the
        new and the healthy plate, each [S, 8, 2] mm (NaN = not measured) or None (at its place). -> dict of numbers per scan"""
        from .prepare import analytic, carrier
        d = self.d; S, M = mask.shape; c = self.c; keep = (~mask).long().argsort(dim=1, stable=True)[:, :self.top]; g = torch.arange(S, device=d)[:, None]; row = mask.flatten().nonzero()[:, 0]; own = row//M; o = option.flatten()[row]; f = self.f[o]; line = dict(slower=torch.zeros(S, device=d), late=torch.zeros(S, device=d), fade=torch.zeros(S, device=d), strength=torch.zeros(S, 62, device=d), delay=torch.zeros(S, 54, device=d), place=torch.zeros(S, 16, device=d))
        if not len(row): return line
        with torch.no_grad():
            guess, sure = torch.zeros(S, 16, device=d), self.prior_t[None, 54:].expand(S, -1).clone()
            if places is not None:                                 # a measured PZT: the measured difference, as sure as the ruler; if only one plate was measured, the other may still be beside its place
                at = [(torch.full((S, 8, 2), torch.nan, device=d) if p is None else p.to(d).expand(S, 8, 2)).flatten(1)-XY.to(d).flatten()[None] for p in places]; known = [~torch.isnan(p) for p in at]; e2 = c['measured_error_mm']**2; guess = torch.nan_to_num(at[0])-torch.nan_to_num(at[1]); var = 1/sure; sure = 1/torch.where(known[0] & known[1], 2*e2, torch.where(known[0] | known[1], var+e2, var))
            if self.fixed: sure = torch.full_like(sure, 1e8)                # positions only as measured, or as planned; the signals change nothing
            R, H = raw.flatten(0, 1)[row], base.flatten(0, 1)[row]; scale = H.abs().amax(1, keepdim=True).clamp_min(1e-30); w0, mid, x, carry = carrier(f, T); Y, B = analytic(R/scale)*carry.conj(), analytic(H/scale)*carry.conj(); n = keep.shape[1]; where = torch.full((S*M,), -1, device=d); where[row] = torch.arange(len(row), device=d); k = where.reshape(S, M)[g, keep].flatten(); q = k.clamp_min(0); some = (k >= 0).float()
            e, fade = self.whole(Y[q, ::8]*some[:, None], B[q], f[q], some.reshape(S, n), S, n, start)
            # rough: strength and delay of the first direct wave
            y = self.like_new(B, f, e[own], torch.zeros(len(row), 1, device=d), fade[own], x, w0, mid); v = group/(1+e)[:, None, None]; tries, like, a, p, quiet = self.start_of_direct(Y, y, f, self.far[o], v[own, S0, f])
            pair = own*64+self.tx[o]*8+self.rx[o]; J = torch.zeros(S*64, len(tries), device=d).index_add_(0, pair, like)[pair]-.5*(tries/c['usual_delay_us'])[None]**2*.1; i = J.argmax(1)                                                          # the frequencies of one path share the coarse delay
            t = tries[i]; z = a.gather(1, i[:, None])[:, 0]; P = p.gather(1, i[:, None])[:, 0].clamp_min(1e-30); period = 2*math.pi/w0[:, 0]*1e6; late = t-z.angle()/w0[:, 0]*1e6; far = self.place[o]/(v[own, S0, f][:, None]*1e-3); X = torch.cat([self.delay[o], far], 1); size = (z.abs()/(P-quiet/2).clamp_min(.2*P)).clamp(.05, 20).log(); share = (quiet/P).clamp(max=25)
            sure_t = (.03**2+share*(1/w0[:, 0]*1e6)**2).sqrt(); sure_s = (.03**2+share).sqrt(); pt = torch.cat([self.prior_t[None, :54].expand(S, -1), sure], 1); gt = torch.cat([torch.zeros(S, 54, device=d), guess], 1); th = self.fit(X, pt, late, sure_t, own, S, gt)
            for _ in range(2): want = (X*th[own]).sum(1); late = late+((want-late)/period).round()*period; th = self.fit(X, pt, late, sure_t, own, S, gt)                                                             # a recording may be off by whole waves; its PZTs' other paths tell which
            st = self.fit(self.strength[o], self.prior_s[None].expand(S, -1), size, sure_s, own, S)
            line = dict(slower=e, late=th[:, 0]*1e-6, fade=fade, strength=st, delay=th[:, :54], place=th[:, 54:]); return self.together(Y, B, o, own, row, S, M, line, group, phase, guess, sure, w0, mid, x, carry) if c['rounds'] else line

    def together(self, Y, B, o, own, row, S, M, line, group, phase, guess, sure, w0, mid, x, carry):
        """All numbers of a scan and its one wave speed at once, from the direct S0 and A0 waves of all paths (Gauss-Newton). Two windows per recording, each with its own weight."""
        from .prepare import analytic
        c, d = self.c, self.d; f = self.f[o]; far = self.far[o][:, None]; r = torch.arange(len(o), device=d); x8 = x[:, ::8]; quiet = c['noise']**2*Y.abs().square().mean(1); J = self.all[o]; mean = torch.cat([torch.zeros(S, 116, device=d), guess, 100*line['slower'][:, None]], 1).double(); prior = torch.cat([self.prior_s[None].expand(S, -1), self.prior_t[None, :54].expand(S, -1), sure, torch.full((S, 1), self.prior_e, device=d)], 1).double(); th = torch.cat([line['strength'], line['delay'], line['place'], 100*line['slower'][:, None]], 1).double(); Z = Y[:, ::8]
        def numbers(th): th = th.float(); return dict(slower=th[:, 132]/100, late=th[:, 62]*1e-6, fade=line['fade'], strength=th[:, :62], delay=th[:, 62:116], place=th[:, 116:132])
        v = group[own]/(1+line['slower'][own])[:, None, None]; s, a = (far/v[r, k, f][:, None]-mid for k in (S0, A0)); long = 2*mid*c['second_wave_periods']/5; edge = lambda t, lo, hi: ((t-lo)/3e-6+.5).clamp(0, 1)*((hi-t)/3e-6+.5).clamp(0, 1); W = torch.stack([edge(x8, s, torch.minimum(s+c['first_wave_us']*1e-6, a.clamp_min(s+15e-6))), edge(x8, a, a+long)], 1); W[:, 1] *= 1-W[:, 0]
        P = (W*Z.abs().square()[:, None]).sum(2); there = P > 1e-12; P = P.clamp_min(1e-12); low = quiet[:, None]*W.sum(2)/P
        for _ in range(c['rounds']):
            q = numbers(th); y, sg, sp = self.version(B, o, own, q, group, phase, x, w0, mid, carry); y = analytic(y)*carry.conj(); dy = torch.gradient(y, spacing=DT, dim=1)[0][:, ::8]; y, sg, sp = y[:, ::8], sg[:, ::8], sp[:, ::8]; left = Z-y; i0 = 1j*w0
            D = torch.stack([y, -(dy+i0*y)*1e-6, -(dy*sg+i0*sp*y)*1e-3, -(dy+i0*y)*x8*1e-2], 1); G = torch.einsum('rkt,rat,rbt->rkab', W.to(D.dtype), D.conj(), D).real; b = torch.einsum('rkt,rat,rt->rka', W.to(D.dtype), D.conj(), left).real
            miss = (W*left.abs().square()[:, None]).sum(2)/P; m = torch.full((S*M, 2), torch.nan, device=d); m[row] = torch.where(there, miss, torch.nan); usual = m.reshape(S, -1).nanmedian(1).values.nan_to_num(1.)[own][:, None]+low+1e-4; u = there*c['evidence']/(usual*(1+miss/usual))/P
            G, b = (G*u[..., None, None]).sum(1).double(), (b*u[..., None]).sum(1).double(); GJ = torch.zeros(S*M, 4, 133, device=d, dtype=torch.float64); JJ = torch.zeros_like(GJ); JJ[row] = J.double(); GJ[row] = G@J.double(); bb = torch.zeros(S*M, 4, 1, device=d, dtype=torch.float64); bb[row] = b[..., None]
            JT = JJ.reshape(S, -1, 133).transpose(1, 2); A = JT@GJ.reshape(S, -1, 133)+torch.diag_embed(prior); th = th+torch.linalg.solve(A, (JT@bb.reshape(S, -1, 1))[..., 0]-prior*(th-mean))
        return numbers(th)

    # ------------------------------------------------------------ using the numbers
    def like_new(self, B, f, e, late, fade, x, w0, mid, turned=None):
        from .prepare import at_time
        e = e[:, None]; v, _ = at_time(B, ((x-late)/(1+e)+mid)/DT); return v*torch.polar(torch.exp(fade[:, None]*(x+mid)/(T*DT)), -w0*(e*x+(late if turned is None else turned))/(1+e))

    def shift(self, option, own, line): return (self.delay[option]*line['delay'][own]).sum(1)*1e-6

    def curves(self, y, option, own, line):
        """Strength and delay as smooth curves over frequency through the fitted numbers at the five burst frequencies, because glue also changes them inside one burst."""
        n = 2304; f = torch.fft.rfftfreq(n, DT, device=self.d); o = option-self.f[option]+torch.arange(5, device=self.d)[:, None]; s = (self.strength[o]*line['strength'][own]).sum(2).T; t = (self.delay[o]*line['delay'][own]).sum(2).T*1e-6
        q = ((f-1e5)/5e4).clamp(0, 3.999); i = q.long(); z = (q-i)[None]; g = lambda v: v[:, i]*(1-z)+v[:, i+1]*z; return torch.fft.irfft(torch.fft.rfft(y, n)*torch.polar(g(s).exp(), -2*math.pi*f*g(t)), n)[:, :y.shape[1]]

    def version(self, B, option, own, line, group, phase, x, w0, mid, carry):
        """Healthy envelopes -> signals as the PZTs of the new plate would have recorded them, and the slowness (burst, oscillation) with which a longer way was counted.
        Only the direct waves follow the position error; for later reflections from the edges the change of the way is not known."""
        from .prepare import same_burst
        f = self.f[option]; e = line['slower'][own]; more = (self.place[option]*line['place'][own]).sum(1)[:, None]/1e3; far = self.far[option][:, None]; v, p = (z[own]/(1+e)[:, None, None] for z in (group, phase)); sg, sp = slowness(x, far, v, p, f); fall = 1-((x-far/v[torch.arange(len(f), device=self.d), A0, f][:, None]-mid)/20e-6).clamp(0, 1); sg, sp = sg*fall, sp*fall
        y = self.like_new(B, f, e, more*sg, line['fade'][own], x, w0, mid, more*sp); return self.curves((same_burst(y, e, -w0[:, 0]*e/(1+e), mid)*carry).real, option, own, line), sg, sp

    def __call__(self, raw, base, option, own, line, group, phase):
        """Flat [R, T] volts -> the healthy recordings as the PZTs of the new plate would have recorded them."""
        from .prepare import analytic, at_time, carrier
        w0, mid, x, carry = carrier(self.f[option], T); scale = base.abs().amax(1, keepdim=True).clamp_min(1e-30); B = analytic(base/scale)*carry.conj(); y, _, _ = self.version(B, option, own, line, group, phase, x, w0, mid, carry); _, ok = at_time(B, (x/(1+line['slower'][own])[:, None]+mid)/DT); return torch.where(ok, y*scale, raw)
