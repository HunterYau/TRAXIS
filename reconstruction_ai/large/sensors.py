"""Healthy scan from ANOTHER plate: its PZTs are other pieces, glued by hand at slightly other places, and the plate and the amplifier are not the same.

What is estimated, always from recordings, never from the defect map:
  whole scan   how much slower the waves are, and how the strength changes along the recording (fading). A constant strength and phase per recording are left open here, so unknown sensors don't disturb it.
  per sensor   strength and delay of every PZT, how both change with frequency, and its position error. They are fitted to the START of the direct arrival only.
The start of the direct arrival is the only part a defect can hardly touch: every echo takes a detour and comes later. A defect that lies almost ON the straight line has no detour, so for such a
path no moment is safe. Therefore one PZT is always judged by all its paths together, and paths that don't fit the others count less. With few recordings the numbers are pulled towards "no difference"."""
import math

import numpy as np
import torch

from .core import DT, OPT, T

S0, A0 = 0, 1
XY = torch.tensor(OPT.sensors, dtype=torch.float32)


def speed_of(arrival, metres, group, freq):
    """Speed [R, n] of the wave that travelled `metres` [R, 1] and arrives `arrival` [.., n] seconds after the burst started: between S0 and A0. group [R, 2, 5] m/s."""
    r = torch.arange(len(freq), device=freq.device); fast, slow = group[r, S0, freq][:, None], group[r, A0, freq][:, None]; return torch.minimum(torch.maximum(metres/arrival.clamp_min(1e-6), slow), fast)


class Moved:
    """Makes recordings of PZTs that sit a little beside their place. A finished recording can only be shifted in time, so: the direct wave by its true change of path at the speed of the wave that arrives
    at that moment; the wave to the defect and back by its own true change of path; everything later (reflections from the edges) by the same position error seen from other, random directions."""

    def __init__(self, device):
        self.xy = XY.to(device); a = np.random.default_rng(11).uniform(0, 2*np.pi, (2, 280, 12, 2)); self.turn = torch.tensor(np.stack([np.cos(a), np.sin(a)], -1), dtype=torch.float32, device=device); self.d = device

    def __call__(self, error, own, option, tx, rx, freq, mid, group, spots=None):
        """error [B, 8, 2] mm, spots [R, k, 2] mm (missing: NaN) -> delay [R, T] seconds."""
        a, b = self.xy[tx], self.xy[rx]; p, q = error[own, tx], error[own, rx]
        if spots is None: far = (b-a).norm(dim=1); more = (b+q-a-p).norm(dim=1)-far; late = self.turn[0]
        else: go = lambda u, v: (spots-u[:, None]).norm(dim=2)+(spots-v[:, None]).norm(dim=2); far = go(a, b); more = torch.nan_to_num((go(a+p, b+q)-far).nanmean(1)); far = torch.nan_to_num(far.nanmean(1)); late = self.turn[1]
        t = (torch.arange(T, device=self.d)*DT)[None]-mid; far, more = far[:, None]/1e3, more[:, None]/1e3; first = more/speed_of(t, far, group, freq); slow = group[torch.arange(len(freq), device=self.d), A0, freq][:, None]
        w = ((t-far/slow-mid)/20e-6).clamp(0, 1); at = ((t+mid)/40e-6).clamp(0, 10.999); i = at.long(); z = (at-i); late = late[option]; path = (late*torch.stack([p, q], 1)[:, None]).sum((2, 3))/1e3; return first*(1-w)+w*(path.gather(1, i.expand(len(tx), -1))*(1-z)+path.gather(1, (i+1).expand(len(tx), -1))*z)/slow


class Sensors:
    """All numbers of one scan against the healthy scan of another plate. signals are [R, T] volts, flat over scans; own [R] = number of the scan."""

    def __init__(self, settings, device):
        from .prepare import MID, W0
        self.c = settings['other_plate']; self.d = device; self.w0, self.mid = W0.to(device), MID.to(device); self.top = settings['lining_up']['recordings']; self.fading = max(abs(math.log(v)) for v in settings['C']['of_each_plate']['fading_at_the_end']); f, a, b = (torch.tensor(v, device=device) for v in (OPT.freq, OPT.tx, OPT.rx)); n = 280; one = torch.nn.functional.one_hot; self.f, self.tx, self.rx = f, a, b
        xy = XY.to(device); u = xy[b]-xy[a]; self.far = u.norm(dim=1)/1e3; u = u/u.norm(dim=1, keepdim=True); pf = one(a*5+f, 40).float()+one(b*5+f, 40).float(); cable = one(f, 5).float(); ones = torch.ones(n, 1, device=device); place = torch.zeros(n, 16, device=device); r = torch.arange(n, device=device)
        for k in (0, 1): place[r, 2*a+k] -= u[:, k]; place[r, 2*b+k] += u[:, k]                        # change of the direct path in mm per mm of position error
        c = self.c; self.strength = torch.cat([ones, one(a, 8).float(), one(b, 8).float(), pf, cable], 1); self.delay = torch.cat([ones, one(a, 8).float()+one(b, 8).float(), pf, cable], 1); self.place = place
        size = lambda *v: torch.cat([torch.full((k,), 1/s**2, device=device) for k, s in v]); e = c['expected']; self.prior_s = size((1, .5), (16, e['strength']), (45, e['by_frequency_strength'])); self.prior_t = size((1, .3), (8, e['delay_us']), (45, e['by_frequency_delay_us']), (16, e['position_mm']))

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
            m = h.sum(1, keepdim=True).clamp_min(1e-9); tm, rm = (h*tb).sum(1, keepdim=True)/m, (h*r).sum(1, keepdim=True)/m; g = lambda z: z.sum(1).reshape(S, n).sum(1); k = g(h*(tb-tm)*(r-rm))/(g(h*(tb-tm)**2)+.02); o = rm-k.repeat_interleave(n)[:, None]*tm; z = r-o-k.repeat_interleave(n)[:, None]*tb; h = q/(1+(z/.2)**2)
        ok = w.sum(1) > 0; lim = 1.2*2*self.fading; return e*ok, k.clamp(-lim, lim)*ok

    def many(self, B, x, w0, mid, e, S, n):
        from .prepare import at_time
        k = len(e); q = e[:, :, None, None].expand(-1, -1, n, 1).reshape(k, S*n, 1); at = (x[None]/(1+q)+mid[None])/DT; ok = (at >= 0) & (at <= T-1); i = at.clamp(0, T-1.001).floor().long(); z = at-i; b = B[None].expand(k, -1, -1); v = (b.gather(2, i)*(1-z)+b.gather(2, i+1)*z)*ok; return v*torch.polar(torch.ones((), device=self.d), -w0[None]*q*x[None]/(1+q))

    # ------------------------------------------------------------ per sensor
    def start_of_direct(self, Y, y, freq, far, fast):
        """Strength (log) and delay (us) of every recording from the first `window_us` of its direct arrival. Y, y [R, T] envelopes of the new and the already stretched healthy recording.
        -> likeness [R, tries], strength, delay for every try, how sure"""
        c = self.c; d = self.d; n = round(c['window_us']*1e-6/DT); tries = torch.arange(-c['largest_delay_us'], c['largest_delay_us']+1e-6, .1, device=d); w0 = self.w0[freq][:, None]; first = (far/fast/DT).long()[:, None]; i = (first+torch.arange(-5, n+5, device=d)[None]).clamp(0, T-1); taper = torch.ones(n+10, device=d); taper[-5:] = torch.linspace(.9, .1, 5, device=d); Z = Y.gather(1, i)*taper; R = len(Y)
        at = i[:, None]-tries[None, :, None]*1e-6/DT; j = at.clamp(0, T-1.001).floor().long(); z = at.clamp(0, T-1.001)-j; v = (y[:, None].expand(-1, len(tries), -1).gather(2, j)*(1-z)+y[:, None].expand(-1, len(tries), -1).gather(2, j+1)*z)*taper*torch.polar(torch.ones((), device=d), -w0*tries[None]*1e-6)[:, :, None]
        a = (v.conj()*Z[:, None]).sum(2); p = v.abs().square().sum(2); quiet = (c['noise']**2)*(Y.abs().square().mean(1)+y.abs().square().mean(1))*(n+10); like = a.real/(p*Z.abs().square().sum(1)[:, None]).sqrt().clamp_min(1e-30); return tries, like, a, p, quiet

    def fit(self, X, prior, y, sure, own, S, rounds=6):
        """Most likely numbers of every scan: y [R] = X [R, K] * numbers, with the usual sizes as prior; paths that don't fit count less. -> [S, K]"""
        K = X.shape[1]; th = torch.zeros(S, K, device=self.d, dtype=torch.float64); X, y, sure, P = X.double(), y.double(), sure.double(), torch.diag(prior.double()); w = 1/sure**2
        for _ in range(rounds): A = torch.zeros(S, K, K, dtype=torch.float64, device=self.d).index_add_(0, own, X[:, :, None]*X[:, None]*w[:, None, None])+P; b = torch.zeros(S, K, dtype=torch.float64, device=self.d).index_add_(0, own, X*(w*y)[:, None]); th = torch.linalg.solve(A, b); r = (y-(X*th[own]).sum(1))/sure; w = 1/sure**2/(1+(r/2.)**2)
        return th.float()

    def estimate(self, raw, base, option, mask, group, start=None):
        """raw, base [S, M, T], option, mask [S, M], group [S, 2, 5] of the healthy plate; start [S]: training knows roughly how much slower the waves are. -> dict of numbers per scan"""
        from .prepare import analytic, carrier
        d = self.d; S, M = mask.shape; c = self.c; keep = (~mask).long().argsort(dim=1, stable=True)[:, :self.top]; g = torch.arange(S, device=d)[:, None]; row = mask.flatten().nonzero()[:, 0]; own = row//M; o = option.flatten()[row]; f = self.f[o]; line = dict(slower=torch.zeros(S, device=d), late=torch.zeros(S, device=d), fade=torch.zeros(S, device=d), strength=torch.zeros(S, self.strength.shape[1], device=d), delay=torch.zeros(S, self.delay.shape[1]+16, device=d))
        if not len(row): return line
        with torch.no_grad():
            R, H = raw.flatten(0, 1)[row], base.flatten(0, 1)[row]; scale = H.abs().amax(1, keepdim=True).clamp_min(1e-30); w0, mid, x, carry = carrier(f, T); Y, B = analytic(R/scale)*carry.conj(), analytic(H/scale)*carry.conj(); n = keep.shape[1]; where = torch.full((S*M,), -1, device=d); where[row] = torch.arange(len(row), device=d); k = where.reshape(S, M)[g, keep].flatten(); q = k.clamp_min(0); some = (k >= 0).float()
            e, fade = self.whole(Y[q, ::8]*some[:, None], B[q], f[q], some.reshape(S, n), S, n, start)
            y = self.like_new(B, f, e[own], torch.zeros(len(row), 1, device=d), fade[own], x, w0, mid); v = group/(1+e)[:, None, None]; tries, like, a, p, quiet = self.start_of_direct(Y, y, f, self.far[o], v[own, S0, f])
            pair = own*64+self.tx[o]*8+self.rx[o]; J = torch.zeros(S*64, len(tries), device=d).index_add_(0, pair, like)[pair]-.5*(tries/c['usual_delay_us'])[None]**2*.1; i = J.argmax(1)                                                          # the frequencies of one path share the coarse delay
            t = tries[i]; z = a.gather(1, i[:, None])[:, 0]; P = p.gather(1, i[:, None])[:, 0].clamp_min(1e-30); period = 2*math.pi/w0[:, 0]*1e6; late = t-z.angle()/w0[:, 0]*1e6; far = self.place[o]/(v[own, S0, f][:, None]*1e-3); X = torch.cat([self.delay[o], far], 1); size = (z.abs()/(P-quiet/2).clamp_min(.2*P)).clamp(.05, 20).log(); share = (quiet/P).clamp(max=25)
            sure_t = (.03**2+share*(1/w0[:, 0]*1e6)**2).sqrt(); sure_s = (.03**2+share).sqrt(); th = self.fit(X, self.prior_t, late, sure_t, own, S)
            for _ in range(2): want = (X*th[own]).sum(1); late = late+((want-late)/period).round()*period; th = self.fit(X, self.prior_t, late, sure_t, own, S)                                                                # a recording may be off by whole waves; its PZTs' other paths tell which
            st = self.fit(self.strength[o], self.prior_s, size, sure_s, own, S); return dict(slower=e, late=th[:, 0]*1e-6, fade=fade, strength=st, delay=th)

    # ------------------------------------------------------------ using the numbers
    def like_new(self, B, f, e, late, fade, x, w0, mid):
        from .prepare import at_time
        e = e[:, None]; v, _ = at_time(B, ((x-late)/(1+e)+mid)/DT); return v*torch.polar(torch.exp(fade[:, None]*(x+mid)/(T*DT)), -w0*(e*x+late)/(1+e))

    def shift(self, option, own, line): return (self.delay[option]*line['delay'][own, :-16]).sum(1)*1e-6

    def curves(self, y, option, own, line):
        """Strength and delay as smooth curves over frequency through the fitted numbers at the five burst frequencies, because glue also changes them inside one burst."""
        n = 2304; f = torch.fft.rfftfreq(n, DT, device=self.d); o = option-self.f[option]+torch.arange(5, device=self.d)[:, None]; s = (self.strength[o]*line['strength'][own]).sum(2).T; t = (self.delay[o]*line['delay'][own, :-16]).sum(2).T*1e-6
        q = ((f-1e5)/5e4).clamp(0, 3.999); i = q.long(); z = (q-i)[None]; g = lambda v: v[:, i]*(1-z)+v[:, i+1]*z; return torch.fft.irfft(torch.fft.rfft(y, n)*torch.polar(g(s).exp(), -2*math.pi*f*g(t)), n)[:, :y.shape[1]]

    def __call__(self, raw, base, option, own, line, group):
        """Flat [R, T] volts -> the healthy recordings as the PZTs of the new plate would have recorded them."""
        from .prepare import analytic, at_time, carrier, same_burst
        f = self.f[option]; w0, mid, x, carry = carrier(f, T); scale = base.abs().amax(1, keepdim=True).clamp_min(1e-30); e = line['slower'][own]; more = (self.place[option]*line['delay'][own, -16:]).sum(1)[:, None]/1e3; far = self.far[option][:, None]; v = group[own]/(1+e)[:, None, None]; slow = v[torch.arange(len(f), device=self.d), A0, f][:, None]
        late = more/speed_of(x, far, v, f)*(1-((x-far/slow-mid)/20e-6).clamp(0, 1)); B = analytic(base/scale)*carry.conj(); _, ok = at_time(B, ((x-late)/(1+e[:, None])+mid)/DT); y = self.like_new(B, f, e, late, line['fade'][own], x, w0, mid); y = same_burst(y, e, -w0[:, 0]*e/(1+e), mid); return torch.where(ok, self.curves((y*carry).real*scale, option, own, line), raw)
