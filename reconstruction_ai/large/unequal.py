"""Two plates that are not equally thick, or whose waves run at another speed along the rolling direction. Switched on with other_plate.plate_difference = "thickness and direction" (asked for by the user on 2026-12-28).

The older correction (calculated.py) knows one speed change per plate. Here every plate has three numbers, estimated from its recordings together with everything else:
  thickness   mm more than the simulated plate: S0 and A0 change by their own amounts, k(f) -> k(f (1+e)) / (1+e), the scaling law of Lamb waves
  direction   speed (1 + a cos 2 angle), the same share for S0 and A0; the rolling direction lies along one side of the plate
  speed       all speeds alike (temperature, metal)

How. The calculated healthy signals are split into S0 and A0 and by travelled distance, as in differences.py, so the whole recording with its reflections from the edges can be changed.
  1. a grid of (thickness, direction, speed) gives a first guess for each of the two plates: no strength or phase is trusted there, only the shape
  2. the healthy scan is described: its three numbers, strength, delay, position and glue of its PZTs, all against the simulated plate
  3. the calculated change from the healthy to the tested plate is ADDED to the measured healthy recordings, and the differences between the plates are fitted as before, now with thickness and direction.
     Two starting points are tried (the guess of step 1, and "no difference"), the one that fits better is kept
Only the direct S0 and A0 waves are used for fitting, so the later signal of a hole has little influence. The arrival times that the AI is given follow the thickness and direction of the tested plate.

A measured difference in thickness (tested minus healthy, mm) with its error (standard deviation) is a starting point that the signals can still correct. True values are never used here.
WARNING: differences.py makes these effects with the same calculated waves. A check with it is too kind."""
import math

import numpy as np
import torch

from .calculated import Calculated
from .core import DT, HERE, KHZ, OPT, T, THICK
from .differences import Waves
from .positions import PAIRS, Exact
from .sensors import A0, S0

NAME = 'thickness and direction'; LONG, FEW = 3000, 375          # samples of the inverse FFTs: 0.2 us and 1.6 us apart, both 600 us long
GRID = dict(thickness=np.linspace(-.16, .16, 9), direction=np.linspace(-.02, .02, 11), speed=np.linspace(-.05, .05, 51))
UNIT = (.01, .001, .01)          # thickness (mm), direction, speed: size of 1 in the fit
KEEP = ('strength', 'delay', 'place', 'glue', 'fade', 'thickness', 'direction', 'slower')


def on(settings): return settings['other_plate'].get('plate_difference', 'speed') == NAME


class Shift:
    """Calculated healthy signals of a plate with any thickness, direction and speed, on a third of the simulator's frequencies (600 us are enough for 400 us recordings)."""

    def __init__(self, device, H, C):
        """H [56, 3, 807]: S0, A0, rest. C [56, 8, 2, 807]: change per mm and glue number, S0 and A0."""
        from scipy.interpolate import CubicSpline
        w = self.w = Waves(device); self.d = device; put = lambda v, t=torch.float32: torch.tensor(np.asarray(v), dtype=t, device=device); first = np.round(w.f*1800e-6).astype(int); self.few = put(np.flatnonzero(first % 3 == 0), torch.long); self.bins = put(first[first % 3 == 0]//3, torch.long); self.f = put(w.f)[self.few]; self.f64 = put(w.f, torch.float64)[self.few]
        a, b = (torch.tensor(OPT.sensors[[p[k] for p in PAIRS]], dtype=torch.float32, device=device) for k in (0, 1)); _, turn = w.ways(a, b, None, np.zeros(4)); self.modes = []; self.knots = put(w.f, torch.float64)
        for m, P, far in ((0., torch.cat([H[:, :1], C[:, :, 0]], 1), 2400.), (1., torch.cat([H[:, 1:2], C[:, :, 1]], 1), 1420.), (.5, H[:, 2:3], 2400.)):
            k = w.mix(w.k, m); s = CubicSpline(w.f, k); n = int(np.searchsorted(w.L, far)); A = (P.flatten(0, 1) @ w.there[m][:, :n]).reshape(56, -1, n).transpose(1, 2); L, c = w.Lt[:n], turn[:, :n]; A = torch.cat([A, A[:, :, :1]*c[:, :, None], A[:, :, :1]*L[None, :, None]], 2); q = (put(s.c, torch.float64), L, c, A); every = torch.arange(56, device=device); old = self._sum(q, *self._k(q[0], torch.zeros(1, 3, device=device))[:1], torch.zeros(1, device=device), 0*every, every); self.modes.append((*q, old))
        total = torch.cat([H.sum(1, keepdim=True), C.sum(2)], 1); t = torch.arange(9000, device=device); t = torch.where(t < 8600, t, t-9000)*DT*1e6; cut = ((580-t)/100).clamp(0, 1); z = torch.zeros(56, 9, 9000, dtype=torch.complex64, device=device); z[:, :, put(first, torch.long)] = total; y = (torch.fft.ifft(z)*cut).reshape(56, 9, 3, 3000).sum(2); self.plain = torch.fft.fft(y)[:, :, self.bins]*1.

    def _k(self, c, x):
        """x [S, 3]: thickness (mm), direction, speed -> wave number [S, F] and its change per thickness (mm) and per speed."""
        x = x.double(); e, v = (x[:, :1]/THICK, x[:, 2:]); at = self.f64[None]*(1+e)*(1+v); i = torch.bucketize(at, self.knots).sub(1).clamp(0, len(self.knots)-2); u = at-self.knots[i]; a, b, g, h = c[:, i]; k = ((a*u+b)*u+g)*u+h; s = (3*a*u+2*b)*u+g; return k/(1+e), (s*self.f64*(1+v)/(1+e)-k/(1+e)**2)/THICK, s*self.f64

    def _sum(self, mode, k, a, s, p, only=False, block=32):
        """Waves of the paths p [N] of the scans s [N]: [N, columns, F]. only: just the signal itself."""
        _, L, c, A, *_ = mode; one = torch.ones((), device=self.d); k = k.float(); A = A[:, :, :1] if only else A; out = []          # single precision: a phase is right to 0.0003
        for i, q in zip(s.split(block), p.split(block)): E = torch.polar(one, k[i][:, :, None]*torch.addcmul(-L, a[i][:, None], c[q])[:, None]); out.append(torch.bmm(E, A[q]).transpose(1, 2))
        return torch.cat(out)

    def __call__(self, x, slopes=True, which=None):
        """-> [S, 56, 12, F]: signal, its 8 changes, and its change per thickness (mm), direction, speed. slopes False: only the signal [S, 56, 1, F]. which (s, p): only the paths p [N] of the scans s [N], result [N, ...]"""
        s, p = which or (torch.arange(len(x), device=self.d).repeat_interleave(56), torch.arange(56, device=self.d).repeat(len(x))); a = x[:, 1].float(); Z = self.plain[p] if slopes else self.plain[p, :1]; D = torch.zeros(len(s), 3, len(self.f), dtype=torch.complex64, device=self.d)
        for mode in self.modes:
            k, by_t, by_v = self._k(mode[0], x); y = self._sum(mode, k, a, s, p, not slopes)
            if not slopes: Z = Z+y-mode[4][p, :1]; continue
            n = y.shape[1]-2; Z = torch.cat([Z[:, :n]+y[:, :n]-mode[4][p, :n], Z[:, n:]], 1); j = lambda v: 1j*v.float()[s]; far = y[:, n+1]-a[s][:, None]*y[:, n]; D[:, 0] -= j(by_t)*far; D[:, 1] += j(k)*y[:, n]; D[:, 2] -= j(by_v)*far
        Z = torch.cat([Z, D], 1) if slopes else Z; return Z if which else Z.reshape(len(x), 56, *Z.shape[1:])


def same(x, y):
    """Exactly the same thickness, direction and speed: only then a result is used again, so nothing changes."""
    return x.shape == y.shape and torch.equal(x, y)


class Unequal(Calculated):
    memo = (); kept = None
    starts = 2          # starting points of the fit; Batches uses 1 for training examples with many recordings (training.one_start_from)

    def __init__(self, settings, device):
        from .glue import Table
        super().__init__(settings, device); d = device; z = np.load(HERE/'glue_tables/move.npz'); E = Exact(d); p = torch.arange(56, device=d); f = z['frequency_hz']; q = [int(np.flatnonzero(np.isclose(z['burst_hz'], k*1e3))[0]) for k in KHZ]; H = torch.tensor(z['response'].astype(np.complex64), device=d); X = E.X
        B = Table(d); u = torch.linspace(10, 60, 101, device=d); a = torch.stack([B.send(u).log(), B.receive(u).log()], 1); a = a-a.mean(0, keepdim=True); _, s, V = torch.linalg.svd(torch.view_as_real(a).flatten(1), full_matrices=False); v = torch.view_as_complex((V[:2]*s[:2, None]*(2/len(u))**.5).reshape(2, 2, 2, -1, 2).contiguous())          # as in calculated.world
        C = torch.stack([*E.slopes(E.back[p]).unbind(1), *E.slopes(p).unbind(1), *(X*v[k, 0] for k in (0, 1)), *(X*v[k, 1] for k in (0, 1))], 1); self.shift_ = Shift(d, torch.cat([X, (H-X.sum(1))[:, None]], 1), C)
        g = self.shift_; self.pair = torch.tensor([PAIRS.index((int(a), int(b))) for a, b in zip(OPT.tx, OPT.rx)], device=d); burst = torch.tensor(z['burst_filter'][q].astype(np.complex64), device=d)*float(z['scale']); self.burst = burst[:, g.few]*4500; o = torch.arange(280, device=d); self.top_ = torch.ones(280, 1, device=d); y = self.at(o, g.plain[None, :, :1], 0*o, None, None, LONG); self.top_ = (y*self._carry(self.f, LONG)).real.abs().amax(2)          # [280, 1]
        self.one_start = (settings.get('preparation') or {}).get('one_start_from', 0); c = self.c; self.own = self._sizes([(1, .3), (16, .08), (40, .02), (5, .1), (1, .3), (8, .1), (40, .04), (5, .2), (16, settings['position_errors']['exact_mm']), (16, 1.), (1, c.get('usual_thickness_mm', .1)/UNIT[0]), (1, c.get('usual_direction', .01)/UNIT[1]), (1, 3.)]); self.extra = c.get('usual_thickness_difference_mm', .05)/UNIT[0], c.get('usual_direction_difference', .005)/UNIT[1], c.get('usual_speed_difference', .003)/UNIT[2]
        J = torch.zeros(280, 13, 151, device=d); J[:, :10, :148] = torch.cat([self.J[:, :2, :148], self.J[:, 3:, :148]], 1); J[:, 10, 148] = J[:, 11, 149] = J[:, 12, 150] = 1.; self.J3 = J; self.book = None

    def _sizes(self, v): return torch.cat([torch.full((k,), 1/s**2, device=self.d, dtype=torch.float64) for k, s in v])

    def _carry(self, f, n):
        step = DT*LONG/n; m = round(T*n/LONG); x = (torch.arange(m, device=self.d)*step)[None]-self.mid[f][:, None]; return torch.polar(torch.ones((), device=self.d), self.w0[f][:, None]*x)[:, None]

    # ------------------------------------------------------------ calculated signals of a described plate
    def at(self, o, Z, own, strength, delay, n):
        """Envelopes [R, columns, samples] of recordings o. Z [S, 56, columns, F], or with own = (row of every recording,): [N, columns, F]; strength (log) and delay (us) [R, 5] at the five burst frequencies, or None."""
        g = self.shift_; y = (Z[own[0]] if isinstance(own, tuple) else Z[own, self.pair[o]])*self.burst[self.f[o]][:, None]
        if strength is not None: q = ((g.f-1e5)/5e4).clamp(0, 3.999); i = q.long(); z = (q-i)[None]; r = lambda v: v[:, i]*(1-z)+v[:, i+1]*z; y = y*torch.polar(r(strength).exp(), -2e-6*math.pi*g.f*r(delay))[:, None]
        z = torch.zeros(len(o), y.shape[1], n, dtype=torch.complex64, device=self.d); z[:, :, g.bins] = y; return (torch.fft.ifft(z)*(2*n/LONG)/9000*3)[:, :, :round(T*n/LONG)]*self._carry(self.f[o], n).conj()/self.top_[o][:, None]

    def curve(self, o, own, line): i = o-self.f[o]+torch.arange(5, device=self.d)[:, None]; return (self.strength[i]*line['strength'][own]).sum(2).T, (self.delay[i]*line['delay'][own]).sum(2).T

    def waves(self, x, code):
        """Shift for the paths code = scan*56+path. The last two results are remembered, because the fit asks for the same plate again at the end of one step and the start of the next."""
        for y, c, Z in self.memo:
            if same(x, y) and c.shape == code.shape and torch.equal(c, code): return Z
        Z = self.shift_(x, True, (code//56, code % 56)); self.memo = [(x, code, Z), *self.memo[:1]]; return Z

    def plate(self, o, own, line, n, x=None):
        """The healthy recordings of the plate described by `line`, and their 8+3 changes. x [S, 3]: another thickness, direction, speed."""
        x = torch.stack([line[k] for k in ('thickness', 'direction', 'slower')], 1) if x is None else x; code, back = torch.unique(own*56+self.pair[o], return_inverse=True); y = self.at(o, self.waves(x, code), (back,), *self.curve(o, own, line), n); k = self.changes(o, own, line['place'], line['glue']); t = torch.arange(y.shape[2], device=self.d)/y.shape[2]; y = y*torch.exp(line['fade'][own][:, None]*t)[:, None]; y[:, 0] += torch.einsum('rk,rkt->rt', k.to(y.dtype), y[:, 1:9]); return y

    # ------------------------------------------------------------ first guess
    def tables(self):
        """Direct waves of all recordings for every point of the grid, 1.6 us apart, size 1: numbers [280, points, 40] x shapes [280, 40, n], because these waves are mixes of a few shapes."""
        if self.book is None:
            x = torch.tensor(np.stack(np.meshgrid(*GRID.values(), indexing='ij'), -1).reshape(-1, 3), dtype=torch.float64, device=self.d); o = torch.arange(280, device=self.d); k = len(o); t = self._times(FEW); g = torch.tensor(self._speeds('group'), dtype=torch.float32, device=self.d); s, a = (self.far/g[m, self.f] for m in (S0, A0)); lo, hi = (s-5e-6)[:, None], (a+2.6*self.mid[self.f])[:, None]; self.look = ((t-lo)/3e-6+.5).clamp(0, 1)*((hi-t)/6e-6+.5).clamp(0, 1); self.grid = x; n = int((self.look > 0).any(0).nonzero().max())+1; self.look = self.look[:, :n]; out = []
            for q in x.split(32): y = self.at(o.repeat(len(q)), self.shift_(q, False), torch.arange(len(q), device=self.d).repeat_interleave(k), None, None, FEW)[:, 0, :n].reshape(len(q), k, n)*self.look; out.append(y/y.abs().square().sum(2, keepdim=True).sqrt())
            K = torch.cat(out).transpose(0, 1); _, V = torch.linalg.eigh(torch.bmm(K.transpose(1, 2), K.conj())); V = V[:, :, -40:].transpose(1, 2); self.book = torch.bmm(K, V.conj().transpose(1, 2)), V; self.lost = float((K-torch.bmm(*self.book)).abs().square().sum(2).amax())
        return self.book

    def _times(self, n): return (torch.arange(round(T*n/LONG), device=self.d)*DT*LONG/n)[None]

    @staticmethod
    def _speeds(k):
        from .store import wave_speeds
        return wave_speeds()[k]

    def guess(self, Y, o, own, w, S):
        """Y [n, 250] envelopes, 1.6 us apart, of recordings o [n] of scans own [n], weights w -> [S, 3] thickness, direction, speed that fit best. A scan without recordings: 0."""
        U, V = self.tables(); q = w > 0; o, own = o[q], own[q]; out = torch.zeros(S, 3); size = [len(v) for v in GRID.values()]
        if not len(o): return out.to(self.d)
        y = Y[q][:, :V.shape[2]]*self.look[o]; y = y/y.abs().square().sum(1, keepdim=True).sqrt().clamp_min(1e-30); order = o.argsort(stable=True); count = torch.bincount(o, minlength=280); first = count.cumsum(0)-count; slot = torch.empty_like(o); slot[order] = torch.arange(len(o), device=self.d)-first[o[order]]; Z = torch.zeros(280, int(count.max()), V.shape[2], dtype=y.dtype, device=self.d); Z[o, slot] = y          # recordings of the same kind together: one multiplication for all scans
        a = torch.bmm(U.conj(), torch.bmm(V.conj(), Z.transpose(1, 2))).abs().square(); J = torch.zeros(S, len(self.grid), device=self.d).index_add_(0, own, (1-a[o, :, slot]).clamp_min(0).sqrt()); n = torch.bincount(own, minlength=S); J = J/n.clamp_min(1)[:, None]+.02*(self.grid[:, 0]/.1).square().float()+.02*(self.grid[:, 1]/.015).square().float()+.01*(self.grid[:, 2]/.03).square().float(); J = J.reshape(S, *size).cpu().numpy(); n = n.tolist()
        for s in range(S):
            if not n[s]: continue
            i = np.unravel_index(int(J[s].argmin()), size)
            for ax, v in enumerate(GRID.values()):
                j = i[ax]; out[s, ax] = float(v[j])
                if 0 < j < len(v)-1: l, m, r = (float(J[s][tuple(i[b] if b != ax else j+k for b in range(3))]) for k in (-1, 0, 1)); out[s, ax] += float(v[1]-v[0])*float(np.clip(.5*(l-r)/max(l-2*m+r, 1e-9), -.5, .5))
        return out.to(self.d)

    # ------------------------------------------------------------ fitting
    def fit(self, X, prior, y, sure, own, S, guess=None, rounds=6):
        """As in sensors.py, with one multiplication per scan instead of one matrix per recording."""
        K = X.shape[1]; X, y, sure, P = X.double(), y.double(), sure.double(), torch.diag_embed(prior.double()); g = torch.zeros(S, K, device=self.d, dtype=torch.float64) if guess is None else guess.double(); y = y-(X*g[own]).sum(1); w = 1/sure**2
        count = torch.bincount(own, minlength=S); first = count.cumsum(0)-count; slot = torch.arange(len(own), device=self.d)-first[own]; far = torch.zeros(S, int(count.max()), K, dtype=torch.float64, device=self.d); far[own, slot] = X; there = far.transpose(1, 2)          # recordings of a scan lie together (own is sorted)
        for _ in range(rounds): v = torch.zeros(far.shape[:2], dtype=torch.float64, device=self.d); v[own, slot] = w; b = torch.zeros_like(v); b[own, slot] = w*y; th = torch.linalg.solve(torch.bmm(there, far*v[..., None])+P, torch.bmm(there, b[..., None])[..., 0]); r = (y-(X*th[own]).sum(1))/sure; w = 1/sure**2/(1+(r/2.)**2)
        return (th+g).float()

    def rough(self, Y, y, o, own, S, v, usual_s, usual_t, place, sure):
        """Strength and delay of every PZT from the first direct wave (as in sensors.py): finds the right period."""
        f = self.f[o]; w0 = self.w0[f]; c = self.c; tries, like, a, p, quiet = self.start_of_direct(Y, y, f, self.far[o], v[own, S0, f]); pair = own*64+self.tx[o]*8+self.rx[o]; J = torch.zeros(S*64, len(tries), device=self.d).index_add_(0, pair, like)[pair]-.5*(tries/c['usual_delay_us'])[None]**2*.1; i = J.argmax(1); t = tries[i]; z = a.gather(1, i[:, None])[:, 0]; P = p.gather(1, i[:, None])[:, 0].clamp_min(1e-30); period = 2*math.pi/w0*1e6; late = t-z.angle()/w0*1e6; X = torch.cat([self.delay[o], self.place[o]/(v[own, S0, f][:, None]*1e-3)], 1)
        size = (z.abs()/(P-quiet/2).clamp_min(.2*P)).clamp(.05, 20).log(); share = (quiet/P).clamp(max=25); sure_t = (.03**2+share*(1/w0*1e6)**2).sqrt(); sure_s = (.03**2+share).sqrt(); pt = torch.cat([usual_t[None].expand(S, -1), sure], 1); g = torch.cat([torch.zeros(S, 54, device=self.d), place], 1); th = self.fit(X, pt, late, sure_t, own, S, g)
        for _ in range(2): want = (X*th[own]).sum(1); late = late+((want-late)/period).round()*period; th = self.fit(X, pt, late, sure_t, own, S, g)
        return self.fit(self.strength[o], usual_s[None].expand(S, -1), size, sure_s, own, S), th[:, :54]

    def windows(self, o, own, v, Y):
        """The direct S0 and the direct A0 wave of every recording, 1.6 us apart (as in calculated.py), and everything after them."""
        c = self.c; f = self.f[o]; v = v[own]; mid = self.mid[f][:, None]; far = self.far[o][:, None]; r = torch.arange(len(o), device=self.d); x8 = self._times(FEW)-mid; s, a = (far/v[r, k, f][:, None]-mid for k in (S0, A0)); long = 2*mid*c['second_wave_periods']/5; edge = lambda t, lo, hi: ((t-lo)/3e-6+.5).clamp(0, 1)*((hi-t)/3e-6+.5).clamp(0, 1); W = torch.stack([edge(x8, s, torch.minimum(s+c['first_wave_us']*1e-6, a.clamp_min(s+15e-6))), edge(x8, a, a+long), edge(x8, a+long, a+1.)], 1); W[:, 1] *= 1-W[:, 0]
        P = (W*Y.abs().square()[:, None]).sum(2); there = P > 1e-12; P = P.clamp_min(1e-12); return W, P, there, c['noise']**2*Y.abs().square().mean(1)[:, None]*W.sum(2)/P

    def steps(self, forward, th, mean, prior, Z, win, o, own, row, S, M, rounds, late, judge=True):
        """Gauss-Newton. forward(numbers) -> signal [R, 250] and its 13 changes. late [13]: which changes the waves after the direct ones may decide about. judge False: nobody asks how badly they fit. -> numbers, how badly they fit [S]"""
        W, P, there, low = win; c, d = self.c, self.d; J = self.J3[o].double(); K = J.shape[2]
        for i in range(rounds+1):
            if i == rounds and not judge: return th, None
            y, D = forward(th); left = Z-y; miss = (W*left.abs().square()[:, None]).sum(2)/P; m = torch.full((S*M, 3), torch.nan, device=d); m[row] = torch.where(there, miss, torch.nan); m = m.reshape(S, M, 3); usual = torch.stack([m[:, :, :2].flatten(1).nanmedian(1).values]*2+[m[:, :, 2].nanmedian(1).values], 1).nan_to_num(1.); cost = torch.zeros(S, device=d, dtype=torch.float64).index_add_(0, own, (there*(miss+low+1e-4).log()).sum(1).double())*c['evidence']/2+.5*(prior*(th-mean).square()).sum(1)
            if i == rounds: return th, cost
            usual = usual[own]+low+1e-4; u = there*c['evidence']/(usual*(1+miss/usual))/P; u[:, 2] *= c.get('late_evidence', 1.); G, b = 0., 0.
            for V, use in ((torch.einsum('rk,rkt->rt', u[:, :2], W[:, :2]), torch.ones_like(late)), (u[:, 2:]*W[:, 2], late)): E = D*use[None, :, None]; weigh = (E*V[:, None]).conj(); G, b = G+torch.einsum('rat,rbt->rab', weigh, E).real.double(), b+torch.einsum('rat,rt->ra', weigh, left).real.double()
            n = D.shape[1]; JJ = torch.zeros(S*M, n, K, device=d, dtype=torch.float64); GJ = torch.zeros_like(JJ); JJ[row] = J; GJ[row] = G@J; bb = torch.zeros(S*M, n, 1, device=d, dtype=torch.float64); bb[row] = b[..., None]; JT = JJ.reshape(S, -1, K).transpose(1, 2); A = JT@GJ.reshape(S, -1, K)+torch.diag_embed(prior); th = th+torch.linalg.solve(A, (JT@bb.reshape(S, -1, 1))[..., 0]-prior*(th-mean))

    @staticmethod
    def numbers(th, fade): th = th.float(); return dict(strength=th[:, :62], delay=th[:, 62:116], place=th[:, 116:132], glue=th[:, 132:148], thickness=th[:, 148]*UNIT[0], direction=th[:, 149]*UNIT[1], slower=th[:, 150]*UNIT[2], fade=fade)

    def moving(self, y, f, x8, step):
        """Changes of a signal per strength and per delay (us). y [R, n]"""
        dy = torch.gradient(y, spacing=step, dim=1)[0]; return y, -(dy+1j*self.w0[f][:, None]*y)*1e-6

    def describe(self, B, o, own, row, S, M, x, v, picked):
        """The plate of the healthy scan against the simulated one. B [R, T] envelopes; x [S, 3] first guess."""
        f = self.f[o]; zero = dict(strength=torch.zeros(S, 62, device=self.d), delay=torch.zeros(S, 54, device=self.d), place=torch.zeros(S, 16, device=self.d), glue=torch.zeros(S, 16, device=self.d), fade=torch.zeros(S, device=self.d)); y = self.plate(o, own, zero, LONG, x)[:, 0]; q, some, n = picked; _, fade = self.whole(B[q, ::8]*some[:, None], y[q], f[q], some.reshape(S, n), S, n, torch.zeros(S, device=self.d)); y = y*torch.exp(fade[own][:, None]*torch.arange(T, device=self.d)/T)
        own_p = self.own; s, t = self.rough(B, y, o, own, S, v, own_p[:62].float(), own_p[62:116].float(), torch.zeros(S, 16, device=self.d), own_p[None, 116:132].float().expand(S, -1)); th = torch.zeros(S, 151, device=self.d, dtype=torch.float64); th[:, :62], th[:, 62:116] = s, t; th[:, 148:] = x.double()/torch.tensor(UNIT, device=self.d, dtype=torch.float64); Z = B[:, ::8]; mean = torch.zeros_like(th)
        def forward(th): y = self.plate(o, own, self.numbers(th, fade), FEW); return y[:, 0], torch.cat([torch.stack(self.moving(y[:, 0], f, None, 8*DT), 1), y[:, 1:9], y[:, 9:]*torch.tensor(UNIT, device=self.d)[None, :, None]], 1)
        th, _ = self.steps(forward, th, mean, own_p[None].expand(S, -1), Z, self.windows(o, own, v, Z), o, own, row, S, M, self.c['rounds']+1, torch.ones(13, device=self.d), False); return self.numbers(th, fade)

    def beside(self, B, old):
        """Strength and phase of every measured recording against the calculated one, and what the calculation can't explain."""
        c = ((old.conj()*B).sum(1)/old.abs().square().sum(1).clamp_min(1e-20))[:, None]; rest = B-c*old; self.unexplained = float(rest.norm()/B.norm()); return old, c, rest

    def as_tested(self, B, o, own, base, x, old=None):
        """Measured healthy envelopes B plus the calculated change to thickness and direction x [S, 2]; and the changes per PZT number, thickness and direction (10)."""
        old, c, rest = self.beside(B, self.plate(o, own, base, LONG)[:, 0]) if old is None else old; new = self.plate(o, own, base, LONG, torch.cat([x, base['slower'][:, None]], 1))
        if self.c.get('carry_rest', 15): rest = rest*self.alike(new[:, 0], old, self.c.get('carry_rest', 15))
        return c*new[:, 0]+rest, c[:, None]*new[:, 1:11]

    @staticmethod
    def alike(new, old, us):
        """How the waves that arrive around each moment changed: one smooth complex number per moment, at most 1 in size. What the calculation can't explain in the healthy scan is moved with it."""
        n = round(us*1e-6/DT/4); a, b = (new*old.conj())[:, ::4], old.abs().square()[:, ::4]; k = torch.hann_window(2*n+3, periodic=False, device=new.device)[None, None]; smooth = lambda y: torch.nn.functional.conv1d(y[:, None], k, padding=n+1)[:, 0]; p = smooth(b); v = torch.complex(smooth(a.real), smooth(a.imag))/(p+1e-4*p.amax(1, keepdim=True)); v = v/v.abs().clamp_min(1.); up = lambda y: torch.nn.functional.interpolate(y[:, None], size=new.shape[1], mode='linear')[:, 0]; return torch.complex(up(v.real), up(v.imag))

    def estimate(self, raw, base, option, mask, group, phase, start=None, places=None, thickness=None, alone=None):
        """As in sensors.py. thickness: (measured difference in mm, tested minus healthy; its error), each [S], NaN = not measured. alone: the plate of the healthy scan, already described. start is not used. -> numbers per scan; base_...: the plate of the healthy scan"""
        from .prepare import analytic, carrier
        d = self.d; S, M = mask.shape; c = self.c; row = mask.flatten().nonzero()[:, 0]; own = row//M; o = option.flatten()[row]; f = self.f[o]; empty = self.numbers(torch.zeros(S, 151, device=d), torch.zeros(S, device=d)); line = dict(empty, late=torch.zeros(S, device=d), **({'base_'+k: v for k, v in empty.items()} if alone is None else {k: v for k, v in alone.items() if k != 'guess'}))
        if not len(row): return line
        guess, sure = torch.zeros(S, 16, device=d), self.prior_t[None, 54:].expand(S, -1).clone()
        if places is not None:                                 # as in sensors.py
            xy = torch.tensor(OPT.sensors, dtype=torch.float32, device=d).flatten()[None]; at = [(torch.full((S, 8, 2), torch.nan, device=d) if p is None else p.to(d).expand(S, 8, 2)).flatten(1)-xy for p in places]; known = [~torch.isnan(p) for p in at]; e2 = c['measured_error_mm']**2; guess = torch.nan_to_num(at[0])-torch.nan_to_num(at[1]); var = 1/sure; sure = 1/torch.where(known[0] & known[1], 2*e2, torch.where(known[0] | known[1], var+e2, var))
        ut, ua, ue = self.extra; mean_t, sure_t = torch.zeros(S, device=d, dtype=torch.float64), torch.full((S,), 1/ut**2, device=d, dtype=torch.float64)
        if thickness is not None: m, s = (torch.as_tensor(v, dtype=torch.float64, device=d).expand(S) for v in thickness); known = ~torch.isnan(m); mean_t = torch.where(known, m.nan_to_num()/UNIT[0], mean_t); sure_t = torch.where(known, (UNIT[0]/s.nan_to_num(1.).clamp_min(.001))**2, sure_t)
        R, H = raw.flatten(0, 1)[row], base.flatten(0, 1)[row]; scale = H.abs().amax(1, keepdim=True).clamp_min(1e-30); w0, mid, x, carry = carrier(f, T); Y, B = analytic(R/scale)*carry.conj(), analytic(H/scale)*carry.conj()
        keep = (~mask).long().argsort(dim=1, stable=True)[:, :self.top]; g = torch.arange(S, device=d)[:, None]; n = keep.shape[1]; where = torch.full((S*M,), -1, device=d); where[row] = torch.arange(len(row), device=d); k = where.reshape(S, M)[g, keep].flatten(); q = k.clamp_min(0); some = (k >= 0).float(); picked = q, some, n
        first = [self.guess(V[q, ::8], o[q], torch.arange(S, device=d).repeat_interleave(n), some, S) if V is not None else alone['guess'] for V in (B if alone is None else None, Y)]
        b = self.describe(B, o, own, row, S, M, first[0], group, picked) if alone is None else {k: alone['base_'+k] for k in KEEP}; mine = torch.stack([b[k] for k in ('thickness', 'direction')], 1); jump = first[1][:, :2]-first[0][:, :2]; known = mean_t.float()*UNIT[0]; tries = [(mine+jump, first[1][:, 2]-first[0][:, 2]), (mine+torch.stack([known, 0*known], 1), None)]; best = None; Z = Y[:, ::8]; win = None; old = self.beside(B, self.plate(o, own, b, LONG)[:, 0]); self.kept = None
        prior = torch.cat([self.own_s[None].expand(S, -1), self.own_t[None].expand(S, -1), sure, torch.ones(S, 16, device=d)], 1).double(); prior = torch.cat([prior, sure_t[:, None], torch.full((S, 1), 1/ua**2, device=d, dtype=torch.float64), torch.full((S, 1), 1/ue**2, device=d, dtype=torch.float64)], 1)
        many = mask.sum(1) >= self.one_start if self.one_start else torch.zeros(S, dtype=torch.bool, device=d)          # preparation 2: the second starting point only for scans with few recordings
        tries = tries[:1 if bool(many.all()) else self.starts]
        for at, e in tries:
            near, more = self.as_tested(B, o, own, b, at, old); last = [at, near, more]; e, fade = self.whole(Z[q]*some[:, None], near[q], f[q], some.reshape(S, n), S, n, e); v = group/(1+e)[:, None, None]; y = self.like_new(near, f, e[own], torch.zeros(len(row), 1, device=d), fade[own], x, w0, mid); s, t = self.rough(Y, y, o, own, S, v, self.prior_s, self.prior_t[:54], guess, sure); th = torch.zeros(S, 151, device=d, dtype=torch.float64); th[:, :62], th[:, 62:116] = s, t; th[:, 148], th[:, 149], th[:, 150] = (at[:, 0]-mine[:, 0])/UNIT[0], (at[:, 1]-mine[:, 1])/UNIT[1], e/UNIT[2]; mean = torch.zeros_like(th); mean[:, 116:132] = guess; mean[:, 148] = mean_t; mean[:, 150] = 0*e; win = win or self.windows(o, own, v, Z)
            def known(x):
                if not same(x, last[0]): last[:] = x, *self.as_tested(B, o, own, b, x, old)
                return last[1:]
            def forward(th):
                z = self.numbers(th, fade); A, C = known(mine+torch.stack([z['thickness'], z['direction']], 1)); y, moves = self.tested(A, C, o, own, z, group, phase, x, w0, mid, carry); return y[:, ::8], torch.cat([torch.stack(self.moving(y, f, None, DT), 1)[:, :, ::8], moves[:, :8], moves[:, 8:10]*torch.tensor(UNIT[:2], device=d)[None, :, None], moves[:, 10:]*UNIT[2]], 1)
            th, cost = self.steps(forward, th, mean, prior, Z, win, o, own, row, S, M, c['rounds']+1, torch.tensor([0.]*10+[1.]*3, device=d), len(tries) > 1); new = dict(self.numbers(th, fade), cost=cost); done = known(mine+torch.stack([new['thickness'], new['direction']], 1)); first_one = best is None
            if first_one: self.kept = [row, *done]
            else: better = ((cost < best['cost']) & ~many)[own]; self.kept[1:] = [torch.where(better.reshape(-1, *[1]*(v.dim()-1)), v, w) for v, w in zip(done, self.kept[1:])]
            best = new if best is None else {k: torch.where(((cost < best['cost']) & ~many).reshape(-1, *[1]*(v.dim()-1)), new[k], v) if len(tries) > 1 else v for k, v in best.items()}
        best.pop('cost'); return dict(best, late=best['delay'][:, 0]*1e-6, **{'base_'+k: v for k, v in b.items()})

    def alone(self, base, option, mask, group):
        """Describes a plate from its own healthy recordings [S, M, T], with nothing but the calculated speeds `group` of the nominal plate and the planned PZT positions: speed, thickness, direction, and its PZTs. -> base_... per scan, guess"""
        from .prepare import analytic, carrier
        d = self.d; S, M = mask.shape; row = mask.flatten().nonzero()[:, 0]; own = row//M; o = option.flatten()[row]; f = self.f[o]
        if not len(row): return dict({'base_'+k: v for k, v in self.numbers(torch.zeros(S, 151, device=d), torch.zeros(S, device=d)).items()}, guess=torch.zeros(S, 3, device=d))
        H = base.flatten(0, 1)[row]; B = analytic(H/H.abs().amax(1, keepdim=True).clamp_min(1e-30))*carrier(f, T)[3].conj(); keep = (~mask).long().argsort(dim=1, stable=True)[:, :self.top]; n = keep.shape[1]; where = torch.full((S*M,), -1, device=d); where[row] = torch.arange(len(row), device=d); k = where.reshape(S, M)[torch.arange(S, device=d)[:, None], keep].flatten(); q = k.clamp_min(0); some = (k >= 0).float()
        first = self.guess(B[q, ::8], o[q], torch.arange(S, device=d).repeat_interleave(n), some, S); there = mask.any(1); b = self.describe(B, o, own, row, S, M, first, group/(1+first[:, 2])[:, None, None], (q, some, n)); return dict({'base_'+k: v*there.reshape(-1, *[1]*(v.dim()-1)) for k, v in b.items()}, guess=first)

    def tested(self, A, C, o, own, line, group, phase, x, w0, mid, carry, slopes=True):
        """Healthy envelopes that already have the thickness and direction of the tested plate -> as its PZTs would have recorded them [R, T] envelopes, and their 8+2+1 changes every 1.6 us."""
        from .prepare import analytic
        k = self.changes(o, own, line['place'], line['glue']); y, _, _ = self.version(A+torch.einsum('rk,rkt->rt', k.to(C.dtype), C[:, :8]), o, own, line, group, phase, x, w0, mid, carry)
        if not slopes: return y, None
        y = analytic(y)*carry.conj(); e = line['slower'][own][:, None]; x8 = x[:, ::8]; u = ((x8/(1+e)+mid)/DT).clamp(0, T-1.001); i = u.long(); z = (u-i)[:, None]; i = i[:, None].expand(-1, C.shape[1], -1); V = C.gather(2, i)*(1-z)+C.gather(2, i+1)*z; one = torch.ones((), device=self.d); size = torch.polar((self.strength[o]*line['strength'][own]).sum(1).exp(), -w0[:, 0]*(self.delay[o]*line['delay'][own]).sum(1)*1e-6)
        V = V*(size[:, None]*torch.exp(line['fade'][own][:, None]*(x8+mid)/(T*DT))*torch.polar(one, -w0*e*x8/(1+e)))[:, None]; dy = torch.gradient(y, spacing=DT, dim=1)[0]; return y, torch.cat([V, (-(dy+1j*w0*y)*x)[:, None, ::8]], 1)

    def __call__(self, raw, base, option, own, line, group, phase, at=None):
        """at [R]: place of these recordings in the batch that was just estimated; its last waves are used again. Flat [R, T] volts -> the healthy recordings as the new plate and its PZTs would have recorded them."""
        from .prepare import analytic, carrier
        f = self.f[option]; w0, mid, x, carry = carrier(f, T); out = []; again = None
        if at is not None and self.kept is not None: again = torch.searchsorted(self.kept[0], at).clamp(max=len(self.kept[0])-1); again = again if torch.equal(self.kept[0][again], at) else None
        for q in torch.arange(len(option), device=self.d).split(400):
            o, i = option[q], own[q]; scale = base[q].abs().amax(1, keepdim=True).clamp_min(1e-30)
            if again is None: B = analytic(base[q]/scale)*carry[q].conj(); b = {k: line['base_'+k] for k in KEEP}; to = torch.stack([b[k]+line[k] for k in ('thickness', 'direction')], 1); A, C = self.as_tested(B, o, i, b, to)
            else: A, C = (v[again[q]] for v in self.kept[1:])
            y, _ = self.tested(A, C, o, i, line, group, phase, x[q], w0[q], mid[q], carry[q], False); u = (x[q]/(1+line['slower'][i])[:, None]+mid[q])/DT; ok = (u >= 0) & (u <= T-1); out.append(torch.where(ok, y*scale, raw[q]))
        return torch.cat(out)

    # ------------------------------------------------------------ what the AI is told
    def speeds(self, group, line):
        """Group speeds [S, 2, 5] of the tested plate, without its direction effect: its thickness against the simulated plate changes S0 and A0 differently."""
        g = self.shift_; x = torch.zeros(len(group), 3, device=self.d); x[:, 0] = line['base_thickness']+line['thickness']; out = []
        for m in (0, 1): q = torch.stack([torch.gradient(k, spacing=(g.f64,), dim=1)[0] for k in (self._wave(m, 0*x), self._wave(m, x))]); i = torch.tensor([int((g.f64-k*1e3).abs().argmin()) for k in KHZ], device=self.d); out.append((q[0]/q[1])[:, i])
        return group*torch.stack(out, 1).float()

    def _wave(self, m, x): return self.shift_._k(self.shift_.modes[m][0], x)[0]
