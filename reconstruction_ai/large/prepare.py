"""Recordings in volts -> inputs of the reconstruction AI. Training, checking, use and the adaptive AI all go through this one file.

* Lining up: the healthy scan and the new scan never have exactly the same temperature and trigger moment. Two numbers per scan are
  estimated from the recordings (how much slower the waves are, and how much later the trigger came) and the healthy scan is changed to
  match before it is subtracted. Two numbers for a whole scan can't imitate a defect. The new scan itself is never changed.
    stretch    if all wave speeds of the metal change by the same share, the answer of the plate is the old one stretched in time. This is exact and
               needs no knowledge about S0 and A0. The burst itself is not stretched, so its shape is restored by a filter.
    two_waves  the method of the rehearsal: S0 and A0 are moved separately, both by the same share.
* Arrival times: when S0 and A0 echoes (and, if switched on, waves that change type) from every map cell would arrive in every recording."""
import math

import torch

from reconstruction_ai.data import scale_factors
from reconstruction_ai.uncertainty import predict

from .calculated import corrector
from .core import DT, FREQ, KHZ, OPT, PLATE, T, THICK

KEYS = ('probability', 'loss', 'depth', 'variance'); TINY = 1e-5


def steps_version(settings):
    """Which preparation steps an AI was made with (settings: preparation.version; not there = 1).
    1  the wave speeds are given: those of the simulated plate of the healthy scan, right to 1%. Training also gave the lining up the true speed and trigger difference to start from (the correction for thickness and direction
       never used it), and kept recordings that the tests skip.
    2  nothing hidden: only the calculated speeds of the nominal plate are given. The speeds of the plate are estimated from its healthy scan (without one: from the scan itself), with the planned PZT positions. Training, tests,
       adaptive AI and real use take exactly the same steps.
    3  as 2, and the crosstalk of the sending pulse is removed from every recording first (crosstalk.py)."""
    return int((settings.get('preparation') or {}).get('version', 1))


W0 = 2*math.pi*1e3*torch.tensor(KHZ, dtype=torch.float32); MID = 2.5e-3/torch.tensor(KHZ, dtype=torch.float32)                # carrier (rad/s), middle of the burst (s)


# ---------------------------------------------------------------- signals
def analytic(y):
    n = y.shape[-1]; s = torch.fft.fft(y.float()); s[..., n//2+1:] = 0; s[..., 1:n//2] *= 2; return torch.fft.ifft(s)


def at_time(B, u):
    """Envelope B [..., R, T] read at sample positions u [..., R, N]; outside: 0 and marked."""
    ok = (u >= 0) & (u <= B.shape[-1]-1); i = u.clamp(0, B.shape[-1]-1.001).floor().long(); w = u-i; return (B.gather(-1, i)*(1-w)+B.gather(-1, i+1)*w)*ok, ok


def same_burst(v, e, turn, mid):
    """Stretching time also stretches every burst (its envelope by 1+e, its inner waves by `turn` rad/s). The burst is known, so one filter
    turns all stretched bursts back into the original one. Without a change the filter is exactly 1."""
    n = v.shape[-1]; x = (torch.arange(n, device=v.device)-n//2)[None]*DT; hann = lambda u: torch.where(u.abs() <= mid, torch.cos(math.pi*u/(2*mid))**2, 0.); spec = lambda y: torch.fft.fft(torch.fft.ifftshift(y, dim=1)); P0 = spec(hann(x)+0j); P1 = spec(hann(x/(1+e[:, None]))*torch.polar(torch.ones((), device=v.device), turn[:, None]*x)); r = 1e-3*P1.abs().square().amax(1, keepdim=True)
    return torch.fft.ifft(torch.fft.fft(v)*(P0*P1.conj()+r)/(P1.abs().square()+r))


def carrier(freq, n):
    """Everything about time that depends on the frequency: carrier, middle of the burst, time after the middle, e^(i w t)."""
    d = freq.device; w0, mid = W0.to(d)[freq][:, None], MID.to(d)[freq][:, None]; x = (torch.arange(n, device=d)*DT)[None]-mid; return w0, mid, x, torch.polar(torch.ones((), device=d), w0*x)


def stretch(y, freq, e, late, n=None, turned=None):
    """Recordings y [R, N] as they would be with all speeds lower by the share e [R] and a trigger that comes `late` [R] seconds too early (everything arrives later). Returns n samples.
    late may also be [R, n]: a delay that changes along the recording. turned [R, n]: delay of the oscillation inside the burst, if it is not the same (a longer way delays the burst by the group speed
    and its oscillation by the phase speed). A little beyond the end is needed for faster waves; where nothing was recorded the result is 0."""
    n = n or y.shape[-1]; w0, mid, _, carry = carrier(freq, y.shape[-1]); top = y.abs().amax(1, keepdim=True).clamp_min(1e-30); B = analytic(y/top)*carry.conj(); w0, mid, x, carry = carrier(freq, n); e, late = e[:, None], late if late.dim() == 2 else late[:, None]; turned = late if turned is None else turned
    v, _ = at_time(B, ((x-late)/(1+e)+mid)/DT); return (same_burst(v*torch.polar(torch.ones((), device=y.device), -w0*(e*x+turned)/(1+e)), e[:, 0], (-w0*e/(1+e))[:, 0], mid)*carry).real*top


def blend(goal, S, A, width):
    """Mix of the S0 version and the A0 version that fits `goal` best around each moment."""
    D = S-A; k = torch.hann_window(2*width+1, periodic=False, device=S.device)[None, None]; smooth = lambda y: torch.nn.functional.conv1d(y[:, None], k/k.sum(), padding=width)[:, 0]
    return A+((smooth((D.conj()*(goal-A)).real)+.5*TINY)/(smooth(D.abs().square())+TINY)).clamp(0, 1)*D


# ---------------------------------------------------------------- lining up
class LineUp:
    """raw, base [R, T] volts; freq, owner [R]; ratio [scans, 2, 5] = group speed / phase speed of S0 and A0."""

    def __init__(self, settings): self.c = settings; self.exact = settings['method'] == 'stretch'

    def versions(self, B, w0, mid, x, e, late, ratio):
        """The healthy envelopes after the change: one version (stretch) or an S0 and an A0 version. Burst shape not yet restored."""
        v, ok = at_time(B, ((x-late)/(1+e)+mid)/DT); one = torch.ones((), device=B.device)
        return [v*torch.polar(one, -w0*(e*x+late)/(1+e))] if self.exact else [v*torch.polar(one, -w0*(e*q[:, None]*x+late)) for q in ratio], ok

    @torch.no_grad()
    def estimate(self, raw, base, freq, mask, ratio, start=None):
        """raw, base [S, M, T], freq [S, M], mask [S, M] -> how much slower the waves are [S] (0.01 = 1%) and how much later everything arrives [S] (seconds).

        All recordings of a scan (at most `recordings`) are fitted together, because both numbers belong to the whole scan. start = (slower, late): search only near these values (training knows them; saves time)."""
        c, d = self.c, raw.device; S = len(raw); n = min(raw.shape[1], c['recordings']); keep = (~mask).long().argsort(dim=1, stable=True)[:, :n]; g = torch.arange(S, device=d)[:, None]; w = mask[g, keep].float(); f = freq[g, keep].flatten(); q = ratio.permute(1, 0, 2)[:, g.expand(-1, n).flatten(), f]
        w0, mid, x, carry = carrier(f, T); scale = base[g, keep].flatten(0, 1).abs().amax(1, keepdim=True).clamp_min(1e-30); B = analytic(base[g, keep].flatten(0, 1)/scale)*carry.conj(); Y = (analytic(raw[g, keep].flatten(0, 1)/scale)*carry.conj())[:, ::8]; x = x[:, ::8]; power = Y.abs().square().sum(1).clamp_min(1e-20)
        def tried(E, L):
            """E, L [K, S]: K tries at once -> [K, S*n, samples]."""
            k = len(E); many = lambda z: z.repeat(k, *[1]*(z.dim()-1)); e, l = (z.repeat_interleave(n, 1).reshape(-1, 1) for z in (E, L)); v, _ = self.versions(many(B), many(w0), many(mid), many(x), e, l, [many(z) for z in q]); return (v[0] if self.exact else blend(many(Y), *v, 19)).reshape(k, S*n, -1)
        left = lambda y: ((Y-y).abs().square().sum(-1)/power).sqrt().reshape(-1, S, n)
        def search(at, steps, h): J = (left(tried(at[None]+h*torch.arange(-steps, steps+1, device=d)[:, None], torch.zeros(2*steps+1, S, device=d)))*w).sum(2)/w.sum(1).clamp_min(1); i = J.argmin(0); return at+(i-steps)*h, J.gather(0, torch.stack([(i-1).clamp(0), i, (i+1).clamp(max=2*steps)]))
        late = torch.zeros(S, device=d); fit = c['trigger']
        if start is not None and fit: e, late = (z.float() for z in start)
        else:
            e, _ = search(late, round(c['largest_change']/5e-4), 5e-4) if start is None else search(start[0].float(), 4, 5e-4); e, J = search(e, 4, 1e-4); a, b, z = J; e = e+1e-4*(.5*(a-z)/(a-2*b+z).clamp_min(1e-9)).clamp(-.5, .5)
        for _ in range(3 if fit else 0):                              # both numbers together, step by step (Gauss-Newton); recordings that a defect changed a lot count less
            h, k, o = 2e-5, 5e-9, torch.zeros_like(e); y = tried(torch.stack([e, e+h, e-h, e, e]), torch.stack([late, late, late, late+k, late-k])); r, pe, pl = Y-y[0], (y[1]-y[2])/(2*h), (y[3]-y[4])/(2*k)*1e-6
            miss = (left(y[:1])[0].square()+1e-9); typical = torch.where(w > 0, miss, torch.nan).nanmedian(1, keepdim=True).values.nan_to_num(1.); u = (w/(1+miss/typical)).flatten()/power; dot = lambda s, t: ((s.conj()*t).real.sum(1)*u).reshape(S, n).sum(1)
            a, b, z, v1, v2 = dot(pe, pe), dot(pe, pl), dot(pl, pl), dot(pe, r), dot(pl, r); lim = c['largest_change'], c['largest_trigger_us']
            # What the two numbers can't explain (defect, noise) says how sure they are. With little evidence they are pulled towards no change.
            doubt = ((r.abs().square().sum(1)*u).reshape(S, n).sum(1)/(250*w.sum(1).clamp_min(1)))*8; ka, kz = doubt/c['usual_change']**2+1e-6, doubt/c['usual_trigger_us']**2+1e-6; v1, v2 = v1-ka*e, v2-kz*late*1e6; a, z = a+ka, z+kz; det = (a*z-b*b).clamp_min(1e-12)
            e = (e+((z*v1-b*v2)/det).clamp(-2e-3, 2e-3)).clamp(-lim[0], lim[0]); late = (late+1e-6*((a*v2-b*v1)/det).clamp(-.2, .2)).clamp(-lim[1]*1e-6, lim[1]*1e-6)
        ok = mask.any(1); return e*ok, late*ok

    @torch.no_grad()
    def __call__(self, raw, base, freq, e, late, ratio, width=150):
        """All flat [R, ...]; ratio [2, R]. -> the healthy recordings as they would look in the new scan."""
        w0, mid, x, carry = carrier(freq, raw.shape[-1]); scale = base.abs().amax(1, keepdim=True).clamp_min(1e-30); B = analytic(base/scale)*carry.conj(); v, ok = self.versions(B, w0, mid, x, e[:, None], late[:, None], ratio)
        if self.exact: y = same_burst(v[0], e, -w0[:, 0]*e/(1+e), mid)
        else: y = blend(analytic(raw/scale)*carry.conj(), *(same_burst(z, e, -e*q*w0[:, 0], mid) for z, q in zip(v, ratio)), width)
        return torch.where(ok, (y*carry).real*scale, raw)


# ---------------------------------------------------------------- all inputs together
class Prepare:
    def __init__(self, scale, settings, mixed=False, device='cuda'):
        """scale: frozen signal scales of the training plates (fit.py). mixed: also the arrival times of waves that change type."""
        self.d = d = device; self.scale = scale; self.mode = settings['healthy_scan']['mode']; self.other = corrector(settings, d) if self.mode == 'other plate' else None; self.line = LineUp(settings['lining_up']); self.mixed = mixed; self.freq, self.tx, self.rx = (torch.tensor(v, device=d) for v in (FREQ, OPT.tx, OPT.rx)); self.table = torch.tensor([scale_factors(scale, k*1000.) for k in KHZ], dtype=torch.float32, device=d)
        self.version = steps_version(settings); from .crosstalk import remover; self.clean = remover(settings['bad_readings'], d)
        if bool(self.clean) != (self.version == 3): raise SystemExit('preparation 3 is the one that removes crosstalk')
        if self.version > 1 and not hasattr(self.other, 'alone'): raise SystemExit('preparation 2 needs the correction for thickness and direction (other_plate.plate_difference)')
        self.limits = {}; a = (torch.arange(64, dtype=torch.float64)+.5)*PLATE/64; self.far = torch.stack([torch.hypot(a[None]-x, a[:, None]-y).flatten() for x, y in torch.tensor(OPT.sensors, dtype=torch.float64)]).float().to(d)/1e3; self.wait = (MID/DT).to(d)                                      # metres; samples
        xy = torch.tensor(OPT.sensors, dtype=torch.float32, device=d); x, y = a.float().to(d)[None, None]-xy[:, 0, None, None], a.float().to(d)[None, :, None]-xy[:, 1, None, None]; self.turned = ((x*x-y*y)/(x*x+y*y).clamp_min(1.)).flatten(1)          # cos(2 angle) of the way from every PZT to every cell
        s = OPT.sensors/PLATE; self.ctx = torch.tensor([[[*s[OPT.tx[o]], *s[OPT.rx[o]], KHZ[FREQ[o]]/1000, DT*1e6, 0., PLATE/1000, PLATE/1000, THICK, float(b)] for o in range(OPT.n)] for b in (0, 1)], dtype=torch.float32, device=d)

    def ways(self, places):
        """Metres from measured PZT positions [B, 8, 2] mm to every cell: [B, 8, cells]. Not measured: the planned place."""
        p = places.to(self.d); xy = torch.tensor(OPT.sensors, dtype=torch.float32, device=self.d); p = torch.where(torch.isnan(p), xy[None], p); a = (torch.arange(64, device=self.d)+.5)*PLATE/64; return torch.hypot(a[None, None, None]-p[..., 0, None, None], a[None, None, :, None]-p[..., 1, None, None]).flatten(2)/1e3

    def left_over(self, line, mask):
        """What is left after subtracting, against the recording itself: the middle recording of every scan [B] (0 without a healthy scan)."""
        v = torch.where(mask & (line['left'] > 0), line['left'], torch.nan).nanmedian(1).values; return torch.nan_to_num(v)

    def too_much(self, left, count):
        """Is more left over than in nearly all scans this AI was made for? Then the healthy scan does not fit, and the map can't be trusted."""
        n = [int(k) for k in self.limits if int(k) <= max(count, 1)]; return bool(self.limits) and float(left) > self.limits[str(max(n) if n else min(map(int, self.limits)))]

    def warmer(self, group, e):
        """Group speeds [B, 2, 5] after a change e [B] of the metal's speeds."""
        if not self.line.exact: return group/(1+e)[:, None, None]
        slope = torch.gradient(group.log(), spacing=(W0.to(group.device).log(),), dim=2)[0]; return group/(1+e[:, None, None]*(1-slope))             # A0 is slower at low frequencies, so its bursts change less

    def own_speeds(self, group, phase, line):
        """Preparation 2: speeds of the plate of the healthy scan, from the calculated ones and the change that was estimated from the scan. Thickness and direction come on top in `echoes`."""
        g = self.warmer(group, line['base_slower']); return g, phase*(g/group)

    def echoes(self, option, group, e, late, places=None, line=None):
        """Middle of the echo from every cell, in samples: [B, M, 2 or 4, cells]: S0-S0, A0-A0 (S0-A0, A0-S0)."""
        f = self.freq[option]; b = torch.arange(len(option), device=self.d)[:, None]; v = self.warmer(group, e)[b, :, f]; far = self.far[None] if places is None else self.ways(places); there, back = (far[b if places is not None else 0, k[option]] for k in (self.tx, self.rx)); s, a = v[..., :1], v[..., 1:]
        if line is not None and 'base_direction' in line:          # the tested plate has another thickness and direction effect than the simulated one (unequal.py)
            v = self.warmer(self.other.speeds(group, line), e)[b, :, f]; s, a = v[..., :1], v[..., 1:]; k = 1-(line['base_direction']+line['direction'])[:, None, None]*self.turned; there, back = (w*k[b, q[option]] for w, q in ((there, self.tx), (back, self.rx)))
        t = [(there+back)/s, (there+back)/a]+([there/s+back/a, there/a+back/s] if self.mixed else []); return torch.stack(t, 2)/DT+(self.wait[f]+late[:, None]/DT)[..., None, None]

    @torch.no_grad()
    def __call__(self, raw, base, option, mask, group, phase, has=None, start=None, given=None, trust=None, places=None, thickness=None):
        """raw, base [B, M, T] volts; option, mask [B, M]; group, phase [B, 2, 5] m/s; has [B]: a healthy scan exists.
        given: numbers of an earlier call, used instead of estimating them (adaptive AI). trust [B, M]: recordings good enough for lining up.
        places: PZT positions measured by hand on the new and the healthy plate, each [B, 8, 2] mm or None (sensors.read_places). thickness: measured difference in thickness (new minus healthy plate, mm) and its error, or None (unequal.py).
        -> (inputs, numbers of every scan: slower, late, with another plate also fade, strength, delay). left [B, M]: size of what is left after subtracting, against the recording itself."""
        if self.clean: raw, base = (None if v is None else self.clean(v, option) for v in (raw, base))
        b, m = option.shape; d = self.d; has = torch.ones(b, dtype=torch.bool, device=d) if has is None else has; f = self.freq[option]; ratio = group/phase; zero = torch.zeros(b, device=d); has = has & (base is not None and self.mode != 'none'); base = raw if base is None else base; good = (mask if trust is None else mask & trust) & has[:, None]
        if self.version > 1:
            if start is not None or trust is not None: raise ValueError('preparation 2 takes no true or chosen values')
            if given: line = dict(given); group, phase = self.own_speeds(group, phase, line)
            else: alone = self.other.alone(torch.where(has[:, None, None], base, raw), option, mask, group); group, phase = self.own_speeds(group, phase, alone); line = self.other.estimate(raw, base, option, good, group, phase, None, places, alone=alone, **({} if thickness is None else dict(thickness=thickness)))
        elif given: line = dict(given)
        elif self.other: line = self.other.estimate(raw, base, option, good, group, phase, None if start is None else start[0], places, **({} if thickness is None else dict(thickness=thickness)))
        else: line = dict(zip(('slower', 'late'), self.line.estimate(raw, base, f, good, ratio, start) if has.any() else (zero, zero)))
        e, late = line['slower'], line['late']; left = torch.zeros(b*m, device=d); row = (mask & has[:, None]).flatten().nonzero()[:, 0]; own = row//m; x = torch.zeros(b*m, 2, raw.shape[-1], device=d); table = self.table[f]
        fresh = self.version > 1 and not given and self.other
        x[:, 0] = (raw/table[..., :1]).flatten(0, 1)*mask.flatten()[:, None]
        for q in row.split(1200) if len(row) else (): g = f.flatten()[q]; i = q//m; R = raw.flatten(0, 1)[q]; H = base.flatten(0, 1)[q]; H = self.other(R, H, option.flatten()[q], i, line, group, phase, **(dict(at=q) if fresh else {})) if self.other else self.line(R, H, g, e[i], late[i], ratio[i, :, g].T); left[q] = (R-H).norm(dim=1)/R.norm(dim=1).clamp_min(1e-30); x[q, 1] = (R-H)/table.flatten(0, 1)[q, 1:]
        if hasattr(self.other, 'kept'): self.other.kept = None; self.other.memo = ()          # frees the memory
        return dict(signals=x.reshape(b, m, 2, -1), context=self.ctx[has.long()[:, None], option]*mask[..., None], observed=mask, thickness_mm=torch.full((b,), THICK, device=d), echo_samples=self.echoes(option, group, e, late, None if places is None else places[0], line)*mask[..., None, None]), dict(line, left=left.reshape(b, m))


def draw_maps(models, obs):
    """Maps of the AI (or the average of several) with the names the score and the adaptive AI use."""
    p = predict(models, obs); return dict(zip(KEYS, (p['footprint'][:, 0], p['depth_mm'][:, 0], p['conditional_depth_mm'][:, 0], p['total_variance_mm2'][:, 0])))


@torch.no_grad()
def maps_of(models, prep, raw, base, group, phase, sets, use=None, most=1200, places=None, thickness=None):
    """Maps of many sets of recordings of ONE plate. raw, base [280, T] volts (base None = no healthy scan), group, phase [2, 5]; sets: lists of recording numbers;
    use [280]: False = the check found this recording broken (it is skipped). places: measured PZT positions of the new and the healthy plate, each [8, 2] mm or None. Every set is lined up with its own recordings only.
    'left' [sets]: how much is left after subtracting the healthy scan."""
    out = [None]*len(sets); sets = [[o for o in s if use is None or bool(use[o])] for s in sets]; order = sorted(range(len(sets)), key=lambda i: len(sets[i]))
    while order:
        m = max(1, len(sets[order[-1]])); q = [order.pop() for _ in range(min(len(order), max(1, most//m)))]; b = len(q); o = torch.zeros(b, m, dtype=torch.long, device=raw.device); mask = torch.zeros(b, m, dtype=torch.bool, device=raw.device)
        for j, i in enumerate(q): o[j, :len(sets[i])] = torch.tensor(sets[i], dtype=torch.long); mask[j, :len(sets[i])] = True
        obs, line = prep(raw[o], None if base is None else base[o], o, mask, group.expand(b, -1, -1), phase.expand(b, -1, -1), torch.full((b,), base is not None, device=raw.device), places=None if places is None else [None if z is None else z.expand(b, -1, -1) for z in places], thickness=thickness); p = dict(draw_maps(models, obs), left=prep.left_over(line, mask))
        for j, i in enumerate(q): out[i] = {k: v[j] for k, v in p.items()}
    return {k: torch.stack([v[k] for v in out]) for k in (*KEYS, 'left')}
