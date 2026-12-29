"""Finds recordings that are useless: flat, cut off or far too noisy. They are reported and skipped before the AI sees them.

The check never asks how much a new recording differs from the healthy one, because that difference is the defect. It only looks for things a defect can't do:
  flat        hardly any signal (less than 5% of the healthy recording, or of the usual strength at this frequency)
  silent end  the recording stops: a constant value until the end, while the healthy recording goes on; a healthy recording, or a scan without one: in the middle of a wave
  clipped     the tops of the waves are cut off because the range of the oscilloscope was too small
  noisy       much signal at other frequencies than the burst, or before the first wave can arrive"""
import numpy as np
import torch

from .core import DT, KHZ, OPT, PLATE, T

REASONS = ('', 'invalid numbers', 'flat', 'silent end', 'clipped', 'far too noisy')
FAR = np.linalg.norm(OPT.sensors[OPT.tx]-OPT.sensors[OPT.rx], axis=1)/1e3


class Check:
    def __init__(self, settings, usual_rms, fastest=5600., device='cuda'):
        """usual_rms [5]: usual strength per frequency in volts (training plates). fastest: m/s, a bit faster than any wave in the plate."""
        from .crosstalk import remover
        self.clean = remover(settings, device); self.c = settings; d = device; self.usual = torch.as_tensor(usual_rms, dtype=torch.float32, device=d); f = torch.fft.rfftfreq(T, DT, device=d); k = torch.tensor(KHZ, device=d)[:, None]*1e3; self.outside = ((f < .4*k) | (f > 1.6*k)).float(); self.quiet = torch.tensor(FAR/fastest/DT, device=d).long()
        self.freq = torch.tensor(OPT.freq, device=d); self.period = (1/(k[:, 0]*DT)); self.fade = torch.ones(T, device=d); self.fade[-T//10:] = torch.cos(torch.linspace(0, np.pi/2, T//10, device=d))**2; self.time = torch.arange(T, device=d)

    @torch.no_grad()
    def one(self, y, option, partner=None, healthy=False):
        """y [R, T] volts -> number of the reason [R], 0 = fine."""
        c = self.c; f = self.freq[option]; good = torch.isfinite(y).all(1); y = torch.nan_to_num(y, 0., 0., 0.); y0 = y-y.mean(1, keepdim=True); rms = y0.square().mean(1).sqrt(); usual = self.usual[f] if partner is None else torch.maximum(partner.square().mean(1).sqrt(), .05*self.usual[f]); out = torch.zeros(len(y), dtype=torch.long, device=y.device)
        z0, power = y0, rms
        if self.clean: z = self.clean(y, option); z0 = z-z.mean(1, keepdim=True); power = z0.square().mean(1).sqrt(); rms = torch.minimum(rms, power)          # noise is judged without the crosstalk, and a dead receiver is not alive because of it; the other faults are seen best in the recording itself
        s = torch.fft.rfft(z0*self.fade).abs().square(); noise = ((s*self.outside[f]).sum(1)/s.sum(1).clamp_min(1e-30)).sqrt(); n = self.quiet[option]; early = self.time[None] < n[:, None]; before = ((z0.square()*early).sum(1)/early.sum(1).clamp_min(1)).sqrt()/power.clamp_min(1e-30); before = torch.where(n*DT > 5e-6, before, 0.)
        top = y.abs().amax(1, keepdim=True); rail = ((y >= .998*top).sum(1)+(y <= -.998*top).sum(1))/self.period[f]
        moved = (y[:, 1:]-y[:, :-1]).abs() > 1e-6*top; last = torch.where(moved.any(1), T-1-(moved*self.time[1:]).amax(1), T); silent = last > c['silent_end']*T
        before_end = (self.time[None] >= (T-last-1-2*self.period[f])[:, None]) & (self.time[None] < (T-last)[:, None]); level = (y0.abs()*before_end).amax(1); abrupt = level > .04*top[:, 0]       # a quiet end below the smallest step of the oscilloscope is no fault
        if partner is None or healthy: silent &= abrupt                                     # what goes on in the new recording may be the defect's echo, so it says nothing about the healthy one
        else: tail = self.time[None] >= (T-last)[:, None]; p = ((partner.square()*tail).sum(1)/tail.sum(1).clamp_min(1)).sqrt(); silent &= (p > .1*partner.square().mean(1).sqrt()) & (abrupt | ((partner.abs()*tail).amax(1) > .04*partner.abs().amax(1)))     # the other recording clearly goes on there
        for i, bad in ((5, (noise > c['noise']) | (before > c['early'])), (4, rail > c['clipped_periods']), (3, silent), (2, rms < c['flat']*usual), (1, ~good)): out[bad] = i
        return out

    def __call__(self, raw, base, option):
        """New and healthy recordings [R, T] (base None = no healthy scan) -> reason per recording; the healthy one counts too, because without it the change is wrong."""
        if base is None: return self.one(raw, option)
        zero = lambda v: torch.nan_to_num(v, 0., 0., 0.); b = self.one(base, option, zero(raw), True); a = self.one(raw, option, zero(base)); return torch.where(a > 0, a, b)


def tell(reasons, option=None):
    """Readable warnings: ['P1>P4@200: clipped', ...]."""
    r = reasons.tolist(); o = range(len(r)) if option is None else [int(v) for v in option]; return [f'{OPT.name(i)}: {REASONS[k]}' for i, k in zip(o, r) if k]
