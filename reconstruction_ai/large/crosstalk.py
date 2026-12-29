"""Removes crosstalk: the sending pulse that jumps from the cable of the sender to the cable of the receiver, without a way through the plate.

It is there from time 0, long before the first wave: the closest PZTs are 210 mm apart. So every recording tells its own crosstalk. The known pulse (5 periods, sin^2 window, through the simulator's filter) is fitted to the part
before the first wave can arrive, and the whole pulse is subtracted. The fit may change its strength, sign and phase, and a little its envelope (a small delay, or a cable that is stronger at some frequencies); a constant
voltage and a slow drift (mains hum) in that part are fitted too, but not subtracted. Where little of the pulse can be seen, the fit stays close to zero.

Uses only the recording itself, its frequency, and the planned PZT positions. Switched on with bad_readings.crosstalk (preparation 3): Check judges the noise after it, and Prepare takes the recordings without it."""
import copy

import numpy as np
import torch

from .core import DT, FREQ, KHZ, OPT, T

FAR = np.linalg.norm(OPT.sensors[OPT.tx]-OPT.sensors[OPT.rx], axis=1)/1e3          # metres
WHAT = dict(what='crosstalk.py. fastest: m/s, no wave of any plate is faster (S0 of the simulated plates: up to 5.45 km/s, plus 3% other metal, 1.75% direction, 1.2% temperature). noise: usual noise against a usual pulse. envelope_us: usual shift of the envelope',
            fastest=5900., noise=.02, envelope_us=.5)


def with_crosstalk_removed(settings):
    """The same settings with preparation 3: preparation 2 (nothing hidden) and crosstalk removed."""
    from .honest import nothing_hidden
    s = nothing_hidden(settings, 3); s['bad_readings'] = dict(copy.deepcopy(s['bad_readings']), crosstalk=dict(WHAT)); return s


def pulse(khz, n=T):
    """The sending pulse as the recordings show it, largest value 1: complex [n], the real part is the pulse itself."""
    from scipy.signal import fftconvolve, hilbert
    from plate_recordings.core import burst

    from .store import band_filter
    y = fftconvolve(burst(np.arange(4*n)*DT, khz*1e3), band_filter(DT, 4*n))[:4*n]; return (hilbert(y)/np.abs(hilbert(y)).max())[:n]


class Crosstalk:
    def __init__(self, c, device='cuda'):
        t = np.arange(T)*DT; self.wait = (FAR/c['fastest']/DT).astype(int); S, K = [], []
        shapes = {}
        for i, k in enumerate(KHZ): p = pulse(k); q = np.gradient(p*np.exp(-2j*np.pi*k*1e3*t), DT*1e6)*np.exp(2j*np.pi*k*1e3*t)*c['envelope_us']; shapes[i] = np.stack([p.real, p.imag, q.real, q.imag])          # the pulse, a quarter period later, and what a shift of the envelope changes
        for f, n in zip(FREQ, self.wait):
            s = shapes[f]; x = np.concatenate([s, np.ones((1, T)), t[None]/t[n]])[:, :n]; prior = np.array([1., 1., 1., 1., 1e-2, 1e-2]); A = x@x.T/c['noise']**2+np.diag(prior); k = np.zeros((4, self.wait.max())); k[:, :n] = np.linalg.solve(A, x/c['noise']**2)[:4]; S.append(s); K.append(k)
        put = lambda v: torch.tensor(np.stack(v), dtype=torch.float32, device=device); self.shape, self.fit = put(S), put(K)          # [280, 4, T], [280, 4, longest wait]

    @torch.no_grad()
    def part(self, y, option):
        """y [..., T] volts, option [...] -> crosstalk of every recording [..., T] volts."""
        o = option.flatten(); x = torch.nan_to_num(y.reshape(-1, T), 0., 0., 0.); a = torch.bmm(self.fit[o], x[:, :self.fit.shape[2], None].to(self.fit.dtype)); return torch.bmm(a.transpose(1, 2), self.shape[o])[:, 0].reshape(y.shape)

    def __call__(self, y, option): return y-self.part(y, option)


def remover(bad_readings, device='cuda'):
    """None, or the step that removes crosstalk. settings['bad_readings']."""
    c = bad_readings.get('crosstalk'); return Crosstalk(c, device) if c else None
