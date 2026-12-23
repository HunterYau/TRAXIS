"""Fast processed method signals: same result as the P1b route (dsm_method.synth -> self-term convolution -> bursts -> h5b),
to rounding. NEW module. The bin sum is a chirp-z transform; the self term, the burst and h5b are causal linear
convolutions truncated to the record, so they are one product in the frequency domain (one FFT of the record per
receiver, kernels computed once per (dt, record length))."""
from functools import lru_cache

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import czt

from examples import dsm_causal_band5 as c5


def synth_many(X, f, period, j0, n, dt):
    """dsm_method.synth for rows X (r, nb) at t = (j0 + j) dt, j < n; f must be equally spaced bins of `period`."""
    f = np.asarray(f, float); X = np.atleast_2d(X); k = np.rint(f*period); step = 1/period
    if np.any(np.abs(k-f*period) > 1e-6) or np.any(np.diff(k) != 1) or k[0] <= 0: raise ValueError('f must be consecutive bins of the period')
    w = np.exp(2j*np.pi*step*dt); a0 = np.exp(2j*np.pi*step*j0*dt); j = np.arange(n)
    # sum_q X_q exp(2 pi i (k0 + q) step (j0 + j) dt) = exp(2 pi i k0 step (j0+j) dt) sum_q X_q (a0 w^j)^q
    z = czt(X, m=n, w=w, a=1/a0, axis=1)                   # scipy: sum x_q (a w^-j)^-q
    return 2*np.real(np.exp(2j*np.pi*k[0]*step*(j0+j)*dt)[None, :]*z)*dt/period


@lru_cache(maxsize=2)
def _kernels(dt, n, freqs):
    from examples.dataset_step2_axisym import bursts
    d = np.zeros(n); d[0] = 1.; L = next_fast_len(2*n, real=True); K = c5.direct_b(d, dt, list(freqs))
    return L, np.stack([rfft(K[fc], L) for fc in freqs])


def series(f, spec, spec_self, vh, dt, period, freqs=c5.BURSTS):
    """{(m, fc): signal}. spec {m: (nb,)} and spec_self (nb,) already carry the band weight R; vh {m: healthy record}."""
    ms = list(spec); n = len(vh[ms[0]]); L, K = _kernels(dt, n, tuple(freqs))
    Y = rfft(synth_many(np.stack([spec[m] for m in ms]), f, period, 1, n, dt), L, axis=1); rho = rfft(synth_many(spec_self, f, period, 0, n, dt)[0], L); out = {}
    for i, m in enumerate(ms):
        x = irfft(Y[i]-rho*rfft(np.asarray(vh[m], float), L), L)[:n]; X = rfft(x, L)          # the record is cut to n samples before the bursts
        y = irfft(X[None, :]*K, L, axis=1)[:, :n]
        for q, fc in enumerate(freqs): out[(m, fc)] = y[q]
    return out
