"""Mandatory causal processing (docs/dsm-stage6-ray-walls-protocol.md, P0; user decision 2026-12-21, option a).

h_t: minimum-phase impulse response with |H| = max(W4, 1e-12) (real cepstrum, dt0 grid, n_ref = 97575, N = next_fast_len(8 n_ref)),
cosine-tapered from 1 at 300 us to 0 at 420 us, truncated to n_ref. Direct: burst -> causal linear convolution with h_t.
Method: spectra assembled WITHOUT W4, times H_t(bins) (DTFT of the same h_t), synthesised, then burst.
"""
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from examples import dsm_assemble as da
from examples.dataset_step2_axisym import band_weight_v4, bursts

N_REF = 97575; EPS = 1e-12; TAPER = (300e-6, 420e-6); VERSION = 'causal-band-1'


@lru_cache(maxsize=4)
def h_t(dt):
    from scipy.fft import fft, ifft, next_fast_len
    N = next_fast_len(8*N_REF); f = np.fft.fftfreq(N, dt); L = np.log(np.maximum(band_weight_v4(f), EPS))
    c = ifft(L).real; w = np.zeros(N); w[0] = 1.; w[1:(N+1)//2] = 2.
    if N % 2 == 0: w[N//2] = 1.
    h = ifft(np.exp(fft(c*w))).real[:N_REF]; lag = np.arange(N_REF)*dt; a, b = TAPER
    tap = np.where(lag < a, 1., np.where(lag > b, 0., .5*(1+np.cos(np.pi*(lag-a)/(b-a)))))
    out = h*tap; out.setflags(write=False); return out


@lru_cache(maxsize=4)
def H_bins(dt):
    h = h_t(dt); l = np.arange(len(h))*dt; H = np.zeros(len(da.BINS), complex)
    for s in range(0, len(h), 8192): H += np.exp(-2j*np.pi*np.outer(da.BINS, l[s:s+8192]))@h[s:s+8192]
    H.setflags(write=False); return H


def H_at(freqs, dt):
    h = h_t(dt); l = np.arange(len(h))*dt; f = np.atleast_1d(np.asarray(freqs, float)); H = np.zeros(len(f), complex)
    for s in range(0, len(h), 8192): H += np.exp(-2j*np.pi*np.outer(f, l[s:s+8192]))@h[s:s+8192]
    return H


def direct(x, dt, freqs):
    """Causal processing of an impulse record (or difference of records): {fc: burst -> h_t}, length len(x)."""
    from scipy.signal import fftconvolve
    n = len(x); h = h_t(dt)
    return {fc: fftconvolve(b, h)[:n] for fc, b in bursts(np.asarray(x, float), dt, list(freqs)).items()}


def direct_signals(defect_dir, healthy_dir, receivers, freqs):
    from examples import dsm_compare as dc
    d = dc.load_records(defect_dir); h = dc.load_records(healthy_dir); n = min(len(d['volt']), len(h['volt'])); out = {}
    for m in receivers:
        x = d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)]
        for fc, y in direct(x, d['dt'], freqs).items(): out[(m, fc)] = y
    return out, d['dt']


@contextmanager
def causal_assembly():
    """Inside: dsm_assemble_walls.assemble_walls runs with W4 -> 1 and its final synthesis uses H_t (main and self term).
    Do NOT compute direct signals inside this context (band_weight_v4 is patched)."""
    import examples.dataset_step2_axisym as ax
    from examples import dsm_assemble_walls as aw
    ow, ot = ax.band_weight_v4, aw.to_time_w

    def tt(Pm, Ps, v, dt, steps):
        H = H_bins(dt); return ot(H*Pm, H*Ps, v, dt, steps)
    ax.band_weight_v4 = lambda f: np.ones_like(np.asarray(f, float)); aw.to_time_w = tt
    try:
        yield
    finally:
        ax.band_weight_v4, aw.to_time_w = ow, ot
