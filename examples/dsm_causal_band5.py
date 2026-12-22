"""P1 processing rule (docs/dsm-stage6-ray-walls-protocol.md, scope change 2026-12-21): band W5 (0 below 25 kHz, raised
cosine 25-60 kHz, 1 on 60-440 kHz, cosine to 0 at 470 kHz), minimum-phase h5 by the P0 recipe; applied AFTER the
reconstruction as a causal linear convolution for the method, and after the burst for the direct runs. Bursts 100-300 kHz.
NEW module (dsm_causal_band, P0, unchanged)."""
from functools import lru_cache

import numpy as np
from scipy.signal import fftconvolve

N_REF = 97575; EPS = 1e-12; TAPER = (300e-6, 420e-6); EDGES = (25e3, 60e3, 440e3, 470e3); VERSION = 'causal-band5-1'
BURSTS = (100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3)


def W5(f):
    lo0, lo1, hi0, hi1 = EDGES; f = np.abs(np.asarray(f, float)); w = np.zeros_like(f)
    w[(f >= lo1) & (f <= hi0)] = 1.
    m = (f > lo0) & (f < lo1); w[m] = .5*(1-np.cos(np.pi*(f[m]-lo0)/(lo1-lo0)))
    m = (f > hi0) & (f < hi1); w[m] = .5*(1+np.cos(np.pi*(f[m]-hi0)/(hi1-hi0)))
    return w


@lru_cache(maxsize=4)
def h5(dt):
    from scipy.fft import fft, ifft, next_fast_len
    N = next_fast_len(8*N_REF); f = np.fft.fftfreq(N, dt); L = np.log(np.maximum(W5(f), EPS))
    c = ifft(L).real; w = np.zeros(N); w[0] = 1.; w[1:(N+1)//2] = 2.
    if N % 2 == 0: w[N//2] = 1.
    h = ifft(np.exp(fft(c*w))).real[:N_REF]; lag = np.arange(N_REF)*dt; a, b = TAPER
    tap = np.where(lag < a, 1., np.where(lag > b, 0., .5*(1+np.cos(np.pi*(lag-a)/(b-a)))))
    out = h*tap; out.setflags(write=False); return out


def direct(x, dt, freqs=BURSTS):
    """Direct route: burst -> h5 (causal, linear), length len(x)."""
    from examples.dataset_step2_axisym import bursts
    n = len(x); h = h5(dt)
    return {fc: fftconvolve(b, h)[:n] for fc, b in bursts(np.asarray(x, float), dt, list(freqs)).items()}


def method(y_raw, dt, freqs=BURSTS):
    """Method route: raw reconstruction on the record (no band weight) -> burst -> h5 (causal, linear)."""
    return direct(y_raw, dt, freqs)


def direct_signals(defect_dir, healthy_dir, receivers, freqs=BURSTS):
    from examples import dsm_compare as dc
    d = dc.load_records(defect_dir); h = dc.load_records(healthy_dir); n = min(len(d['volt']), len(h['volt'])); out = {}
    for m in receivers:
        x = d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)]
        for fc, y in direct(x, d['dt'], freqs).items(): out[(m, fc)] = y
    return out, d['dt']


# ------------------------------------------------------------------------------------------------------------ amendment P1b
EDGES_B = (25e3, 60e3, 425e3, 455e3); R_EDGES = (20e3, 25e3, 455e3, 470e3); VERSION_B = 'causal-band5b-1'


def W5b(f):
    lo0, lo1, hi0, hi1 = EDGES_B; f = np.abs(np.asarray(f, float)); w = np.zeros_like(f)
    w[(f >= lo1) & (f <= hi0)] = 1.
    m = (f > lo0) & (f < lo1); w[m] = .5*(1-np.cos(np.pi*(f[m]-lo0)/(lo1-lo0)))
    m = (f > hi0) & (f < hi1); w[m] = .5*(1+np.cos(np.pi*(f[m]-hi0)/(hi1-hi0)))
    return w


def R_window(f):
    """Method reconstruction window (spectra only); R W5b == W5b exactly."""
    a, b, c, d = R_EDGES; f = np.asarray(f, float); r = np.ones_like(f)
    m = f < b; r[m] = np.where(f[m] <= a, 0., .5*(1-np.cos(np.pi*(f[m]-a)/(b-a))))
    m = f > c; r[m] = np.where(f[m] >= d, 0., .5*(1+np.cos(np.pi*(f[m]-c)/(d-c))))
    return r


@lru_cache(maxsize=4)
def h5b(dt):
    from scipy.fft import fft, ifft, next_fast_len
    N = next_fast_len(8*N_REF); f = np.fft.fftfreq(N, dt); L = np.log(np.maximum(W5b(f), EPS))
    c = ifft(L).real; w = np.zeros(N); w[0] = 1.; w[1:(N+1)//2] = 2.
    if N % 2 == 0: w[N//2] = 1.
    h = ifft(np.exp(fft(c*w))).real[:N_REF]; lag = np.arange(N_REF)*dt; a, b = TAPER
    tap = np.where(lag < a, 1., np.where(lag > b, 0., .5*(1+np.cos(np.pi*(lag-a)/(b-a)))))
    out = h*tap; out.setflags(write=False); return out


def direct_b(x, dt, freqs=BURSTS):
    from examples.dataset_step2_axisym import bursts
    n = len(x); h = h5b(dt)
    return {fc: fftconvolve(b, h)[:n] for fc, b in bursts(np.asarray(x, float), dt, list(freqs)).items()}


def check_R(bins):
    d = float(np.abs(R_window(bins)*W5b(bins)-W5b(bins)).max())
    if d != 0.: raise AssertionError(f'R W5b != W5b on the bins: {d}')
    return d
