"""Electrical loading of the PZTs as post-processing of ideal-source / open-circuit impulse responses (new module).

Actuator  (generator with series resistance R_s):   V_pzt  = V_gen  Z_a / (Z_a + R_s)
Receiver  (cable + scope, Z_L = 1/(jw C_L + 1/R_L)): V_meas = V_oc  Z_L / (Z_L + Z_r)
Z_a, Z_r are the in-situ (bonded) full-device impedances, from the electrode-charge impulse response of a
voltage-driven body: Y(f) = jw s Q(f) / V(f), s = full/modelled charge (quarter 4, half 2). With a 1 V discrete
impulse, V(f) = 1. Everything is applied in the frequency domain on zero-padded records (linear, exact for an LTI
system up to the record truncation, which the cosine end taper controls).
"""
import json
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parents[1]/'configs/electrical-loading.json'


def load_config(path=None, **override):
    d = json.loads(Path(path or DEFAULT).read_text()); d.update(override)
    C_L = d['cable_capacitance_f_per_m']*d['cable_length_m']+d['scope_input_capacitance_f']
    return dict(source_series_ohm=float(d['generator_series_resistance_ohm']), load_capacitance_f=float(C_L),
                load_resistance_ohm=float(d['scope_input_resistance_ohm']), file=str(path or DEFAULT))


def end_taper(n, dt, width_s=5e-6):
    m = int(round(width_s/dt)); w = np.ones(n)
    if m: w[-m:] = .5*(1+np.cos(np.pi*np.arange(1, m+1)/m))
    return w


def charge_response(induced_v, cap_f):
    """Electrode charge per volt of a voltage-driven modelled body for a 1 V impulse at step 0.
    induced_v[k] = g.u/C recorded after step k (u^{k+1}); charge Q = C V - g.u."""
    q = -cap_f*np.asarray(induced_v, float); q = np.r_[cap_f, q[:-1]]    # align: slot k <-> u^k (u^0 = 0, V^0 = 1)
    return q


def admittance(q, dt, scale, nfft):
    """Full-device admittance Y(f) on the rfft grid of length nfft (q tapered by the caller)."""
    f = np.fft.rfftfreq(nfft, dt); return f, 1j*2*np.pi*f*scale*np.fft.rfft(q, nfft)


def source_factor(Z_a, R_s):
    return np.ones_like(Z_a) if R_s == 0 else Z_a/(Z_a+R_s)


def load_impedance(f, C_L, R_L):
    w = 2*np.pi*np.asarray(f, float); Y = 1j*w*C_L+(0. if not np.isfinite(R_L) else 1/R_L)
    with np.errstate(divide='ignore'): return np.where(Y == 0, np.inf, 1/np.where(Y == 0, 1, Y))


def receiver_factor(Z_L, Z_r):
    Z_L = np.asarray(Z_L, complex)
    out = np.ones(np.broadcast(Z_L, Z_r).shape, complex); fin = np.isfinite(Z_L)
    out[fin] = (Z_L/(Z_L+Z_r))[fin] if np.ndim(Z_r) == 0 else Z_L[fin]/(Z_L[fin]+np.asarray(Z_r)[fin])
    return out


def apply(h, factor, nfft):
    """Filter a record (time along axis 0) by factor(f) on the rfft grid of nfft; returns the first len(h) samples."""
    H = np.fft.rfft(h, nfft, axis=0); sh = (-1,)+(1,)*(H.ndim-1)
    return np.fft.irfft(H*np.reshape(factor, sh), nfft, axis=0)[:len(h)]
