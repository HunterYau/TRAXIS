"""Aluminum material damping as post-processing of undamped impulse responses (new module).

Narrowband mass-proportional model (configs/pzt/aluminum-damping-ono2022.json): for a burst at centre frequency
f_c, damping C = alpha M with alpha = 2 pi eta f_c on the whole coupled assembly. For C = alpha M the damped
impulse response is exp(-alpha t / 2) h(t) = exp(-pi eta f_c t) h(t) (to O(alpha^2/omega^2)), so each burst
frequency gets its own decay applied to the IMPULSE response before the burst convolution.
"""
import json
import math
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parents[1]/'configs/pzt/aluminum-damping-ono2022.json'
NP_PER_DB = 1/(20*math.log10(math.e))


def loss_factor(path=None, override=None):
    """(eta, log). Weak-loss conversion of the bulk attenuation slopes: alpha[Np/m] = a[dB/m/MHz] f[MHz] / 8.686,
    eta = alpha c / (pi f) (frequency independent for a linear-in-f slope); the L and T values are averaged."""
    if override is not None: return float(override), dict(source='override', eta=float(override))
    d = json.loads(Path(path or DEFAULT).read_text()); per = {}
    for wave, m in d['bulk_measurements'].items():
        per[wave] = m['attenuation_db_per_m_per_mhz']*1e-6*NP_PER_DB*m['speed_m_s']/math.pi
    eta = float(np.mean(list(per.values())))
    return eta, dict(source=str(path or DEFAULT), per_wave=per, eta=eta, model=d['model'])


def alpha(fc, eta):
    """Mass-proportional coefficient (1/s) matching loss factor eta at fc (for a direct simulation)."""
    return 2*math.pi*eta*fc


def decay(t, fc, eta):
    return np.exp(-math.pi*eta*fc*np.asarray(t, float))


def damp_impulse(h, dt, fc, eta, t0=None):
    """Damped impulse response for burst frequency fc. Record slot k holds time (k+1) dt unless t0 is given."""
    n = len(h); t = (np.arange(n)+1)*dt if t0 is None else t0+np.arange(n)*dt
    w = decay(t, fc, eta); return h*np.reshape(w, (-1,)+(1,)*(np.ndim(h)-1))
