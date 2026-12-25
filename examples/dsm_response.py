"""Complex frequency responses in the plate files (format 2) and the bursts rebuilt from them.

Convention: response(f) = sum_j x_j exp(-2 pi i f t_j), x_j the voltage at t_j = (j+1) dt after a unit drive sample at t = 0, record 450 us. Any drive s (samples at 0, dt, ...) gives
  y(t) = scale * Re sum_f response(f) * S(f) * exp(2 pi i f t),   S(f) = sum_j s_j exp(-2 pi i f j dt),   scale = 2 dt df,   as long as drive and response together stay below the period 1/df = 1800 us.
The defect responses are valid from 25 to 455 kHz (band filter h5b); walls are included up to 440 kHz.

  python -m examples.dsm_response healthy <folder>     writes healthy_response.npz (once for all plates) and checks it
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import czt

from examples import dsm_causal_band5 as c5, dsm_fast_signals as fs, dsm_store as st

FORMAT = 2; KEEP = 54; LIMIT = 1e-5; ALL = tuple(f'P{i}' for i in range(1, 9)); PAIRS = [(c, r) for c in range(8) for r in range(8) if r != c]; HEALTHY = 'healthy_response.npz'
TEXT = 'y(t) = scale * Re sum_f response * burst_filter * exp(2 pi i f t); scale, frequency_hz and burst_filter are in shared/healthy_response.npz'


def dft(x, f, dt, first=1):
    """sum_j x_j exp(-2 pi i f (j + first) dt) on equally spaced f."""
    f = np.asarray(f); return czt(x, m=len(f), w=np.exp(-2j*np.pi*(f[1]-f[0])*dt), a=np.exp(2j*np.pi*f[0]*dt), axis=-1)*np.exp(-2j*np.pi*f*first*dt)


def rebuild(response, burst_filter, f, t, scale):
    """(pairs, bursts, times)."""
    return scale*np.real((np.asarray(response, complex)[:, None]*burst_filter[None])@np.exp(2j*np.pi*np.outer(f, t)))


def plate_fields(P, healthy, f, period, n, dt):
    """New fields of one plate from its spectra P (8, 8, nb), transmitter x receiver. The voltage record x is that of dsm_fast_signals.series before the bursts."""
    R = c5.R_window(f); L = next_fast_len(2*n, real=True); D = []
    for c, a in enumerate(ALL):
        o = [r for r in range(8) if r != c]; y = fs.synth_many(R*P[c, o], f, period, 1, n, dt); rho = rfft(fs.synth_many(R*P[c, c], f, period, 0, n, dt)[0], L)
        D.append(dft(y-irfft(rho*rfft(np.stack([healthy(a, ALL[r]) for r in o]), L, axis=1), L, axis=1)[:, :n], f, dt))
    return dict(response=np.concatenate(D).astype(np.complex64), response_direct=np.stack([P[c, r] for c, r in PAIRS]).astype(np.complex64), response_drive=np.stack([P[c, c] for c in range(8)]).astype(np.complex64))


def error(a, b):
    """Largest relative difference of any signal."""
    return float((np.linalg.norm(a-b, axis=-1)/np.linalg.norm(b, axis=-1)).max())


def check(z, h, y=None):
    """Bursts rebuilt from the plate file z against its stored signals (or y): defect part, and healthy + defect."""
    y = (z['y'] if y is None else y).astype(float); a = [h[k] for k in ('burst_filter', 'frequency_hz', 't', 'scale')]
    if not np.array_equal(z['t'], h['t']) or z['transmitter'].tolist() != h['transmitter'].tolist() or z['receiver'].tolist() != h['receiver'].tolist(): raise ValueError('other times or pairs than the healthy file')
    d = rebuild(z['response'], *a); return dict(defect=error(d, y), healthy_plus_defect=error(rebuild(h['response'], *a)+d, h['y']+y))


def healthy(folder):
    from examples import dsm_dataset_plate as dp, dsm_rw_assemble as ra
    B = dp.Bench(); f, dt, n = B.mat.f, B.healthy.dt, len(B.runs['P1']['volt']); period = ra.period_of(dp.pf.GRID); e = np.zeros(n); e[0] = 1.; k = c5.direct_b(e, dt); t = (np.arange(n//KEEP)+1)*KEEP*dt
    v = np.stack([B.healthy(ALL[c], ALL[r]) for c, r in PAIRS]); H = dft(v, f, dt); S = np.stack([dft(k[fc], f, dt, 0) for fc in c5.BURSTS]); y = np.stack([[q[KEEP-1::KEEP] for q in c5.direct_b(x, dt).values()] for x in v]); scale = 2*dt/period
    er = error(rebuild(H, S, f, t, scale), y); print(f'healthy bursts rebuilt: worst {er:.1e}')
    if er > LIMIT: raise ArithmeticError('healthy response does not rebuild the bursts')
    p = Path(folder)/HEALTHY; p.parent.mkdir(parents=True, exist_ok=True); q = p.with_suffix(f'.{os.getpid()}.npz')
    meta = dict(format=FORMAT, what='healthy plate, all 8 transmitters', rebuild=TEXT, convention='response = sum_j v_j exp(-2 pi i f t_j), t_j = (j+1) dt, per unit drive sample at t = 0', units='V per unit drive sample', bond='salol 30 um under every PZT', note='P3-P8 from the P1 and P2 runs by the symmetry of the plate', runs={s: st.sha(B.runs[s]['dir']/'records.npz') for s in B.runs})
    np.savez(q, response=H, y=y, t=t, transmitter=np.array([ALL[c] for c, _ in PAIRS]), receiver=np.array([ALL[r] for _, r in PAIRS]), frequency_hz=f, burst_hz=np.array(c5.BURSTS), burst_filter=S, filter=dft(np.asarray(c5.h5b(dt)), f, dt, 0), band_window=c5.R_window(f), scale=scale, dt=dt, meta=json.dumps(meta)); os.replace(q, p); st.seal(p, kind='healthy response', rebuilt_worst=er); return p


if __name__ == '__main__' and sys.argv[1] == 'healthy': print(healthy(sys.argv[2]))
