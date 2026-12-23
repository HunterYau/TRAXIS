"""Part D2: real-world effects on the shortcut output (NEW module; traxis.aluminum_damping / electrical_loading unchanged).

process(y, dt, freqs, effects) replaces c5.direct_b(y, dt, freqs) for a receiver impulse response y (V per V at the actuator,
record slot k at time (k+1) dt), applying the effects to the IMPULSE response before the burst and the h5b filter:
  * aluminium damping (per burst fc): y -> exp(-pi eta fc t) y   (aluminum_damping.damp_impulse; Step 4 qualified)
  * receiver electrical loading (cable + scope on the receiving PZT): Fr(f)
  * generator loading Fs(f): ONLY when the input is the generator voltage (effects['input'] == 'generator'); with the ideal
    actuator voltage as input (the simulator and the shortcut) Fs is not applied.
Effects default OFF: process(y, dt, freqs) == c5.direct_b(y, dt, freqs) exactly (used for every shortcut-vs-simulator test).
Fs, Fr come from the SM412 requalification runs (examples.q5_effects_sm412: factors.npz), interpolated in f.
"""
import numpy as np

OFF = dict(damping=False, loading=False, input='actuator')


def factors(path='outputs/q5-effects-sm412/factors.npz'):
    z = np.load(path); return z['f'], z['Fs'], z['Fr']


def _interp_c(fq, f, F):
    return np.interp(fq, f, F.real)+1j*np.interp(fq, f, F.imag)


def process(y, dt, freqs, effects=None, eta=None, fac=None):
    from examples import dsm_causal_band5 as c5
    e = dict(OFF, **(effects or {}))
    if not e['damping'] and not e['loading']: return c5.direct_b(y, dt, freqs)
    y = np.asarray(y, float)
    if e['loading']:
        f0, Fs, Fr = fac or factors(); n = len(y); nf = 4*n; fq = np.fft.rfftfreq(nf, dt)
        F = _interp_c(fq, f0, Fr)*(_interp_c(fq, f0, Fs) if e['input'] == 'generator' else 1.)
        F[fq > f0[-1]] = F[np.searchsorted(fq, f0[-1])-1]
        y = np.fft.irfft(np.fft.rfft(y, nf)*F, nf)[:n]
    out = {}
    for fc in freqs:
        x = y
        if e['damping']:
            from traxis.aluminum_damping import damp_impulse, loss_factor
            x = damp_impulse(y, dt, fc, loss_factor()[0] if eta is None else eta)
        out[fc] = c5.direct_b(x, dt, [fc])[fc]
    return out
