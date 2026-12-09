"""Shared comparison for slab PZT runs (same probes and dt): pointwise Phase 2 metrics and
peak-relative errors (difference envelope / largest reference burst envelope across the band)."""
import numpy as np
from scipy.signal import fftconvolve

from examples.q5_phase3_strip import burst
from examples.q5_pzt_refinement import channels
from traxis.mesh_pass_metrics import band_limit, padded_analytic, windowed_errors

FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3)
DIP = (270e3, 285e3)          # the ~283 kHz receiver-voltage dip


def bursts(rec, dt, n):
    out = {}
    for q, y in channels(rec).items():
        h = y.mean(axis=1)[:n]
        for fc in FREQS:
            N = n+int(np.ceil(5/fc/dt)); t = np.arange(N)*dt
            out[q, fc] = (t, fftconvolve(h, burst(t, fc))[:N], h)
    return out


def compare(test, ref):
    """test/ref: loaded npz records with equal dt. Returns rows per (quantity, frequency)."""
    dt = float(ref['dt']); assert abs(float(test['dt'])-dt) < 1e-15*dt
    n = min(len(ref['volt']), len(test['volt'])); bt, br = bursts(test, dt, n), bursts(ref, dt, n)
    peak = {}
    for (q, fc), (t, y, _) in br.items():
        peak[q] = max(peak.get(q, 0.), abs(padded_analytic(band_limit(t, y, fc))).max())
    rows = []
    for (q, fc), (t, yr, hr) in br.items():
        yt, ht = bt[q, fc][1], bt[q, fc][2]
        ar, at = padded_analytic(band_limit(t, yr, fc)), padded_analytic(band_limit(t, yt, fc))
        ad = padded_analytic(band_limit(t, yt-yr, fc)); ip = np.argmax(abs(ar)); w = windowed_errors(t, yt, yr, t[-1], fc)
        e = np.exp(-2j*np.pi*fc*np.arange(n)*dt); Hr, Ht = np.sum(hr*e), np.sum(ht*e)
        rows.append(dict(quantity=q, frequency_hz=fc, in_dip=fc in DIP,
                         envelope_err=w['envelope_relative'], phase_err_periods=w['phase_periods'],
                         peak_amplitude_rel=float(abs(at).max()/abs(ar).max()-1),
                         phase_at_peak_deg=float(np.degrees(np.angle(at[ip]/ar[ip]))),
                         transfer_amplitude_rel=float(abs(Ht)/abs(Hr)-1),
                         peak_relative_err=float(abs(ad).max()/peak[q])))
    return rows


def show(rows, label):
    for r in rows:
        print(f"{label:14s} {r['frequency_hz']/1e3:4.0f} {r['quantity']:19s} env {100*r['envelope_err']:6.2f}% "
              f"ph {100*r['phase_err_periods']:5.2f}% | amp {100*r['peak_amplitude_rel']:+6.2f}% "
              f"{r['phase_at_peak_deg']:+6.2f} deg | peak-rel {100*r['peak_relative_err']:6.2f}%{' (dip)' if r['in_dip'] else ''}")
