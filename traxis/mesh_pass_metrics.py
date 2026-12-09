"""Realistic two-mesh pass metrics for S0/A0 signals (post-processing only).

Replaces the whole-record raw L2 pass test, which is dominated by plate-edge
reflections, with metrics restricted to the physically meaningful window:

1. E1 arrival difference (band-limited, zero-padded envelope peak; the dd828e8
   estimator). Pass: |coarse - fine| < 0.05 carrier periods.
2. Windowed envelope and phase error over [0, first edge reflection), with the
   window end computed from geometry and the analytical S0 group velocity only.
   Envelope error  = ||(|a_c| - |a_f|)|| / ||a_f||
   Phase error     = energy-weighted RMS of angle(a_c conj(a_f)) / 2 pi, in
                     carrier periods (0.02 = 7.2 degrees).
   Pass: both < 2 %. Not applicable when the mode's direct packet (10 % envelope
   support) is not inside the window.
3. Defect-induced signal (defect minus healthy) through the same metrics, or
   'unavailable' when no healthy run exists.
4. Whole-record raw L2: reported only, never a pass criterion.
Nothing here aligns, shifts or rescales a signal.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal.windows import tukey

from .modal_adaptive import packets
from .modal_arrival import padded_analytic

ARRIVAL_PASS_PERIODS = .05
WINDOWED_PASS = .02
REFERENCE_CSV = Path(__file__).resolve().parents[1]/'docs/research-results/defect-spatial-accuracy/analytical-reference.csv'


def analytical_group_velocity(frequency_hz, mode='S0', path=REFERENCE_CSV):
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            if int(float(row['frequency_hz'])) == int(frequency_hz) and row['mode'] == mode:
                return float(row['group_speed_m_s'])
    raise KeyError(f'No analytical {mode} group velocity at {frequency_hz} Hz')


def band_limit(t, y, fc, band=(.6, 1.4), edge_taper=.2):
    """Zero-padded FFT band-pass with a Tukey taper across the band (the E1 filter)."""
    y = np.asarray(y, float); n = len(y); N = next_fast_len(2*n); dt = float(t[1]-t[0])
    Y = rfft(y, N); f = rfftfreq(N, dt); ids = np.flatnonzero((f >= band[0]*fc) & (f <= band[1]*fc))
    H = np.zeros(len(f)); H[ids] = tukey(len(ids), edge_taper)
    return irfft(Y*H, N)[:n]


def e1_arrival(t, y, fc, *, interval=None, prefiltered=False):
    """Strongest interior envelope peak of the band-limited history (None if clipped)."""
    h = np.asarray(y, float) if prefiltered else band_limit(t, y, fc)
    found = packets(t, h, interval=interval or (float(t[0]), float(t[-1])))
    p = found[0] if found else None
    if p is None or p['clipped'] or p['status'] != 'interior_peak':
        return None
    return dict(time_s=p['time_s'], support_s=p['support_s'], fwhm_s=p['fwhm_s'])


def first_edge_reflection_s(source_xy, observer_xy, plate_xy, velocity_m_s, *, source_radius_m=0.):
    """Earliest onset of a single plate-edge reflection: mirror the observer in each
    of the four edges; the burst starts at t=0 at the nearest point of the source."""
    s = np.asarray(source_xy, float); o = np.asarray(observer_xy, float); L = np.asarray(plate_xy, float)
    images = [(-o[0], o[1]), (2*L[0]-o[0], o[1]), (o[0], -o[1]), (o[0], 2*L[1]-o[1])]
    distance = min(np.linalg.norm(s-np.asarray(i)) for i in images)-source_radius_m
    return float(distance/velocity_m_s)


def end_window(t, end_s, taper_s):
    """1 before end-taper, cos^2 to 0 at end_s, 0 after (one-sided, no shift)."""
    t = np.asarray(t, float); w = np.ones(len(t)); ramp = (t > end_s-taper_s) & (t < end_s)
    w[ramp] = np.cos(.5*np.pi*(t[ramp]-(end_s-taper_s))/taper_s)**2; w[t >= end_s] = 0.
    return w


def windowed_errors(t, coarse, fine, end_s, fc, *, taper_periods=1.):
    w = end_window(t, end_s, taper_periods/fc)
    ac = padded_analytic(np.asarray(coarse, float)*w); af = padded_analytic(np.asarray(fine, float)*w)
    keep = np.asarray(t) < end_s; ec, ef = abs(ac[keep]), abs(af[keep])
    reference = np.linalg.norm(af[keep])
    if reference == 0:
        return dict(envelope_relative=None, phase_periods=None)
    weight = ef**2; dphi = np.angle(ac[keep]*np.conj(af[keep]))
    return dict(envelope_relative=float(np.linalg.norm(ec-ef)/reference),
                phase_periods=float(np.sqrt(np.sum(weight*dphi**2)/np.sum(weight))/(2*np.pi)))


def raw_l2(coarse, fine):
    return float(np.linalg.norm(np.asarray(coarse)-np.asarray(fine))/np.linalg.norm(fine))


def compare(t, coarse, fine, fc, window_end_s, *, prefiltered=False, arrival_interval=None, arrival=True):
    """One frequency/mode row. `coarse`/`fine` share the time vector `t`."""
    row = dict(frequency_hz=fc, window_end_s=window_end_s, raw_l2_relative=raw_l2(coarse, fine), raw_l2_is_pass_criterion=False)
    a = e1_arrival(t, coarse, fc, interval=arrival_interval, prefiltered=prefiltered) if arrival else None
    b = e1_arrival(t, fine, fc, interval=arrival_interval, prefiltered=prefiltered) if arrival else None
    if arrival:
        diff = None if a is None or b is None else (a['time_s']-b['time_s'])*fc
        row.update(coarse_arrival_s=a and a['time_s'], fine_arrival_s=b and b['time_s'], arrival_difference_periods=diff,
                   arrival_pass=None if diff is None else bool(abs(diff) < ARRIVAL_PASS_PERIODS))
    inside = True if not arrival else bool(b is not None and b['support_s'][1] <= window_end_s)
    row['direct_packet_inside_window'] = inside
    if inside:
        row.update(windowed_errors(t, coarse, fine, window_end_s, fc))
        row['windowed_pass'] = bool(row['envelope_relative'] is not None and row['envelope_relative'] < WINDOWED_PASS
                                    and row['phase_periods'] < WINDOWED_PASS)
    else:
        row.update(envelope_relative=None, phase_periods=None, windowed_pass=None)
    return row


def defect_induced(t, defect_coarse, healthy_coarse, defect_fine, healthy_fine, fc, window_end_s, **kwargs):
    if healthy_coarse is None or healthy_fine is None:
        return dict(status='unavailable', reason='no healthy (intact) companion run for these meshes')
    row = compare(t, np.asarray(defect_coarse)-healthy_coarse, np.asarray(defect_fine)-healthy_fine, fc, window_end_s, **kwargs)
    row['status'] = 'computed'
    return row
