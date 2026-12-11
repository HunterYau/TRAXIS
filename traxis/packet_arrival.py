"""Packet-matched arrival metric (coarse vs fine), defined 2026-12-11 before any result it will judge.

Replaces the tallest-peak E1 arrival as the arrival PASS criterion in future coarse-vs-fine comparisons; the
tallest-peak value (traxis.mesh_pass_metrics.e1_arrival) is still reported alongside for continuity. Threshold
unchanged: |arrival difference| < ARRIVAL_PASS_PERIODS (0.05 periods).

Definition (applied to every row):
  1. Both signals are band-limited exactly as for E1 (mesh_pass_metrics.band_limit, 0.6-1.4 fc, Tukey 0.2) and their
     envelope packets found with the same detector as E1 (modal_adaptive.packets: local envelope maxima separated by
     a dip below half the smaller peak, subsample peak time).
  2. Significant packets: interior (not clipped at the interval ends) with height >= DETECT (0.10) of that signal's
     largest envelope value in the interval. Candidate partners: interior packets >= PARTNER (0.05) of the other
     signal's maximum (a lower level, so a packet just above 10 % on one mesh and just below on the other still pairs).
  3. Matching by time proximity: a significant packet pairs with the nearest candidate packet of the other signal,
     only if that pairing is mutual-nearest and |dt| <= MATCH_TOLERANCE_PERIODS (0.5) periods.
  4. Row result: max |t_coarse - t_fine| * fc over matched pairs. The row passes the arrival test iff every
     significant packet of either signal is matched and that maximum is < 0.05 periods. Unmatched significant packets
     are listed and fail the row.
"""
import numpy as np

from .mesh_pass_metrics import ARRIVAL_PASS_PERIODS, band_limit, e1_arrival
from .modal_adaptive import packets

DETECT = .10
PARTNER = .05
MATCH_TOLERANCE_PERIODS = .5


def _interior(t, h, level, interval):
    return [p for p in packets(t, h, interval=interval, relative_height=level) if not p['clipped'] and p['status'] == 'interior_peak']


def packet_matched_arrival(t, coarse, fine, fc, *, interval=None, prefiltered=False):
    t = np.asarray(t, float); interval = interval or (float(t[0]), float(t[-1]))
    hc = np.asarray(coarse, float) if prefiltered else band_limit(t, coarse, fc)
    hf = np.asarray(fine, float) if prefiltered else band_limit(t, fine, fc)
    sig = {'coarse': _interior(t, hc, DETECT, interval), 'fine': _interior(t, hf, DETECT, interval)}
    cand = {'coarse': _interior(t, hc, PARTNER, interval), 'fine': _interior(t, hf, PARTNER, interval)}
    tol = MATCH_TOLERANCE_PERIODS/fc

    def nearest(p, pool):
        return min(pool, key=lambda q: abs(q['time_s']-p['time_s']), default=None)

    pairs, unmatched = {}, []
    for side, other in (('fine', 'coarse'), ('coarse', 'fine')):
        for p in sig[side]:
            q = nearest(p, cand[other]); back = nearest(q, cand[side]) if q is not None else None
            ok = q is not None and abs(q['time_s']-p['time_s']) <= tol and back is not None and abs(back['time_s']-p['time_s']) < 1e-15
            if not ok:
                unmatched.append(dict(signal=side, time_s=p['time_s'], relative_amplitude=p['relative_amplitude'])); continue
            c, f = (q, p) if side == 'fine' else (p, q)
            key = (round(c['time_s'], 15), round(f['time_s'], 15))
            pairs[key] = dict(coarse_time_s=c['time_s'], fine_time_s=f['time_s'], difference_periods=(c['time_s']-f['time_s'])*fc,
                              coarse_relative_amplitude=c['relative_amplitude'], fine_relative_amplitude=f['relative_amplitude'],
                              amplitude_relative_difference=c['amplitude']/f['amplitude']-1)
    pairs = sorted(pairs.values(), key=lambda r: r['fine_time_s'])
    worst = max((abs(r['difference_periods']) for r in pairs), default=None)
    return dict(packet_pairs=pairs, packet_unmatched=unmatched, packet_arrival_max_periods=worst,
                packet_arrival_pass=bool(pairs and not unmatched and worst < ARRIVAL_PASS_PERIODS),
                definition=dict(detect=DETECT, partner=PARTNER, match_tolerance_periods=MATCH_TOLERANCE_PERIODS,
                                threshold_periods=ARRIVAL_PASS_PERIODS, interval_s=list(interval)))


def tallest_peak_arrival(t, coarse, fine, fc, *, interval=None, prefiltered=False):
    """The previous (continuity) metric: strongest-packet E1 arrival difference, in periods."""
    a = e1_arrival(t, coarse, fc, interval=interval, prefiltered=prefiltered); b = e1_arrival(t, fine, fc, interval=interval, prefiltered=prefiltered)
    d = None if a is None or b is None else (a['time_s']-b['time_s'])*fc
    return dict(tallest_peak_difference_periods=d, tallest_peak_pass=None if d is None else bool(abs(d) < ARRIVAL_PASS_PERIODS))


def arrival_row(t, coarse, fine, fc, **kw):
    """Both metrics for one row; `arrival_pass` is the packet-matched verdict (the criterion from 2026-12-11)."""
    r = packet_matched_arrival(t, coarse, fine, fc, **kw); r.update(tallest_peak_arrival(t, coarse, fine, fc, **kw))
    r['arrival_pass'] = r['packet_arrival_pass']; r['arrival_criterion'] = 'packet-matched (tallest-peak reported for continuity)'
    return r
