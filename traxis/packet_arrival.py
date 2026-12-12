"""Packet-matched arrival metric (coarse vs fine), defined 2026-12-11 before any result it will judge.

Replaces the tallest-peak E1 arrival as the arrival PASS criterion in future coarse-vs-fine (and speedup-vs-reference)
comparisons; the tallest-peak value (traxis.mesh_pass_metrics.e1_arrival) is still reported alongside for continuity.
Threshold of the convergence comparisons: |arrival difference| < ARRIVAL_PASS_PERIODS (0.05 periods); callers may pass
a tighter `limit_periods` (e.g. the 0.005-period speedup budget).

Rule 1, packet matching (cut-offs confirmed by the user 2026-12-11), applied to every row:
  1. Both signals are band-limited exactly as for E1 (mesh_pass_metrics.band_limit, 0.6-1.4 fc, Tukey 0.2) and their
     envelope packets found with the same detector as E1 (modal_adaptive.packets: local envelope maxima separated by
     a dip below half the smaller peak, subsample peak time).
  2. Significant packets: interior (not clipped at the interval ends) with height >= DETECT (0.10) of that signal's
     largest envelope value in the interval. Candidate partners: interior packets >= PARTNER (0.05) of the other
     signal's maximum.
  3. Matching by time proximity: a significant packet pairs with the nearest candidate of the other signal, only if
     that pairing is mutual-nearest and |dt| <= MATCH_TOLERANCE_PERIODS (0.5) periods.
  4. Row result: max |t_coarse - t_fine| * fc over matched pairs. The row passes iff every significant packet of
     either signal is matched and that maximum is < the limit. Unmatched significant packets fail the row.

Rule 2, ambiguous packet splits (defined by the user 2026-12-11 for all FUTURE comparisons; `ambiguous_split=True`,
the default). The detector merges a peak into a stronger kept peak when the envelope dip between them is above
SPLIT_THRESHOLD (0.5) of the smaller peak. If that deciding dip ratio lies within +/-5 % of the threshold
(0.475-0.525) on EITHER signal, the split is ambiguous: inside the time span of every ambiguous pair (union over both
signals, widened by the half-period match tolerance) whole packets are replaced by the individual envelope peaks
(local maxima; significant >= 10 % with the detector's prominence, partners >= 5 %), which are then matched by position
with the same mutual-nearest, half-period rule. Outside those spans, rule 1 is unchanged.
`ambiguous_split=False` reproduces rule 1 alone (used to reproduce results recorded before 2026-12-11 rule 2).
"""
import numpy as np
from scipy.signal import find_peaks

from .mesh_pass_metrics import ARRIVAL_PASS_PERIODS, band_limit, e1_arrival
from .modal_adaptive import analytic_envelope, packets
from .modal_arrival import subsample_peak

DETECT = .10
PARTNER = .05
MATCH_TOLERANCE_PERIODS = .5
SPLIT_THRESHOLD = .5
SPLIT_AMBIGUITY = .05            # relative band around the split threshold: 0.475 - 0.525


def _ids(t, interval):
    return np.flatnonzero((t >= interval[0]) & (t <= interval[1]))


def _interior_packets(t, e, level, interval):
    return [p for p in packets(t, None, interval=interval, relative_height=level, envelope=e) if not p['clipped'] and p['status'] == 'interior_peak']


def ambiguous_splits(t, e, interval, level):
    """Pairs (t_weaker, t_stronger, ratio) whose merge/split decision in modal_adaptive.packets has a deciding dip ratio
    within SPLIT_AMBIGUITY of SPLIT_THRESHOLD. Mirrors that detector's loop (same peaks, same order, same test)."""
    ids = _ids(t, interval)
    if len(ids) < 5 or e[ids].max() <= 0: return []
    top = float(e[ids].max()); local, _ = find_peaks(e[ids], height=level*top, prominence=.5*level*top); local = ids[local]
    edge = [j for j in (ids[0], ids[-1]) if e[j] >= level*top]; kept = []; out = []
    lo, hi = SPLIT_THRESHOLD*(1-SPLIT_AMBIGUITY), SPLIT_THRESHOLD*(1+SPLIT_AMBIGUITY)
    for j in sorted(set(local.tolist()+edge), key=lambda j: -e[j]):
        ratios = [(float(e[min(j, q):max(j, q)+1].min()/min(e[j], e[q])), q) for q in kept]
        r, q = max(ratios, default=(None, None))
        if r is not None and lo <= r <= hi: out.append((float(t[j]), float(t[q]), r))
        if r is None or r <= SPLIT_THRESHOLD: kept.append(j)      # same decision as the detector (merge iff dip > half)
    return out


def _peaks(t, e, level, interval, prominence):
    """Individual interior envelope maxima >= level * max (subsample times), as packet-like dicts."""
    ids = _ids(t, interval); top = float(e[ids].max())
    loc, _ = find_peaks(e[ids], height=level*top, prominence=(.5*level*top if prominence else None)); out = []
    for k in loc:
        j = ids[k]
        if j in (ids[0], ids[-1]): continue
        p = subsample_peak(t, e, interval=(t[j-1], t[j+1]))
        out.append(dict(time_s=float(p['time_s']), amplitude=float(e[j]), relative_amplitude=float(e[j]/top), individual_peak=True))
    return out


def _items(t, e, level, interval, spans, prominence):
    inside = lambda x: any(a <= x <= b for a, b in spans)
    base = [p for p in _interior_packets(t, e, level, interval) if not inside(p['time_s'])]
    return base + [p for p in _peaks(t, e, level, interval, prominence) if inside(p['time_s'])]


def packet_matched_arrival(t, coarse, fine, fc, *, interval=None, prefiltered=False, ambiguous_split=True,
                           limit_periods=ARRIVAL_PASS_PERIODS):
    t = np.asarray(t, float); interval = interval or (float(t[0]), float(t[-1]))
    hc = np.asarray(coarse, float) if prefiltered else band_limit(t, coarse, fc)
    hf = np.asarray(fine, float) if prefiltered else band_limit(t, fine, fc)
    env = {'coarse': analytic_envelope(hc), 'fine': analytic_envelope(hf)}
    tol = MATCH_TOLERANCE_PERIODS/fc; amb = []
    if ambiguous_split:
        for side in env:
            for level in (DETECT, PARTNER):
                amb += [dict(signal=side, level=level, t_weaker_s=a, t_stronger_s=b, dip_ratio=r) for a, b, r in ambiguous_splits(t, env[side], interval, level)]
    spans = sorted({(min(x['t_weaker_s'], x['t_stronger_s'])-tol, max(x['t_weaker_s'], x['t_stronger_s'])+tol) for x in amb})
    sig = {s: _items(t, env[s], DETECT, interval, spans, True) for s in env}
    cand = {s: _items(t, env[s], PARTNER, interval, spans, False) for s in env}

    def nearest(p, pool):
        return min(pool, key=lambda q: abs(q['time_s']-p['time_s']), default=None)

    pairs, unmatched = {}, []
    for side, other in (('fine', 'coarse'), ('coarse', 'fine')):
        for p in sig[side]:
            q = nearest(p, cand[other]); back = nearest(q, cand[side]) if q is not None else None
            ok = q is not None and abs(q['time_s']-p['time_s']) <= tol and back is not None and abs(back['time_s']-p['time_s']) < 1e-15
            if not ok:
                unmatched.append(dict(signal=side, time_s=p['time_s'], relative_amplitude=p['relative_amplitude'],
                                      individual_peak=p.get('individual_peak', False))); continue
            c, f = (q, p) if side == 'fine' else (p, q)
            key = (round(c['time_s'], 15), round(f['time_s'], 15))
            pairs[key] = dict(coarse_time_s=c['time_s'], fine_time_s=f['time_s'], difference_periods=(c['time_s']-f['time_s'])*fc,
                              coarse_relative_amplitude=c['relative_amplitude'], fine_relative_amplitude=f['relative_amplitude'],
                              amplitude_relative_difference=c['amplitude']/f['amplitude']-1,
                              individual_peaks=bool(c.get('individual_peak') or f.get('individual_peak')))
    pairs = sorted(pairs.values(), key=lambda r: r['fine_time_s'])
    worst = max((abs(r['difference_periods']) for r in pairs), default=None)
    return dict(packet_pairs=pairs, packet_unmatched=unmatched, packet_arrival_max_periods=worst,
                packet_arrival_pass=bool(pairs and not unmatched and worst < limit_periods),
                ambiguous_splits=amb, ambiguous_spans_s=[list(s) for s in spans],
                definition=dict(detect=DETECT, partner=PARTNER, match_tolerance_periods=MATCH_TOLERANCE_PERIODS,
                                threshold_periods=limit_periods, interval_s=list(interval),
                                split_rule=('ambiguous splits (0.475-0.525) matched by individual peaks' if ambiguous_split else 'whole packets only'),
                                split_threshold=SPLIT_THRESHOLD, split_ambiguity=SPLIT_AMBIGUITY))


def tallest_peak_arrival(t, coarse, fine, fc, *, interval=None, prefiltered=False, limit_periods=ARRIVAL_PASS_PERIODS):
    """The previous (continuity) metric: strongest-packet E1 arrival difference, in periods."""
    a = e1_arrival(t, coarse, fc, interval=interval, prefiltered=prefiltered); b = e1_arrival(t, fine, fc, interval=interval, prefiltered=prefiltered)
    d = None if a is None or b is None else (a['time_s']-b['time_s'])*fc
    return dict(tallest_peak_difference_periods=d, tallest_peak_pass=None if d is None else bool(abs(d) < limit_periods))


def arrival_row(t, coarse, fine, fc, *, ambiguous_split=True, **kw):
    """Both metrics for one row; `arrival_pass` is the packet-matched verdict (the criterion from 2026-12-11)."""
    r = packet_matched_arrival(t, coarse, fine, fc, ambiguous_split=ambiguous_split, **kw); r.update(tallest_peak_arrival(t, coarse, fine, fc, **kw))
    r['arrival_pass'] = r['packet_arrival_pass']; r['arrival_criterion'] = 'packet-matched (tallest-peak reported for continuity)'
    return r
