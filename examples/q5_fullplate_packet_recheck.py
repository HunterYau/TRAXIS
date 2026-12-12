"""Informational re-check: packet-matched arrival metric (traxis.packet_arrival, cut-offs confirmed 2026-12-11) applied
to every full-plate G row. Recorded verdicts (analysis.json) are NOT changed; output goes to packet_recheck.json.

Same bursts and channels as examples.q5_fullplate_runs.stage_analyze. The official G arrival (tallest-peak E1) was
evaluated over the whole burst record in both windows, so the arrival re-check uses the same interval: its result is
identical for the early and whole windows and is reported once per comparison.
python -m examples.q5_fullplate_packet_recheck
"""
import json
from pathlib import Path

import numpy as np

from examples import q5_fullplate_runs as F
from traxis.packet_arrival import arrival_row
from traxis.record_time import burst_response

OUT = F.DOCS/'packet_recheck.json'


def main():
    R = {n: dict(np.load(F.OUT/n/'records.npz')) for n in F.RUNS}
    dt = float(R['F-D']['dt']); C = {n: F._channels(R[n]) for n in R}; n = min(len(R['C-D']['volt']), len(R['F-D']['volt']))
    official = json.loads((F.DOCS/'analysis.json').read_text())
    res = dict(note='informational re-check; recorded verdicts unchanged', interval='whole burst record (as the official G arrival)', comparisons={})
    for tag, (a, b, ah, bh) in (('defect', ('C-D', 'F-D', None, None)), ('healthy', ('C-H', 'F-H', None, None)),
                                ('defect_minus_healthy', ('C-D', 'F-D', 'C-H', 'F-H'))):
        offi = {(r['quantity'], r['frequency_hz']): r for r in official[f'G_{tag}_whole']['rows']}
        rows = []
        for q in C[a]:
            for fc in F.FREQS:
                ya = C[a][q][:n]-(C[ah][q][:n] if ah else 0.); yb = C[b][q][:n]-(C[bh][q][:n] if bh else 0.)
                t, yc = burst_response(ya, dt, fc); _, yf = burst_response(yb, dt, fc)
                r = arrival_row(t, yc, yf, fc, ambiguous_split=False); o = offi[(q, fc)]
                rows.append(dict(quantity=q, frequency_hz=fc, judged=bool(fc >= 100e3 and fc not in F.DIP),
                                 packet_arrival_pass=r['packet_arrival_pass'], packet_arrival_max_periods=r['packet_arrival_max_periods'],
                                 pairs=len(r['packet_pairs']), unmatched=r['packet_unmatched'], packet_pairs=r['packet_pairs'],
                                 tallest_peak_difference_periods=r['tallest_peak_difference_periods'],
                                 official_tallest_peak_periods=o.get('arrival_difference_periods'), official_arrival_pass=o.get('arrival_pass')))
        J = [r for r in rows if r['judged']]; U = [r for r in rows if not r['judged']]
        def summ(rs):
            w = max((r for r in rs if r['packet_arrival_max_periods'] is not None), key=lambda r: r['packet_arrival_max_periods'], default=None)
            return dict(rows=len(rs), packet_pass=sum(r['packet_arrival_pass'] for r in rs), packet_fail=[(r['quantity'], r['frequency_hz'],
                        r['packet_arrival_max_periods'], len(r['unmatched'])) for r in rs if not r['packet_arrival_pass']],
                        worst_packet_periods=w and (w['packet_arrival_max_periods'], w['quantity'], w['frequency_hz']),
                        pairs_total=sum(r['pairs'] for r in rs), unmatched_total=sum(len(r['unmatched']) for r in rs),
                        official_tallest_fail=sum(r['official_arrival_pass'] is False for r in rs),
                        tallest_recomputed_equals_official=all(r['tallest_peak_difference_periods'] == r['official_tallest_peak_periods'] for r in rs))
        res['comparisons'][tag] = dict(judged=summ(J), reported_only=summ(U), rows=rows)
        print(tag, 'judged', {k: v for k, v in summ(J).items()}, '| reported-only', {k: v for k, v in summ(U).items() if k != 'packet_fail'},
              'fails', summ(U)['packet_fail'], flush=True)
    OUT.write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    main()
