"""Diagnosis only (method L2 is frozen and unchanged): does the early signal come from late waves that wrap round the 1800 us period in bounce 1?

The input of bounce 1 is passed through the same time window as the later bounces (what hits the recess after 420-440 us cannot reach a PZT before 400 us).
  python -m examples.dsm_first_bounce_window <plate of dsm_label_test or of the pilot> [transmitters, e.g. P5,P7]
"""
import json
import sys

import numpy as np

from examples import dsm_dataset_plate as dp, dsm_full_method as fm, dsm_label_test as lt, dsm_pilot as pi, dsm_rw_assemble as ra


class Windowed:
    """A stored wall whose first use gets a windowed input."""

    def __init__(self, W, mat): self.W, self.first, self.Pi = W, True, ra.Pi(mat.f, ra.period_of(dp.pf.GRID), **fm.WIN)

    def apply(self, c):
        if self.first: self.first = False; z = np.zeros_like(c); [z.__setitem__((slice(None), q), np.where(c[:, q] != 0, self.Pi(c[:, q]), 0.)) for q in range(c.shape[1])]; c = z
        return self.W.apply(c)


def early(Y, D, cols, t):
    n = np.linalg.norm; return {(cols[c], r, f): float(n(y[t < dp.arrival(D, cols[c], r)-10e-6])/n(y[t <= dp.T_END])) for (c, r, f), y in Y.items()}


def main(name, cols=','.join(dp.ALL)):
    cols = tuple(cols.split(',')); D = {**pi.PLATES, **lt.plates()}[name]; B = dp.Bench(); P = {f'D{i+1}': q for i, q in enumerate(D)}; S = {}; fit = {}; info = {}; R = B.runs['P1']
    for s, q in P.items(): T, nT = dp.table(q['diameter'], q['depth']); S[s] = dict(pos=np.array([q['x'], q['y']])/1e3, a=q['diameter']/2e3, T=T, nT=nT)
    No = int(max(v['nT'].max() for v in S.values()))+1
    for s, q in P.items(): fit.update({(s, *k): v for k, v in B.fits((q['x'], q['y']), dp.pl.Clock(), No).items() if k[1] or k[0] in cols})
    walls = {(s, r): B.wall(P, s, r, info) for s in P for r in P}; run = lambda f: dp.pl.plate(S, fit, R['volt'], R['ids'], B.healthy.dt, f, B.CW, B.mat, cols=cols, healthy=B.healthy)['signals']
    a = run(lambda s, r, *x: walls[(s, r)]); b = run(lambda s, r, *x: Windowed(walls[(s, r)], B.mat)); t = (np.arange(len(next(iter(a.values()))))+1)*B.healthy.dt; W = t <= dp.T_END; n = np.linalg.norm
    ea, eb = early(a, D, cols, t), early(b, D, cols, t); ch = {k: float(n((b[k]-a[k])[W])/n(a[k][W])) for k in a}; k = max(ea, key=ea.get); h = max(eb, key=eb.get)
    print(json.dumps(dict(plate=name, transmitters=cols, early_frozen=ea[k], at=k, same_signal_windowed=eb[k], worst_windowed=eb[h], signals_over_limit=(sum(v > dp.PRE for v in ea.values()), sum(v > dp.PRE for v in eb.values())), change_0_400_worst=max(ch.values()), change_median=float(np.median(list(ch.values())))), default=float), flush=True)


if __name__ == '__main__': main(*sys.argv[1:])
