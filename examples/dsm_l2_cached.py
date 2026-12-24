"""Frozen method L2 with the wall operators taken as stored matrices (dsm_wall_matrix). Same formulas and settings; NEW module."""
import copy

import numpy as np

from examples import dsm_full_method as fm, dsm_later_bounces as lb, dsm_plate_fast as pf, dsm_wall_matrix_build as wb


class Method(fm.Method):
    """fm.Method with self.M from the matrix cache; `share` = another Method of the same case (reuses walls, masks, interaction)."""

    def __init__(self, case, inp=None, share=None, get=wb.get):
        real, dress = pf.Wall, fm.Dress; sites = fm.CASES[case][0]; it = ((s, r) for s in sites for r in sites)         # order of fm.Method.__init__
        pf.Wall = (lambda mat, *a, **k: share.M[next(it)]) if share else (lambda mat, *a, **k: get(mat, *next(it)))
        if share: fm.Dress = lambda i: share.dress
        try: super().__init__(case, inp=inp)
        finally: pf.Wall, fm.Dress = real, dress


def total(M):
    """(signals {key: series}, J, stopped)."""
    Y, cs, ok = M.bounces(log=False); return lb.add(M.main, *Y[0]), len(cs), ok, cs


def stored(case):
    z = np.load(fm.OUT/f'signals_{case}.npz'); k = [(a, float(b)) for a, b in (x.split('|') for x in z['keys'])]; y = z['main']+z['bounces'].sum(0); return dict(zip(k, y)), int(z['J'])


def rel(y, ref, W, den=None):
    n = np.linalg.norm; return {k: float(n((y[k]-ref[k])[W])/n((den or ref)[k][W])) for k in ref}


def variant(inp, fit):
    """inp with replaced fits {(site, m, charge): coef}."""
    i = copy.copy(inp); tx = inp['tx']; i['inc'] = {s: fit[(s, tx, False)] for s in inp['sites']}; i['G'] = {s: {m: fit[(s, m, True)] for m in inp['rx']} for s in inp['sites']}; i['Gs'] = {s: fit[(s, tx, True)] for s in inp['sites']}; return i
