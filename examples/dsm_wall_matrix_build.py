"""Frozen L2 wall operators (160 nodes, drop 1e-3) of the existing cases as cached matrices: S2, B, S3S3, S1S1, S1S3, S3S1."""
import json
import sys

import numpy as np

from examples import dsm_full_method as fm, dsm_holdout4_cmp as hc, dsm_plate_fast as pf, dsm_wall_matrix as wm


def masks(mat, s, nt={}):
    if s not in nt: nt[s] = pf.mask(mat.k, fm.A[s], np.array([hc.n_table(x) for x in hc.table_full('S1' if s == 'B' else s)]))
    return nt[s]


def get(mat, s, r, nodes=fm.NODES, drop=fm.DROP, info=None):
    return wm.cached(mat, np.array(fm.POS[s]), np.array(fm.POS[r]), masks(mat, s)[1], masks(mat, r)[1], nodes, drop, max(fm.A[s], fm.A[r]), info)


if __name__ == '__main__':
    mat = pf.Material()
    for p in (sys.argv[1:] or ['S2-S2', 'B-B', 'S3-S3', 'S1-S1', 'S1-S3', 'S3-S1']):
        i = {}; get(mat, *p.split('-'), info=i); print(p, json.dumps(i, default=float), flush=True)
