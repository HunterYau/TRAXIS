"""Copies of a generated plate by the 8 mirror and rotation symmetries of the square plate with its 8 PZTs (operations of dsm_stage6.OPS). No new calculation.

A plate with recesses at p and signal a -> r becomes the plate with recesses at g(p) and the same signal at g(a) -> g(r).
"""
import json
import os
from pathlib import Path

import numpy as np

from examples import dsm_stage6 as s6

NAMES = ('identity', 'mirror on the diagonal x = y', 'mirror left-right', 'mirror top-bottom', 'rotation 180', 'rotation 90', 'rotation 270', 'mirror on the diagonal x + y = 500')


def sensor(j, m):
    """PZT at the image of PZT m."""
    p = s6.g_apply(j, s6.PZT8[m]); return next(k for k, v in s6.PZT8.items() if np.allclose(v, p))


def defects(D, j): return [dict(q, **dict(zip(('x', 'y'), (float(v) for v in s6.g_apply(j, (q['x'], q['y'])))))) for q in D]


def copy_file(src, dst, j):
    """Copy of a plate file; pairs in the same order as in every generated file."""
    f = np.load(src); m = json.loads(str(f['meta'])); a, r = f['transmitter'].tolist(), f['receiver'].tolist(); at = {(sensor(j, x), sensor(j, y)): i for i, (x, y) in enumerate(zip(a, r))}; i = [at[k] for k in zip(a, r)]
    m = dict(m, plate=Path(dst).stem, defects=defects(m['defects'], j), copy_of=m['plate'], symmetry=NAMES[j], symmetry_index=j, checks=dict(m['checks'], note='checks of the source plate')); t = Path(dst).with_suffix('.tmp.npz')
    np.savez(t, y=f['y'][i], t=f['t'], transmitter=f['transmitter'], receiver=f['receiver'], burst_hz=f['burst_hz'], meta=json.dumps(m)); os.replace(t, dst); return Path(dst)
