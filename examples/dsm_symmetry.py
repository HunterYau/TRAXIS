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
    new = {k: f[k][i] for k in ('response', 'response_direct') if k in f.files}
    if 'response_drive' in f.files: s = list(s6.PZT8); new['response_drive'] = f['response_drive'][[next(q for q, m_ in enumerate(s) if sensor(j, m_) == g) for g in s]]
    np.savez(t, **new, y=f['y'][i], t=f['t'], transmitter=f['transmitter'], receiver=f['receiver'], burst_hz=f['burst_hz'], meta=json.dumps(m)); os.replace(t, dst); return Path(dst)


def wall_image(W, j):
    """The stored wall x -> y (dsm_wall_matrix.WallM) as the wall g_j(x) -> g_j(y), without building it. Between exponential orders m (out) and n (in):
    a rotation by phi multiplies by exp(-i (m - n) phi); a mirror exchanges n with -n, with (-1)^n from J_-n and a sign for the SH0 potential (type 2; 0 = S0, 1 = A0), which is odd under a mirror."""
    from examples.dsm_wall_matrix import WallM
    R = s6.OPS[j][0]; mir = np.linalg.det(R) < 0; phi = float(np.arctan2(R[1, 0], R[0, 0])); B = {}                      # mirror: p = R(phi) after y -> -y
    for (a, b), M in W.B.items():
        No, Ni = (M.shape[1]-1)//2, (M.shape[2]-1)//2; m, n = np.arange(-No, No+1), np.arange(-Ni, Ni+1)
        if mir: M = M[:, ::-1, ::-1]*(((-1.)**(m[:, None]+n[None]))*(-1. if (a == 2) != (b == 2) else 1.))
        B[(a, b)] = (M*np.exp(-1j*(m[:, None]-n[None])*phi)).astype(np.complex64)
    return WallM(B, W.Nin, W.Nout)
