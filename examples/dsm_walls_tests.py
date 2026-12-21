"""Checks of the wall module traxis.dsm_walls (DSM stage 4d). Results -> docs/research-results/dsm/stage4/.
  python -m examples.dsm_walls_tests images        exact image solutions with R = identity (all paths, corners included)
  python -m examples.dsm_walls_tests reciprocity   M_AB vs M_BA^T (eps-normalised) by path class, real edge R, 3 bins
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import hankel2, jv

from traxis import dsm_walls as dw

OUT = Path('docs/research-results/dsm/stage4'); LX, LY = .38, .28; RECS = [(.115, .14), (.265, .14)]


def ident(kt, nopole=None):
    return np.broadcast_to(np.eye(3, dtype=complex), (len(np.atleast_1d(kt)), 3, 3)).copy()


def images():
    k = np.array([150., 400., 260.]); NO = 34
    rng = np.random.default_rng(0); rr = .02*np.sqrt(rng.random(60)); th = 2*np.pi*rng.random(60); px, py = rr*np.cos(th), rr*np.sin(th)
    def basis(fam, i, n, x, y, kind):
        r = np.hypot(x, y); t = np.arctan2(y, x); Z = hankel2(n, k[i]*r) if kind == 'H' else jv(n, k[i]*r)
        return Z*dw._trig(fam, i, n, t)
    res = []
    for src, rec in ((RECS[0], RECS[0]), (RECS[0], RECS[1]), (RECS[1], RECS[0]), ((.18, .07), (.265, .2))):
        wp = dw.WallPaths(src, rec, LX, LY, 1.0, NO); E = wp.E; worst = {}
        def mirror(e, x, y):
            psi, X = E[e]; nx, ny = math.cos(psi), math.sin(psi); d = x*nx+y*ny-X; return x-2*d*nx, y-2*d*ny
        for path in wp.paths:
            D, xw, yw, gap = path
            for i in range(3):
                for (n, fam) in ((0, 0), (3, 0), (5, 1), (1, 1), (12, 0)):
                    b = np.zeros((1, NO+1, 2, 3), complex); b[0, n, fam, i] = 1.
                    a = wp.apply(b, k, ident, [NO]*3, paths=[path])[0]
                    f = sum(a[m, fm, i]*basis(fm, i, m, px, py, 'J') for m in range(NO+1) for fm in (0, 1))
                    qx, qy = px+rec[0]-src[0], py+rec[1]-src[1]
                    for e in reversed(xw+yw): qx, qy = mirror(e, qx, qy)
                    ref = basis(fam, i, n, qx, qy, 'H'); key = 'corner' if (xw and yw) else 'one-axis'
                    worst[key] = max(worst.get(key, 0.), float(np.linalg.norm(f-ref)/np.linalg.norm(ref)))
        res.append(dict(src=src, rec=rec, paths=len(wp.paths), worst=worst)); print(res[-1], flush=True)
    out = dict(test='wall paths vs exact image solutions, R = identity, k = (150, 400, 260) rad/m, |image - rec| <= 1 m, '
                    'orders/families (0c, 3c, 5s, 1s, 12c), 60 points within 20 mm', results=res,
               worst=max(max(r['worst'].values()) for r in res))
    (OUT/'walls_images.json').write_text(json.dumps(out, indent=1)); print('worst', out['worst'])


def reciprocity():
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_method as dmm
    pc = dmm.plate_cells(); cell = de.EdgeCell(pc); BINS = np.arange(19, 423)/900e-6; NO = 4
    cols = [(n, fm, i) for i in range(3) for n in range(NO+1) for fm in (0, 1) if not (fm == 1 and n == 0)]
    ep = np.array([1. if n == 0 else 2. for (n, fm, i) in cols]); ty = np.array([i for (n, fm, i) in cols])
    sels = {'single edge': lambda p: len(p[1])+len(p[2]) == 1, 'one-axis multiple': lambda p: (not (p[1] and p[2])) and len(p[1])+len(p[2]) > 1,
            'corner': lambda p: bool(p[1] and p[2])}
    res = []
    for bi in (30, 200, 400):
        f = BINS[bi]; wv = dmm.Waves(pc, f, DT0)
        rb = de.RBin(dict(np.load(f'outputs/dsm/edge/R_{bi:03d}.npz')), de.tabulate_imag(pc, f, DT0, cell), cell, wv, DT0)
        rb.set_poles(de.edge_poles(cell, wv, DT0))
        def M(src, rec, sel):
            wp = dw.WallPaths(src, rec, LX, LY, .8, NO); wp.paths = [p for p in wp.paths if sel(p)]
            bb = np.zeros((len(cols), NO+1, 2, 3), complex)
            for c, (n, fm, i) in enumerate(cols): bb[c, n, fm, i] = 1.
            a = wp.apply(bb, wv.k, rb, [NO]*3)
            return np.array([[a[c, n, fm, i] for (n, fm, i) in cols] for c in range(len(cols))]).T
        for name, sel in sels.items():
            for pair in ((RECS[0], RECS[0]), (RECS[0], RECS[1])):
                X = M(pair[0], pair[1], sel); Y = (X if pair[0] == pair[1] else M(pair[1], pair[0], sel)).T
                Xs, Ys = X/ep[:, None], Y/ep[None, :]; sc = abs(Xs).max(); blocks = {}
                for a_ in range(3):
                    for b_ in range(3):
                        blk = np.ix_(ty == a_, ty == b_)
                        if abs(Xs[blk]).max() > 1e-6*sc: blocks[f'{dmm.LAB[a_]}<-{dmm.LAB[b_]}'] = float(abs(Xs[blk]-Ys[blk]).max()/sc)
                r = dict(bin=bi, f_kHz=round(f/1e3, 2), paths=name, pair='self' if pair[0] == pair[1] else 'A->B',
                         asym=float(abs(Xs-Ys).max()/sc), blocks=blocks); res.append(r); print(r, flush=True)
    out = dict(test='reciprocity of the wall operator: M_AB[m, n] / eps_m vs M_BA[n, m] / eps_n (orders <= 4, all types/families), '
                    'relative to max |M|; free plate 380 x 280, A (115, 140), B (265, 140), paths |image - rec| <= 0.8 m', results=res)
    (OUT/'walls_reciprocity.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True); t = time.time(); {'images': images, 'reciprocity': reciprocity}[sys.argv[1]](); print(f'{time.time()-t:.0f} s')
