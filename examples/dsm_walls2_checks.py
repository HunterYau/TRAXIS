"""Amendment-2 checks of the wall matrices v2 at single bins (free plate, recesses A, B):
  python -m examples.dsm_walls2_checks bin <bin>     -> docs/research-results/dsm/stage5/walls2/check_<bin>.json
Per bin:
  * B->B split by path class (one-axis; corner real segment; corner legs): spectral radius of T M (all waves, S0/SH0, A0),
    largest low-order (n <= 2) S0/SH0 entry, guard statistics (G1, G2, rule-E1 drops, order switches);
  * corner quadrature convergence: corner paths with nalpha_per 2 vs 4 (order-switch splitting on and off);
  * reciprocity of A->B vs B->A by path class (orders <= 4, eps-normalised, relative to max |M|), as
    examples.dsm_walls_tests.reciprocity.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_walls2_tables as w2
from examples.dsm_assemble import BINS, load_table
from traxis import dsm_walls2 as dw2

OUT = Path('docs/research-results/dsm/stage5/walls2')
ONE = lambda p: not (p[1] and p[2]); COR = lambda p: bool(p[1] and p[2])


def contour_mode(mode):
    orig = dw2.WallPaths2._contour_orig
    def contour(self, xw, yw, k, *a, **kw):
        al, w = orig(self, xw, yw, k, *a, **kw)
        if xw and yw and mode != 'all': w = np.where((al.imag == 0) if mode == 'real' else (al.imag != 0), w, 0)
        return al, w
    dw2.WallPaths2.contour = contour


def rho(T, bi, M, waves):
    n = M.shape[0]; TM = np.einsum('mij,mfjngk->mfingk', T[bi, :n], M); K = np.zeros((n, 2, 3), bool)
    for i in waves: K[:, :, i] = True
    K[0, 1, :] = False; idx = np.flatnonzero(K.ravel()); A = TM.reshape(n*6, n*6)[np.ix_(idx, idx)]
    return float(np.abs(np.linalg.eigvals(A)).max())


def check(bi):
    T, _ = load_table(); dw2.WallPaths2._contour_orig = dw2.WallPaths2.contour; res = dict(bin=bi, f_kHz=round(BINS[bi]/1e3, 2))
    t0 = time.time(); parts = {}
    for name, sel, mode in (('one-axis', ONE, 'all'), ('corner real', COR, 'real'), ('corner legs', COR, 'legs')):
        contour_mode(mode)
        try:
            info, M, st = w2.build_bin('free', 'B', 'B', bi, T=T, save=False, paths=sel); parts[name] = M; res[f'stats {name}'] = dict(st)
        except dw2.WallGuardError as e:
            res[f'GUARD {name}'] = str(e); parts[name] = None
    contour_mode('all')
    lo = (slice(0, 3), slice(None), [0, 2], slice(0, 3), slice(None), [0, 2])
    combos = dict(parts); 
    if all(v is not None for v in parts.values()):
        combos['one-axis + corner real'] = parts['one-axis']+parts['corner real']; combos['all'] = sum(parts.values())
    res['B->B'] = {k: dict(rho_all=rho(T, bi, M, (0, 1, 2)), rho_S0SH0=rho(T, bi, M, (0, 2)), rho_A0=rho(T, bi, M, (1,)),
                            max_low_S0SH0=float(np.abs(M[lo]).max())) for k, M in combos.items() if M is not None}
    res['t_split_s'] = time.time()-t0
    # corner quadrature convergence (full corner contribution, B->B)
    conv = {}
    for split in (False, True):
        try:
            Ms = {nap: w2.build_bin('free', 'B', 'B', bi, T=T, save=False, paths=COR, split=split, nalpha_per=nap)[1] for nap in (2., 4.)}
            d = Ms[4.]-Ms[2.]; sc = np.abs(Ms[4.]).max()
            conv[f'split {split}'] = dict(rel_max=float(np.abs(d).max()/sc), rel_low_S0SH0=float(np.abs(d[lo]).max()/max(np.abs(Ms[4.][lo]).max(), 1e-300)),
                                         rel_A0=float(np.abs(d[..., 1]).max()/max(np.abs(Ms[4.][..., 1]).max(), 1e-300)))
        except dw2.WallGuardError as e:
            conv[f'split {split}'] = f'GUARD {e}'
    res['corner convergence nalpha 2 vs 4'] = conv
    # reciprocity A->B vs B->A, orders <= 4
    NO = 4; rec = {}
    for name, sel in (('one-axis', ONE), ('corner', COR)):
        try:
            MAB = w2.build_bin('free', 'A', 'B', bi, T=T, save=False, paths=sel)[1][:NO+1, :, :, :NO+1]
            MBA = w2.build_bin('free', 'B', 'A', bi, T=T, save=False, paths=sel)[1][:NO+1, :, :, :NO+1]
        except dw2.WallGuardError as e:
            rec[name] = f'GUARD {e}'; continue
        ep = np.where(np.arange(NO+1) == 0, 1., 2.)
        X = MAB/ep[:, None, None, None, None, None]; Y = np.transpose(MBA, (3, 4, 5, 0, 1, 2))/ep[None, None, None, :, None, None]
        msk = np.ones(X.shape, bool); msk[0, 1] = False; msk[:, :, :, 0, 1] = False
        sc = np.abs(X[msk]).max(); blocks = {}
        for a_ in range(3):
            for b_ in range(3):
                xa, ya = X[:, :, a_, :, :, b_], Y[:, :, a_, :, :, b_]
                if np.abs(xa).max() > 1e-6*sc: blocks[f'{"S0 A0 SH0".split()[a_]}<-{"S0 A0 SH0".split()[b_]}'] = float(np.abs(xa-ya).max()/sc)
        rec[name] = dict(asym=float(np.abs(X-Y)[msk].max()/sc), blocks=blocks)
    res['reciprocity A<->B (orders <= 4)'] = rec; res['t_s'] = time.time()-t0
    OUT.mkdir(parents=True, exist_ok=True); (OUT/f'check_{bi:03d}.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    check(int(sys.argv[2]))
