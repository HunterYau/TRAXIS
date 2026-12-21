# relevance of the one-axis high-order K0b errors: |T (M_spec - M_exact)| vs |T M_exact| (R = identity, one-axis paths)
import sys, json, numpy as np
from examples import dsm_wall_tables as wt
from examples.dsm_assemble import BINS, load_table
from examples.dsm_stage1 import DT0
from examples.dsm_walls3_checks import ident
from traxis import dsm_method as dmm, dsm_walls3 as dw3
T, _ = load_table(); c = wt.CFG['free']; out = {}
for bi in map(int, sys.argv[1:]):
    nT = wt.n_table(T[bi]); k = dmm.Waves(dmm.plate_cells(), BINS[bi], DT0).k.real.astype(float); res = {}
    for s, r in (('B', 'B'), ('A', 'B')):
        wp = dw3.WallPaths3(c['pos'][s], c['pos'][r], *c['L'], 1.52, nT, guards=False, corner_parts=('ray',))
        one = [p for p in wp.paths if not (p[1] and p[2])]
        Ms = np.zeros((nT+1, 2, 3, nT+1, 2, 3), complex); Mg = np.zeros_like(Ms)
        for i in range(3):
            cols = [(n, f) for n in range(nT+1) for f in (0, 1) if not (n == 0 and f == 1)]
            bb = np.zeros((len(cols), nT+1, 2, 3), complex)
            for j, (n, f) in enumerate(cols): bb[j, n, f, i] = 1.
            A = wp.apply(bb, k, ident, [nT]*3, paths=one)
            for j, (n, f) in enumerate(cols): Ms[:, :, :, n, f, i] = A[j]
            for path in one: Mg[:, :, i, :, :, i] += dw3.image_graf(wp.E, path[1], path[2], wp.shift, k[i], i, nT)
        TM = lambda M: np.einsum('mij,mfjngk->mfingk', T[bi, :nT+1], M)
        d = TM(Ms-Mg); g = TM(Mg)
        res[f'{s}->{r}'] = dict(rel_TM_all=float(np.abs(d).max()/np.abs(g).max()), rel_M_all=float(np.abs(Ms-Mg).max()/np.abs(Mg).max()),
                                rel_TM_orders_le8=float(np.abs(d[:9, :, :, :9]).max()/np.abs(g).max()))
    out[bi] = res; print(bi, res, flush=True)
json.dump(out, open('docs/research-results/dsm/stage5/walls3/k0b_relevance.json', 'w'), indent=1)
