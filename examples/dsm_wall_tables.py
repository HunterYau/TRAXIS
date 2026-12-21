"""Wall matrices M (recess src -> walls -> recess rec) per bin for the DSM assembly (stage 4d), built with traxis.dsm_walls.

  python -m examples.dsm_wall_tables build <plate> <src> <rec> [--workers 4] [--bins a:b]
  python -m examples.dsm_wall_tables time <plate> <src> <rec> <bin>

Per bin, M maps outgoing coefficients (n <= nT, family, wave) at src to regular coefficients (m <= nT, family, wave) at rec,
nT = the highest table order with |T| > 1e-9 max|T| at that bin (only those orders are scattered again). Stored as
outputs/dsm/walls/<plate>_<src>_<rec>/M_<bin>.npy, shape (nT+1, 2, 3, nT+1, 2, 3) [out..., in...].

Path selection (time limits; docs/dsm-stage4-method.md):
  * S0 / SH0 initial types: every image path with D <= D_s (a fixed set at all bins: no spectral edge);
  * A0: weight w(tau), tau = D / c_g,A0(f): 1 for tau <= tau1, cos^2 to 0 at tau2 (smooth in f, so no ringing; the
    dropped content arrives after the window and the late paths cannot wrap on the 900 us period).
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path('outputs/dsm/walls')
# per plate: size (m), recess / map positions (m), time limits
CFG = {
    'free': dict(L=(.380, .280), pos={'A': (.115, .140), 'B': (.265, .140), 'Bs': (.275, .140)},
                 D_s=1.52, tau1=280e-6, tau2=340e-6),
}


def n_table(Tb, rel=1e-9):
    m = abs(Tb).reshape(Tb.shape[0], -1).max(1); return int(np.flatnonzero(m > rel*m.max()).max())


def cg_A0(pc, f, dt):
    from traxis import dsm_method as dmm
    h = 5e-4*f; k1 = dmm.Waves(pc, f-h, dt).k[1]; k2 = dmm.Waves(pc, f+h, dt).k[1]
    return float(2*math.pi*2*h/(k2-k1).real)


def build_bin(plate, src, rec, bi, T=None, save=True, nalpha_per=2., nmin=128):
    from examples.dsm_assemble import BINS, load_table
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_method as dmm, dsm_walls as dw
    c = CFG[plate]; d = OUT/f'{plate}_{src}_{rec}'; path = d/f'M_{bi:03d}.npy'
    if save and path.exists(): return dict(bin=bi, cached=True)
    t0 = time.perf_counter()
    if T is None: T, _ = load_table()
    pc = dmm.plate_cells(); cell = de.EdgeCell(pc); f = BINS[bi]; wv = dmm.Waves(pc, f, DT0); nT = n_table(T[bi])
    rb = de.RBin(dict(np.load(f'outputs/dsm/edge/R_{bi:03d}.npz')), de.tabulate_imag(pc, f, DT0, cell), cell, wv, DT0)
    rb.set_poles(de.edge_poles(cell, wv, DT0)); t_r = time.perf_counter()-t0
    cg = cg_A0(pc, f, DT0)

    def weight(D, i):
        if i != 1: return 1. if D <= c['D_s'] else 0.
        tau = D/cg
        if tau <= c['tau1']: return 1.
        if tau >= c['tau2']: return 0.
        return math.cos(.5*math.pi*(tau-c['tau1'])/(c['tau2']-c['tau1']))**2

    Dmax = max(c['D_s'], cg*c['tau2'])
    wp = dw.WallPaths(c['pos'][src], c['pos'][rec], c['L'][0], c['L'][1], Dmax, nT)
    M = np.zeros((nT+1, 2, 3, nT+1, 2, 3), complex)
    for i in range(3):
        cols = [(n, fm) for n in range(nT+1) for fm in (0, 1) if not (n == 0 and fm == 1)]
        b = np.zeros((len(cols), nT+1, 2, 3), complex)
        for j, (n, fm) in enumerate(cols): b[j, n, fm, i] = 1.
        a = wp.apply(b, wv.k, rb, [nT]*3, chunk=20000, path_weight=weight, nalpha_per=nalpha_per, nmin=nmin)
        for j, (n, fm) in enumerate(cols): M[:, :, :, n, fm, i] = a[j]
    if not save: info0 = M
    info = dict(bin=bi, f_hz=float(f), nT=nT, paths=len(wp.paths), Dmax=Dmax, cg_A0=cg, t_rbin_s=t_r, t_s=time.perf_counter()-t0,
                finite=bool(np.isfinite(M).all()))
    if save:
        d.mkdir(parents=True, exist_ok=True); np.save(path, M)
        with open(d/'log.jsonl', 'a') as fh: fh.write(json.dumps(info)+'\n')
    return info if save else (info, info0)


def _worker(args):
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    try:
        return build_bin(*args)
    except Exception as e:
        import traceback
        return dict(bin=args[3], error=traceback.format_exc())


def build(plate, src, rec, workers=4, bins=None):
    from concurrent.futures import ProcessPoolExecutor
    from examples.dsm_assemble import BINS
    bl = list(range(len(BINS))) if bins is None else list(range(*bins))
    bl = bl[::-1]                                  # the expensive high bins first
    t0 = time.time(); errs = []
    with ProcessPoolExecutor(workers) as ex:
        for r in ex.map(_worker, [(plate, src, rec, b) for b in bl]):
            if 'error' in r: errs.append(r); print('ERROR', r['bin'], r['error'][-400:], flush=True)
            elif not r.get('cached'): print(f"bin {r['bin']} {r['f_hz']/1e3:.1f} kHz nT {r['nT']} paths {r['paths']} {r['t_s']:.1f} s", flush=True)
    print(f'done {plate} {src}->{rec} in {time.time()-t0:.0f} s, errors {len(errs)}', flush=True)
    return errs


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'time':
        print(build_bin(a[1], a[2], a[3], int(a[4]), save=False))
    elif a[0] == 'build':
        w = int(a[a.index('--workers')+1]) if '--workers' in a else 4
        bins = tuple(int(x) for x in a[a.index('--bins')+1].split(':')) if '--bins' in a else None
        sys.exit(1 if build(a[1], a[2], a[3], w, bins) else 0)
