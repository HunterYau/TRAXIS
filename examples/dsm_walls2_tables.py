"""Wall matrices v2 (amendment 2, docs/dsm-stage5-amendment2.md): traxis.dsm_walls2.WallPaths2 (rule E1, guards G1 / G2,
order-switch splitting) with the repaired edge reflection of traxis.dsm_edge2 (refined real-kt tables, near-grazing
eigenpairs, direct R in the edge-wave pole zones). Same path selection and time limits as examples.dsm_wall_tables.

  python -m examples.dsm_walls2_tables edge [--workers 8] [--bins a:b]           refined R tables -> outputs/dsm/edge2
  python -m examples.dsm_walls2_tables build <plate> <src> <rec> [--workers 4] [--bins a:b]  -> outputs/dsm/walls2/...

Both are resumable: a bin whose file exists is skipped (files are written atomically: temp name, then rename).
A guard violation (WallGuardError) is an error for that bin: logged, no file written, exit code 1 at the end.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

EDGE2 = Path('outputs/dsm/edge2'); OUT = Path('outputs/dsm/walls2')


def edge_bin(bi):
    from examples.dsm_assemble import BINS
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_edge2 as de2, dsm_method as dmm
    path = EDGE2/f'R_{bi:03d}.npz'
    if path.exists(): return dict(bin=bi, cached=True)
    t = time.perf_counter(); pc = dmm.plate_cells(); tab = de2.tabulate2(pc, BINS[bi], DT0, de.EdgeCell(pc))
    tmp = EDGE2/f'R_{bi:03d}.tmp.npz'; np.savez(tmp, **tab); os.replace(tmp, path)
    return dict(bin=bi, nodes=len(tab['kt']), nan=int((~np.isfinite(tab['R'])).any((1, 2)).sum()), rejected=tab['rejected'],
                power_max=float(np.nanmax(tab['power'])), t_s=time.perf_counter()-t)


def build_bin(plate, src, rec, bi, T=None, save=True, nalpha_per=2., nmin=128, split=True, paths=None):
    """As dsm_wall_tables.build_bin with the v2 classes. Returns info (save) or (info, M, stats) (save=False)."""
    from examples import dsm_wall_tables as wt
    from examples.dsm_assemble import BINS, load_table
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_edge2 as de2, dsm_method as dmm, dsm_walls2 as dw2
    c = wt.CFG[plate]; d = OUT/f'{plate}_{src}_{rec}'; path = d/f'M_{bi:03d}.npy'
    if save and path.exists(): return dict(bin=bi, cached=True)
    t0 = time.perf_counter()
    if T is None: T, _ = load_table()
    pc = dmm.plate_cells(); cell = de.EdgeCell(pc); f = BINS[bi]; wv = dmm.Waves(pc, f, DT0); nT = wt.n_table(T[bi])
    rb = de2.rbin3(bi, pc, cell, wv, DT0, tabdir=str(EDGE2)); cg = wt.cg_A0(pc, f, DT0); ps = wt.part_specs(plate); P = len(ps)

    def w1(D, i, q):
        if i != 1: return 1. if D <= q['D_s'] else 0.
        tau = D/cg
        if tau <= q['tau1']: return 1.
        if tau >= q['tau2']: return 0.
        return math.cos(.5*math.pi*(tau-q['tau1'])/(q['tau2']-q['tau1']))**2

    def weight(D, i): return np.array([w1(D, i, q) for q in ps])

    Dmax = max(max(q['D_s'], cg*q['tau2']) for q in ps)
    wp = dw2.WallPaths2(c['pos'][src], c['pos'][rec], c['L'][0], c['L'][1], Dmax, nT, split_switches=split)
    if paths is not None: wp.paths = [p for p in wp.paths if paths(p)]
    M = np.zeros((P, nT+1, 2, 3, nT+1, 2, 3), complex)
    for i in range(3):
        cols = [(n, fm) for n in range(nT+1) for fm in (0, 1) if not (n == 0 and fm == 1)]
        b = np.zeros((len(cols), nT+1, 2, 3), complex)
        for j, (n, fm) in enumerate(cols): b[j, n, fm, i] = 1.
        a = wp.apply(b, wv.k, rb, [nT]*3, chunk=20000, path_weight=weight, nweights=P, nalpha_per=nalpha_per, nmin=nmin)
        for p in range(P):
            for j, (n, fm) in enumerate(cols): M[p, :, :, :, n, fm, i] = a[p*len(cols)+j]
    if P == 1: M = M[0]
    info = dict(bin=bi, f_hz=float(f), nT=nT, paths=len(wp.paths), Dmax=Dmax, cg_A0=cg, t_s=time.perf_counter()-t0,
                finite=bool(np.isfinite(M).all()), direct_R_failures=rb.direct_bad, **wp.stats)
    if not save: return info, M, wp.stats
    d.mkdir(parents=True, exist_ok=True); tmp = d/f'M_{bi:03d}.tmp.npy'; np.save(tmp, M); os.replace(tmp, path)
    with open(d/'log.jsonl', 'a') as fh: fh.write(json.dumps(info)+'\n')
    return info


def _run(args):
    fn, a = args; os.environ.setdefault('OMP_NUM_THREADS', '1')
    try:
        return fn(*a)
    except Exception:
        import traceback
        return dict(bin=a[-1] if fn is edge_bin else a[3], error=traceback.format_exc())


def _pool(fn, arglist, workers, log):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    bad = 0
    with ProcessPoolExecutor(workers) as ex, open(log, 'a') as fh:
        for fut in as_completed([ex.submit(_run, (fn, a)) for a in arglist]):
            r = fut.result(); fh.write(json.dumps(r)+'\n'); fh.flush()
            if 'error' in r: bad += 1; print('ERROR', r['bin'], r['error'].strip().splitlines()[-1], flush=True)
            else: print('bin', r['bin'], {k: v for k, v in r.items() if k != 'bin'}, flush=True)
    return bad


if __name__ == '__main__':
    from examples.dsm_assemble import BINS
    a = sys.argv[1:]; workers = int(a[a.index('--workers')+1]) if '--workers' in a else 4
    bl = list(range(len(BINS)))
    if '--bins' in a: lo, hi = map(int, a[a.index('--bins')+1].split(':')); bl = list(range(lo, hi))
    t = time.time()
    if a[0] == 'edge':
        EDGE2.mkdir(parents=True, exist_ok=True); bad = _pool(edge_bin, [(b,) for b in bl], workers, EDGE2/'log.jsonl')
    elif a[0] == 'build':
        plate, src, rec = a[1:4]; (OUT/f'{plate}_{src}_{rec}').mkdir(parents=True, exist_ok=True)
        bad = _pool(build_bin, [(plate, src, rec, b) for b in sorted(bl, reverse=True)], workers, OUT/f'{plate}_{src}_{rec}'/'run.jsonl')
    print(f'done in {time.time()-t:.0f} s, errors {bad}'); sys.exit(1 if bad else 0)
