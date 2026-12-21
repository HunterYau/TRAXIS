"""Wall matrices v3 (amendment 3, docs/dsm-stage5-amendment3.md): traxis.dsm_walls3.WallPaths3 (ray corner paths) with the
repaired edge reflection of traxis.dsm_edge2. Separate, versioned outputs: nothing from earlier corner methods is reused.

  python -m examples.dsm_walls3_tables edge [--workers 8] [--bins a:b]                  -> outputs/dsm/edge3/R_<bin>.npz
  python -m examples.dsm_walls3_tables build <plate> <src> <rec> [--workers 4] [--bins a:b]  -> outputs/dsm/walls3/...

Every file stores its method version (and, for wall matrices, the build parameters). A file is reused only when they
match exactly; otherwise it is recomputed (logged). Loaders (rbin, load_M) raise on a mismatch. Files are written
atomically (temp name, then rename), so both commands are resumable. A guard violation (WallGuardError) is an error for
that bin: logged, no file written, exit code 1 at the end.
"""
import json
import math
import os
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

EDGE3 = Path('outputs/dsm/edge3'); OUT = Path('outputs/dsm/walls3')
EDGE_VERSION = 'edge3: dsm_edge2.tabulate2 (120 Cheb + 2 x 30 geometric nodes / segment), EdgeReflection2, nodes with power balance > 1e-3 rejected'
PARAMS = dict(nalpha_per=2., nmin=128, split=True, taper=0., correction=True)


def _rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except Exception:
        return 0


def edge_bin(bi):
    from examples.dsm_assemble import BINS
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_edge2 as de2, dsm_method as dmm
    path = EDGE3/f'R_{bi:03d}.npz'
    if path.exists():
        if str(np.load(path)['version']) == EDGE_VERSION: return dict(bin=bi, cached=True)
        print(f'bin {bi}: edge table version mismatch, recomputing', flush=True)
    t = time.perf_counter(); pc = dmm.plate_cells(); tab = de2.tabulate2(pc, BINS[bi], DT0, de.EdgeCell(pc))
    EDGE3.mkdir(parents=True, exist_ok=True); tmp = EDGE3/f'R_{bi:03d}.tmp.npz'; np.savez(tmp, version=EDGE_VERSION, **tab); os.replace(tmp, path)
    return dict(bin=bi, nodes=len(tab['kt']), nan=int((~np.isfinite(tab['R'])).any((1, 2)).sum()), rejected=tab['rejected'],
                power_max=float(np.nanmax(tab['power'])), t_s=time.perf_counter()-t)


def rbin(bi, pc, cell, wv, dt):
    """RBin2 of bin bi from the version-checked edge3 table."""
    from traxis import dsm_edge as de, dsm_edge2 as de2
    tab = dict(np.load(EDGE3/f'R_{bi:03d}.npz'))
    if str(tab.pop('version')) != EDGE_VERSION: raise RuntimeError(f'edge table {bi}: wrong version')
    tab.pop('rejected', None)
    rb = de2.RBin2(tab, de.tabulate_imag(pc, wv.f, dt, cell), cell, wv, dt); rb.set_poles(de.edge_poles(cell, wv, dt)); return rb


def tag(params):
    from traxis import dsm_walls3 as dw3
    return json.dumps(dict(version=dw3.VERSION, edge=EDGE_VERSION, **params), sort_keys=True)


def load_M(plate, src, rec, bi, params=None, variant='main'):
    """variant 'main': the v3 method; 'main+corr': plus the R(alpha) - R(ray) integral of type-preserving corner chains."""
    M, Mc = load_parts(plate, src, rec, bi, params)
    return M if variant == 'main' else M+Mc


def load_parts(plate, src, rec, bi, params=None):
    """(M, M_corr) of one saved bin, tag (method version + parameters) and finiteness checked."""
    p = OUT/f'{plate}_{src}_{rec}'/f'M_{bi:03d}.npz'; z = np.load(p)
    if str(z['tag']) != tag(params or PARAMS): raise RuntimeError(f'{p}: method version / parameters differ from the current method')
    M, Mc = z['M'], z['M_corr']
    if not (np.isfinite(M).all() and np.isfinite(Mc).all()): raise ArithmeticError(f'{p}: non-finite')
    return M, Mc


def wall_loader(variant='main'):
    """For examples.dsm_assemble_walls.assemble_walls(wall_loader=...): all bins, version-checked."""
    from examples.dsm_assemble import BINS
    return lambda plate, src, rec: [load_M(plate, src, rec, b, variant=variant) for b in range(len(BINS))]


def build_bin(plate, src, rec, bi, T=None, save=True, paths=None, ctx=None, **over):
    """Wall matrix of one bin with WallPaths3. Returns info (save) or (info, M, wp) (save=False). paths: filter on paths.
    over: overrides of PARAMS (nalpha_per, nmin, split, taper, correction). ctx: cached per-bin objects (pc, cell, wv, rb)."""
    from examples import dsm_wall_tables as wt
    from examples.dsm_assemble import BINS, load_table
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_method as dmm, dsm_walls3 as dw3
    prm = dict(PARAMS, **{k: v for k, v in over.items() if k != 'corner_parts'})
    if 'corner_parts' in over and save: raise ValueError('corner_parts is a diagnostic option (save=False only)')
    if paths is not None and save: raise ValueError('a path filter gives a partial matrix: save=False only (Codex review)')
    c = wt.CFG[plate]; d = OUT/f'{plate}_{src}_{rec}'; path = d/f'M_{bi:03d}.npz'
    if save and path.exists():
        z = np.load(path)
        if str(z['tag']) == tag(prm) and np.isfinite(z['M']).all() and np.isfinite(z['M_corr']).all(): return dict(bin=bi, cached=True)
        print(f'bin {bi}: wall matrix version / parameters differ, recomputing', flush=True)
    t0 = time.perf_counter(); r0 = _rss(); tracemalloc.start()
    if T is None: T, _ = load_table()
    f = BINS[bi]
    if ctx is None or ctx.get('bin') != bi:
        pc = dmm.plate_cells(); cell = de.EdgeCell(pc); wv = dmm.Waves(pc, f, DT0); rb = rbin(bi, pc, cell, wv, DT0)
        if ctx is not None: ctx.update(bin=bi, pc=pc, cell=cell, wv=wv, rb=rb)
    else:
        pc, cell, wv, rb = ctx['pc'], ctx['cell'], ctx['wv'], ctx['rb']
    nT = wt.n_table(T[bi]); cg = wt.cg_A0(pc, f, DT0); ps = wt.part_specs(plate); P = len(ps)

    def w1(D, i, q):
        if i != 1: return 1. if D <= q['D_s'] else 0.
        tau = D/cg
        if tau <= q['tau1']: return 1.
        if tau >= q['tau2']: return 0.
        return math.cos(.5*math.pi*(tau-q['tau1'])/(q['tau2']-q['tau1']))**2

    def weight(D, i): return np.array([w1(D, i, q) for q in ps])

    Dmax = max(max(q['D_s'], cg*q['tau2']) for q in ps)
    wp = dw3.WallPaths3(c['pos'][src], c['pos'][rec], c['L'][0], c['L'][1], Dmax, nT, split_switches=prm['split'],
                        taper=prm['taper'], correction=prm['correction'], corner_parts=over.get('corner_parts', ('ray', 'conv')))
    if paths is not None: wp.paths = [p for p in wp.paths if paths(p)]
    M = np.zeros((P, nT+1, 2, 3, nT+1, 2, 3), complex); Mc = np.zeros_like(M)
    for i in range(3):
        cols = [(n, fm) for n in range(nT+1) for fm in (0, 1) if not (n == 0 and fm == 1)]
        b = np.zeros((len(cols), nT+1, 2, 3), complex)
        for j, (n, fm) in enumerate(cols): b[j, n, fm, i] = 1.
        a = wp.apply(b, wv.k, rb, [nT]*3, chunk=20000, path_weight=weight, nweights=P, nalpha_per=prm['nalpha_per'], nmin=prm['nmin'])
        for p in range(P):
            for j, (n, fm) in enumerate(cols): M[p, :, :, :, n, fm, i] = a[p*len(cols)+j]; Mc[p, :, :, :, n, fm, i] = wp.last_corr[p*len(cols)+j]
    if P == 1: M, Mc = M[0], Mc[0]
    _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    info = dict(bin=bi, f_hz=float(f), nT=nT, paths=len(wp.paths), corner_paths=sum(1 for p in wp.paths if p[1] and p[2]), Dmax=Dmax,
                t_s=time.perf_counter()-t0, peak_alloc_MB=peak/1e6, rss_MB=_rss()/1e6, rss_start_MB=r0/1e6,
                finite=bool(np.isfinite(M).all()), direct_R_failures=rb.direct_bad, **wp.stats)
    info['finite'] = info['finite'] and bool(np.isfinite(Mc).all())
    if not info['finite']: raise ArithmeticError(f'bin {bi}: non-finite wall matrix (not saved)')
    if not save: return info, (M, Mc) if prm['correction'] else M, wp
    d.mkdir(parents=True, exist_ok=True); tmp = d/f'M_{bi:03d}.tmp.npz'; np.savez(tmp, M=M, M_corr=Mc, tag=tag(prm)); os.replace(tmp, path)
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
    if '--bins' in a:
        s = a[a.index('--bins')+1]
        bl = [int(x) for x in s.split(',')] if ',' in s else list(range(*map(int, s.split(':'))))
    t = time.time()
    if a[0] == 'edge':
        EDGE3.mkdir(parents=True, exist_ok=True); bad = _pool(edge_bin, [(b,) for b in bl], workers, EDGE3/'log.jsonl')
    elif a[0] == 'build':
        plate, src, rec = a[1:4]; (OUT/f'{plate}_{src}_{rec}').mkdir(parents=True, exist_ok=True)
        bad = _pool(build_bin, [(plate, src, rec, b) for b in sorted(bl, reverse=True)], workers, OUT/f'{plate}_{src}_{rec}'/'run.jsonl')
    print(f'done in {time.time()-t:.0f} s, errors {bad}'); sys.exit(1 if bad else 0)
