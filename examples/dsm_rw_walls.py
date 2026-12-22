"""Stage 6 ray walls, Part 2: wall operators for recess B on the 500 mm plate, on any bin grid (keyed by frequency).

Per frequency f and pair (src, rec) of recess sites, three parts are built and cached separately (task rule):
  'one'   straight edges: one-axis image paths, existing method (dsm_walls2 spectral integral with legs, guards G1 / G2,
          repaired edge3-type reflection tables at f);
  'cray'  type-keeping corner chains: exact image solution (Graf) x product of edge reflections at the ray (dsm_walls3);
  'cconv' converting (S0 <-> SH0) corner chains: modal pencil (traxis.dsm_pencil), fully propagating chains only.
Each part is (nT+1, 2, 3, nT+1, 2, 3) [m, fm, tj, n, fn, i] with the path selection of CFG (S0 / SH0 initial types: all
image paths with D <= D_s; A0: smooth weight w(tau), tau = D / c_g,A0(f)).

  python -m examples.dsm_rw_walls edge  <grid> [--workers 6]          edge tables at the grid's frequencies
  python -m examples.dsm_rw_walls build <grid> <src> <rec> [--workers 6] [--bins a:b]
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

VERSION = 'rw-walls-1'
OUT = Path('outputs/dsm/rw_walls'); EDGE = Path('outputs/dsm/rw_edge')
L = (.500, .500); POS = {'A': (.180, .300), 'B': (.300, .150)}
CFG = dict(D_s=2.20, tau1=404e-6, tau2=464e-6)            # single part (see the Part 2 registration)


def grid_freqs(grid):
    """'g900': the 404 bins of 900 us; 'g1800': 900 us bins + mid-bins, 21.1 .. 470 kHz."""
    from examples.dsm_assemble import BINS
    if grid == 'g900': return np.asarray(BINS, float)
    if grid == 'g1800':
        mid = (19+np.arange(len(BINS))+.5)/900e-6; return np.sort(np.r_[BINS, mid[mid <= BINS[-1]]])
    raise ValueError(grid)


def fkey(f): return f'{f:.3f}'


# ------------------------------------------------------------------------------------------------------------ edge tables
EDGE_VERSION = 'rw-edge: dsm_edge2.tabulate2 defaults (as edge3), keyed by frequency'


def edge_f(f):
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_edge2 as de2, dsm_method as dmm
    p = EDGE/f'R_{fkey(f)}.npz'
    if p.exists() and str(np.load(p)['version']) == EDGE_VERSION: return dict(f=f, cached=True)
    t = time.perf_counter(); pc = dmm.plate_cells(); tab = de2.tabulate2(pc, f, DT0, de.EdgeCell(pc))
    EDGE.mkdir(parents=True, exist_ok=True); tmp = EDGE/f'R_{fkey(f)}.tmp.npz'; np.savez(tmp, version=EDGE_VERSION, **tab); os.replace(tmp, p)
    return dict(f=f, nodes=len(tab['kt']), rejected=tab['rejected'], power_max=float(np.nanmax(tab['power'])), t_s=time.perf_counter()-t)


def rbin_f(f, pc, cell, wv, dt):
    from traxis import dsm_edge as de, dsm_edge2 as de2
    tab = dict(np.load(EDGE/f'R_{fkey(f)}.npz'))
    if str(tab.pop('version')) != EDGE_VERSION: raise RuntimeError(f'edge table {f}: wrong version')
    tab.pop('rejected', None)
    rb = de2.RBin2(tab, de.tabulate_imag(pc, f, dt, cell), cell, wv, dt); rb.set_poles(de.edge_poles(cell, wv, dt)); return rb


# ------------------------------------------------------------------------------------------------------------ table at f
_TT = {}


def table_at(f):
    """Recess table D40_d2 (top convention) at frequency f: the 900 us table or a mid-bin table holding f."""
    from examples import dsm_assemble as da
    if 'g900' not in _TT: _TT['g900'] = (np.asarray(da.BINS, float), da.load_table()[0])
    for key, (fr, T) in list(_TT.items()):
        j = np.flatnonzero(np.abs(fr-f) < 1e-3)
        if len(j): return T[j[0]]
    from examples import dsm_grid1800 as g
    for lab in g.MID_LABELS:
        if lab in _TT: continue
        fr, T = g.table_mid_label(lab); _TT[lab] = (fr, T)
        j = np.flatnonzero(np.abs(fr-f) < 1e-3)
        if len(j): return T[j[0]]
    raise KeyError(f'no recess table at {f} Hz')


# ------------------------------------------------------------------------------------------------------------ build
def tag():
    from traxis import dsm_pencil as pen, dsm_walls3 as dw3
    return json.dumps(dict(version=VERSION, walls3=dw3.VERSION, pencil=pen.VERSION, edge=EDGE_VERSION, cfg=CFG, nalpha_per=2., nmin=128,
                           pencil_nmin=5000), sort_keys=True)


def path_of(grid, src, rec, f, label=''): return OUT/grid/f'{src}_{rec}{label}'/f'M_{fkey(f)}.npz'


def pos_label(pos):
    """Cache label of a position override (negative control); '' for the true positions."""
    if not pos: return ''
    return '_'+'_'.join(f'{k}{v[0]*1e3:g}x{v[1]*1e3:g}' for k, v in sorted(pos.items()))


def load_parts(grid, src, rec, f, label=''):
    p = path_of(grid, src, rec, f, label); z = np.load(p)
    if str(z['tag']) != tag(): raise RuntimeError(f'{p}: tag differs from the current method')
    out = {k: z[k] for k in ('one', 'cray', 'cconv')}
    for k, v in out.items():
        if not np.isfinite(v).all(): raise ArithmeticError(f'{p}: non-finite part {k}')
    return out


def build_f(grid, src, rec, f, save=True, pos=None):
    """The three parts at frequency f. pos: override of the site positions (negative control). Returns info."""
    from examples import dsm_wall_tables as wt
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_method as dmm, dsm_pencil as pen, dsm_walls as dw, dsm_walls3 as dw3
    P = dict(POS, **(pos or {})); lab = pos_label(pos); p = path_of(grid, src, rec, f, lab)
    if save and p.exists():
        try:
            load_parts(grid, src, rec, f, lab); return dict(f=f, cached=True)
        except (RuntimeError, ArithmeticError, KeyError):
            print(f'{f}: cached parts invalid, recomputing', flush=True)
    t0 = time.perf_counter(); pc = dmm.plate_cells(); cell = de.EdgeCell(pc); wv = dmm.Waves(pc, f, DT0); rb = rbin_f(f, pc, cell, wv, DT0)
    T = table_at(f); nT = wt.n_table(T); cg = wt.cg_A0(pc, f, DT0); k = np.real(wv.k)

    def weight(D, i):
        if i != 1: return 1. if D <= CFG['D_s'] else 0.
        tau = D/cg
        if tau <= CFG['tau1']: return 1.
        if tau >= CFG['tau2']: return 0.
        return math.cos(.5*math.pi*(tau-CFG['tau1'])/(CFG['tau2']-CFG['tau1']))**2

    Dmax = max(CFG['D_s'], cg*CFG['tau2'])
    wp = dw3.WallPaths3(P[src], P[rec], L[0], L[1], Dmax, nT, split_switches=True, taper=0., correction=False, corner_parts=('ray',))
    one = [q for q in wp.paths if not (q[1] and q[2])]; cor = [q for q in wp.paths if q[1] and q[2]]
    shape = (nT+1, 2, 3, nT+1, 2, 3); parts = {k_: np.zeros(shape, complex) for k_ in ('one', 'cray', 'cconv')}; tim = {}
    cols = [(n, fm) for n in range(nT+1) for fm in (0, 1) if not (n == 0 and fm == 1)]
    for lab, paths in (('one', one), ('cray', cor)):
        t = time.perf_counter()
        for i in range(3):
            b = np.zeros((len(cols), nT+1, 2, 3), complex)
            for j, (n, fm) in enumerate(cols): b[j, n, fm, i] = 1.
            a = wp.apply(b, wv.k, rb, [nT]*3, paths=paths, chunk=20000, path_weight=weight, nweights=1, nalpha_per=2., nmin=128)
            for j, (n, fm) in enumerate(cols): parts[lab][:, :, :, n, fm, i] = a[j]
        tim[lab] = time.perf_counter()-t
    # converting corner chains: pencil (S0 / SH0 initial types; A0 never converts)
    t = time.perf_counter(); nconv = 0; ndiag = []; npaths = 0; Cacc = {}; near_mag = 0.; all_mag = 0.
    for D, xw, yw, gap in cor:
        for i in (0, 2):
            w = weight(D, i)
            if w == 0: continue
            npaths += 1; al = pen.grid(wp, xw, yw, k, nmin=5000)
            for ch in pen.chains(wp, xw, yw, k, rb, i, al):
                if not ch['conv']: continue
                C, info = pen.pencil_exp(ch, nT); nconv += 1; ndiag.append(info['min_end_distance_widths'])
                Cacc[(i, ch['tj'])] = Cacc.get((i, ch['tj']), 0.)+w*C
                mg = float(np.abs(C[nT-2:nT+3, nT-2:nT+3]).max()); all_mag += mg
                if info['min_end_distance_widths'] < 2: near_mag += mg
    for (i, tj), C in Cacc.items(): parts['cconv'][:, :, tj, :, :, i] += pen.pencil_basis(C, i, tj, nT)
    tim['cconv'] = time.perf_counter()-t
    for k_ in parts:
        for tj in range(3): parts[k_][nT+1:, :, tj] = 0.
    info = dict(f=float(f), nT=nT, paths_one=len(one), paths_corner=len(cor), conv_runs=nconv, conv_path_types=npaths,
                near_nonswitch_end=int(sum(1 for d in ndiag if d < 2)),
                near_end_fraction_low_orders=near_mag/max(all_mag, 1e-300), t_s=time.perf_counter()-t0, t_parts=tim,
                e1_dropped=wp.stats.get('e1_dropped'), g1_max=wp.stats.get('g1_max'), g2_max=wp.stats.get('g2_max'),
                finite=bool(all(np.isfinite(v).all() for v in parts.values())))
    if not info['finite']: raise ArithmeticError(f'{f}: non-finite wall part (not saved)')
    if not save: return info, parts
    p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix('.tmp.npz'); np.savez(tmp, tag=tag(), **parts); os.replace(tmp, p)
    with open(p.parent/'log.jsonl', 'a') as fh: fh.write(json.dumps(info)+'\n')
    return info


def _run(args):
    fn, a = args
    try: return fn(*a)
    except Exception as e: return dict(args=[str(x) for x in a], error=f'{type(e).__name__}: {e}')


def pool(fn, arglist, workers, label):
    import multiprocessing as mp
    os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
    t0 = time.time(); bad = 0
    with mp.get_context('spawn').Pool(workers) as P:
        for k, r in enumerate(P.imap_unordered(_run, [(fn, a) for a in arglist])):
            if 'error' in r: bad += 1
            print(f'{label} {k+1}/{len(arglist)} {time.time()-t0:.0f} s: {json.dumps(r, default=str)[:300]}', flush=True)
    return bad


if __name__ == '__main__':
    args = sys.argv[1:]; w = int(args[args.index('--workers')+1]) if '--workers' in args else 6
    fr = grid_freqs(args[1])
    if '--bins' in args:
        a, b = args[args.index('--bins')+1].split(':'); fr = fr[int(a):int(b)]
    if args[0] == 'edge': sys.exit(1 if pool(edge_f, [(f,) for f in fr], w, 'edge') else 0)
    pos = None
    if '--shiftB' in args:
        dx = float(args[args.index('--shiftB')+1])*1e-3; pos = {'B': (POS['B'][0]+dx, POS['B'][1])}
    if args[0] == 'build': sys.exit(1 if pool(build_f, [(args[1], args[2], args[3], f, True, pos) for f in fr], w, 'build') else 0)
