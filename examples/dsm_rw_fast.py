"""Part B: fast first-bounce wall term of frozen e (registration caf2867). NEW module; dsm_rw_walls / dsm_rw_e unchanged.

a = w * M (w * b) for coefficient columns b at one frequency (frozen e masks: margin 4, roll-off 3), with
  F1  pencil_exp_fast (same equations, vectorised, converged roots leave the Newton loop)
  F2  masked orders only: wall paths to N_max = the largest masked order; pencil pairs |mu| <= N_out, |nu| <= N_in
  F3  actual coefficient columns (the transmitters' w b0) instead of the operator M
  F4  position-independent setup once per frequency (cells, edge reflection model, waves, table)
Levels 'F1' and 'F2' build the masked operator M' (dense columns) for the exactness check; 'F3' applies to columns.

  python -m examples.dsm_rw_fast screen            representative bins: rel diff vs the cached M' and timings per level
  python -m examples.dsm_rw_fast full [workers]    all 807 bins at F3 (P1, P2 + 6 timing columns), cached per bin
  python -m examples.dsm_rw_fast accept            acceptance vs frozen e on P1 and the P2 regression, timings
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_rw_e as re, dsm_rw_walls as rw

VERSION = 'rw-fast-1+F5a'
GRID = 'g1800'; FR = re.FROZEN
OUT = Path('outputs/dsm/rw_fast')/GRID/'B_B'
REP_KHZ = [30, 100, 175, 240, 320, 400, 465]
_GLOBAL = {}; _SETUP = {}


def _mods():
    from examples import dsm_wall_tables as wt
    from examples.dsm_stage1 import DT0
    from traxis import dsm_edge as de, dsm_method as dmm, dsm_pencil as pen, dsm_walls3 as dw3
    return wt, DT0, de, dmm, pen, dw3


def setup_f(f, reuse=True):
    """Position-independent inputs at f (F4: kept per frequency when reuse). Returns (S, seconds spent now)."""
    wt, DT0, de, dmm, pen, dw3 = _mods(); key = rw.fkey(f)
    if reuse and key in _SETUP: return _SETUP[key], 0.
    t = time.perf_counter()
    if reuse and 'pc' in _GLOBAL: pc, cell = _GLOBAL['pc'], _GLOBAL['cell']
    else:
        pc = dmm.plate_cells(); cell = de.EdgeCell(pc)
        if reuse: _GLOBAL.update(pc=pc, cell=cell)
    wv = dmm.Waves(pc, f, DT0); rb = rw.rbin_f(f, pc, cell, wv, DT0)
    T = rw.table_at(f); S = dict(wv=wv, rb=rb, nT=int(wt.n_table(T)), cg=float(wt.cg_A0(pc, f, DT0)), k=np.real(wv.k))
    if reuse: _SETUP[key] = S
    return S, time.perf_counter()-t


def _weight(cg):
    def weight(D, i):
        if i != 1: return 1. if D <= rw.CFG['D_s'] else 0.
        tau = D/cg
        if tau <= rw.CFG['tau1']: return 1.
        if tau >= rw.CFG['tau2']: return 0.
        return math.cos(.5*math.pi*(tau-rw.CFG['tau1'])/(rw.CFG['tau2']-rw.CFG['tau1']))**2
    return weight


def masks(k_mask, nT):
    w = re.mask_weights(k_mask, nT, FR['margin'], FR['roll'])                 # (3, nT+1)
    Nt = [int(np.flatnonzero(w[t] > 0).max()) for t in range(3)]
    return w, Nt


def first_bounce(f, b=None, *, level='F3', k_mask=None, src='B', rec='B', pos=None, reuse=True, zone_direct=True, nmin_chain=5000):
    """level F1 / F2: returns (M' (nT+1, 2, 3, nT+1, 2, 3), info); F3: a = w M (w b) for b (ncols, >= nT+1, 2, 3).
    zone_direct False (F5a): no direct edge solves in the RBin2 pole zones (real kt in (k_SH0, 1.3 k_SH0] is reached only by A0
    waves here; A0 does not couple to S0 / SH0 and its R11 from the table differs by <= 1.3e-6). nmin_chain (F5b): angles of the
    converting-corner chain grid (frozen: 5000)."""
    wt, DT0, de, dmm, pen, dw3 = _mods(); tim = {}
    S, tim['setup'] = setup_f(f, reuse); nT, k, wv, rb, cg = S['nT'], S['k'], S['wv'], S['rb'], S['cg']
    if not zone_direct:
        import copy
        rb = copy.copy(rb); rb.zones = []
    w, Nt = masks(S['k'] if k_mask is None else k_mask, nT); Nmax = max(Nt)
    Nb = nT if level == 'F1' else Nmax
    P = dict(rw.POS, **(pos or {})); weight = _weight(cg); Dmax = max(rw.CFG['D_s'], cg*rw.CFG['tau2'])
    t = time.perf_counter()
    wp = dw3.WallPaths3(P[src], P[rec], rw.L[0], rw.L[1], Dmax, Nb, split_switches=True, taper=0., correction=False, corner_parts=('ray',))
    one = [q for q in wp.paths if not (q[1] and q[2])]; cor = [q for q in wp.paths if q[1] and q[2]]; tim['paths'] = time.perf_counter()-t
    kw = dict(chunk=20000, path_weight=weight, nweights=1, nalpha_per=2., nmin=128)
    dense = level in ('F1', 'F2')
    if dense:
        Mp = np.zeros((nT+1, 2, 3, nT+1, 2, 3), complex)
        for lab, paths in (('one', one), ('cray', cor)):
            t = time.perf_counter()
            for i in range(3):
                Ni = nT if level == 'F1' else Nt[i]
                cols = [(n, fm) for n in range(Ni+1) for fm in (0, 1) if not (n == 0 and fm == 1)]
                bb = np.zeros((len(cols), Nb+1, 2, 3), complex)
                for j, (n, fm) in enumerate(cols): bb[j, n, fm, i] = 1.
                a = wp.apply(bb, wv.k, rb, [Nb]*3, paths=paths, **kw)
                for j, (n, fm) in enumerate(cols): Mp[:Nb+1, :, :, n, fm, i] += a[j]
            tim[lab] = time.perf_counter()-t
    else:
        bw = np.asarray(b)[:, :nT+1]*w.T[None, :, None, :]; bw = bw[:, :Nb+1]
        a_out = np.zeros((len(bw), nT+1, 2, 3), complex)
        for lab, paths in (('one', one), ('cray', cor)):
            t = time.perf_counter(); a_out[:, :Nb+1] += wp.apply(bw, wv.k, rb, [Nb]*3, paths=paths, **kw); tim[lab] = time.perf_counter()-t
    t = time.perf_counter(); Cacc = {}; tch = tpen = 0.; nch = 0
    for D, xw, yw, gap in cor:
        for i in (0, 2):
            wgt = weight(D, i)
            if wgt == 0: continue
            t1 = time.perf_counter(); chs = pen.chains(wp, xw, yw, k, rb, i, pen.grid(wp, xw, yw, k, nmin=nmin_chain)); tch += time.perf_counter()-t1
            t1 = time.perf_counter()
            for ch in chs:
                if not ch['conv']: continue
                if level == 'F1': C = pen.pencil_exp_fast(ch, nT)[0]
                else: C = pen.pencil_exp_fast(ch, Nmax, mu_max=Nt[ch['tj']], nu_max=Nt[i])[0]
                Cacc[(i, ch['tj'])] = Cacc.get((i, ch['tj']), 0.)+wgt*C; nch += 1
            tpen += time.perf_counter()-t1
    for (i, tj), C in Cacc.items():
        B = pen.pencil_basis(C, i, tj, Nb)
        if dense: Mp[:Nb+1, :, tj, :Nb+1, :, i] += B
        else: a_out[:, :Nb+1, :, tj] += np.einsum('mfnc,jnc->jmf', B, bw[:, :, :, i])
    tim['cconv'] = time.perf_counter()-t; tim['chains'] = tch; tim['pencil'] = tpen
    info = dict(f=float(f), nT=nT, Nt=Nt, level=level, conv_runs=nch, t=tim, g1_max=wp.stats.get('g1_max'), g2_max=wp.stats.get('g2_max'))
    wo = w.T[:, None, :]
    if dense:
        Mp = Mp*wo[:, :, :, None, None, None]*wo[None, None, None, :, :, :]
        if not np.isfinite(Mp).all(): raise ArithmeticError(f'{f}: non-finite')
        return Mp, info
    a_out = a_out*wo[None]
    if not np.isfinite(a_out).all(): raise ArithmeticError(f'{f}: non-finite')
    return a_out, info


# ------------------------------------------------------------------------------------------------------------ screening
def _b0(tx):
    from examples import dsm_assemble as da, dsm_rw_assemble as ra
    inp = ra.inputs(GRID, tx); return inp, da.scatter(inp['T'], inp['inc'].sum(1)[:, None])[:, 0]


def screen():
    t0 = time.time(); inp, b0 = _b0('P1'); F = inp['f']; km = re.kmap_of(inp); rng = np.random.default_rng(1)
    bins = [int(np.argmin(np.abs(F-x*1e3))) for x in REP_KHZ]; res = []
    for j in bins:
        f = F[j]; ws = re.WallSet([f]); Mc = ws.loader(km, FR['margin'], FR['roll'])(GRID, 'B', 'B', f)['sum']; nT = Mc.shape[0]-1
        bj = b0[j][None, :nT+1]; a_ref = np.einsum('mfinge,jnge->jmfi', Mc, bj); kk = km[rw.fkey(f)]
        kdiff = float(np.abs(kk-setup_f(f)[0]['k']).max()/np.abs(kk).max())
        row = dict(f=float(f), nT=nT, k_mask_vs_waves=kdiff)
        for lev in ('F1', 'F2'):
            _SETUP.clear(); _GLOBAL.clear(); t = time.perf_counter(); Mp, info = first_bounce(f, level=lev, k_mask=kk, reuse=False); tt = time.perf_counter()-t
            a = np.einsum('mfinge,jnge->jmfi', Mp, bj)
            row[lev] = dict(rel_a=float(np.linalg.norm(a-a_ref)/np.linalg.norm(a_ref)), rel_M=float(np.abs(Mp-Mc).max()/np.abs(Mc).max()),
                            t_total=tt, t=info['t'], Nt=info['Nt'])
        cols = np.concatenate([bj, (rng.standard_normal((7,)+bj.shape[1:])+1j*rng.standard_normal((7,)+bj.shape[1:]))*np.abs(bj).max()])
        for lev, reuse in (('F3', False), ('F4', True)):
            if not reuse: _SETUP.clear(); _GLOBAL.clear()
            else: setup_f(f)                                                   # F4: setup already held for this frequency
            t = time.perf_counter(); a, info = first_bounce(f, cols, level='F3', k_mask=kk, reuse=reuse); tt = time.perf_counter()-t
            row[lev] = dict(rel_a=float(np.linalg.norm(a[:1]-a_ref)/np.linalg.norm(a_ref)), t_total=tt, t=info['t'], ncols=len(cols))
        res.append(row)
        print(json.dumps(dict(f_kHz=round(f/1e3, 2), nT=nT, Nt=row['F2']['Nt'], kdiff=f'{kdiff:.1e}',
                              **{lev: dict(rel=f"{row[lev]['rel_a']:.1e}", s=round(row[lev]['t_total'], 1)) for lev in ('F1', 'F2', 'F3', 'F4')})), flush=True)
    from examples import dsm_rw_assemble as ra
    slow = {}
    for line in open(rw.path_of(GRID, 'B', 'B', F[0]).parent/'log.jsonl'):
        x = json.loads(line)
        if 't_s' in x: slow[rw.fkey(x['f'])] = x['t_s']
    for r in res: r['slow_build_s'] = slow.get(rw.fkey(r['f']))
    ra.jdump('partB_screen.json', dict(test='Part B screening (registration caf2867)', version=VERSION, rows=res, t_s=time.time()-t0))
    return res


def screen5(variants=(('F5a', dict(zone_direct=False)), ('F5a+b2500', dict(zone_direct=False, nmin_chain=2500)),
                       ('F5a+b1250', dict(zone_direct=False, nmin_chain=1250)))):
    """Approximate changes on the representative bins (F3 + F4 base): rel vs the cached M' b0 and timings."""
    from examples import dsm_rw_assemble as ra
    t0 = time.time(); inp, b0 = _b0('P1'); F = inp['f']; km = re.kmap_of(inp); rng = np.random.default_rng(1)
    bins = [int(np.argmin(np.abs(F-x*1e3))) for x in REP_KHZ]; res = []
    for j in bins:
        f = F[j]; ws = re.WallSet([f]); Mc = ws.loader(km, FR['margin'], FR['roll'])(GRID, 'B', 'B', f)['sum']; nT = Mc.shape[0]-1
        bj = b0[j][None, :nT+1]; a_ref = np.einsum('mfinge,jnge->jmfi', Mc, bj); kk = km[rw.fkey(f)]
        cols = np.concatenate([bj, (rng.standard_normal((7,)+bj.shape[1:])+1j*rng.standard_normal((7,)+bj.shape[1:]))*np.abs(bj).max()])
        setup_f(f); row = dict(f=float(f), nT=nT)
        for lab, opt in (('F4', {}),)+tuple(variants):
            t = time.perf_counter(); a, info = first_bounce(f, cols, level='F3', k_mask=kk, reuse=True, **opt); tt = time.perf_counter()-t
            row[lab] = dict(rel_a=float(np.linalg.norm(a[:1]-a_ref)/np.linalg.norm(a_ref)), t_total=tt, t=info['t'])
        _SETUP.clear(); res.append(row)
        print(json.dumps(dict(f_kHz=round(f/1e3, 2), **{l: dict(rel=f"{v['rel_a']:.1e}", s=round(v['t_total'], 1)) for l, v in row.items() if isinstance(v, dict)})), flush=True)
    ra.jdump('partB_screen5.json', dict(test='Part B screening, approximate changes (registration caf2867)', version=VERSION, rows=res, t_s=time.time()-t0))
    return res


# ------------------------------------------------------------------------------------------------------------ full run
def _worker(args):
    f, cols, kk = args
    p = OUT/f'{rw.fkey(f)}.npz'
    if p.exists():
        z = np.load(p)
        if str(z['version']) == VERSION: return dict(f=f, cached=True)
    try:
        a, info = first_bounce(f, cols, level='F3', k_mask=kk, reuse=True, zone_direct=False)     # F1-F4 + F5a
    except Exception as e:
        return dict(f=f, error=f'{type(e).__name__}: {e}')
    finally:
        _SETUP.pop(rw.fkey(f), None)        # one bin per worker call: the per-frequency setup is timed, not kept (memory)
    p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix('.tmp.npz'); np.savez(tmp, version=VERSION, a=a, info=json.dumps(info))
    os.replace(tmp, p); return info


def full(workers=5):
    import multiprocessing as mp
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
    t0 = time.time(); i1, b1 = _b0('P1'); i2, b2 = _b0('P2'); F = i1['f']; km = re.kmap_of(i1); rng = np.random.default_rng(2)
    if np.abs(i2['f']-F).max() > 1e-3: raise RuntimeError('P1 / P2 grids differ')
    args = []
    for j, f in enumerate(F):
        c = np.stack([b1[j], b2[j]]); r = (rng.standard_normal((6,)+c.shape[1:])+1j*rng.standard_normal((6,)+c.shape[1:]))*np.abs(c).max()
        args.append((float(f), np.concatenate([c, r]), km[rw.fkey(f)]))
    args.sort(key=lambda x: -x[0])                                              # long bins first
    bad = 0
    with mp.get_context('spawn').Pool(workers) as P:
        for n, r in enumerate(P.imap_unordered(_worker, args)):
            if 'error' in r: bad += 1; print('ERROR', r, flush=True)
            if n % 20 == 0 or n == len(args)-1: print(f'fast {n+1}/{len(args)} {time.time()-t0:.0f} s: {json.dumps(r)[:160]}', flush=True)
    print(f'done {len(args)} bins, {bad} errors, {time.time()-t0:.0f} s wall', flush=True)


# ------------------------------------------------------------------------------------------------------------ acceptance
def fast_assembly(inp, col):
    """ra.assemble with K = 1 from the stored fast first-bounce columns (col 0 = P1, 1 = P2)."""
    from examples import dsm_assemble as da, dsm_rw_assemble as ra
    f = inp['f']; T = inp['T']; CW = inp['CW']; rx = inp['rx']; nb = len(f)
    bsc = da.scatter(T, inp['inc'])
    main = {m: da.pairs_split(CW, bsc, inp['G'][m]) for m in rx}; mains = da.pairs_split(CW, bsc, inp['Gs'])
    G1 = {m: inp['G'][m].sum(1) for m in rx}; Gs1 = inp['Gs'].sum(1)
    b = da.scatter(T, inp['inc'].sum(1)[:, None])[:, 0]; a = np.zeros_like(b)
    for q, ff in enumerate(f):
        z = np.load(OUT/f'{rw.fkey(ff)}.npz'); x = z['a'][col]; a[q, :x.shape[0]] = x
    b1 = da.scatter(T, a[:, None])[:, 0]
    rounds = {m: np.zeros((2, nb), complex) for m in rx}; rs = np.zeros((2, nb), complex)
    for m in rx: rounds[m][1] = da.pair(CW, b1, G1[m])
    rs[1] = da.pair(CW, b1, Gs1)
    return dict(f=f, main=main, mains=mains, rounds=rounds, rs=rs, K=1, inp=inp)


def accept():
    from examples import dsm_causal_band5 as c5, dsm_rw_assemble as ra
    t0 = time.time(); out = {}
    for col, tx in enumerate(('P1', 'P2')):
        inp = ra.inputs(GRID, tx); ws = re.WallSet(inp['f'])
        A_s = re.e_assembly(inp, ws, FR['margin'], FR['roll'], tx); t1 = time.time(); A_f = fast_assembly(inp, col); t_asm = time.time()-t1
        t1 = time.time(); ys = ra.signals(A_s, GRID); t_sig = time.time()-t1; yf = ra.signals(A_f, GRID)
        ws_, t = ra.wall_round_signals(A_s, GRID); wf_, _ = ra.wall_round_signals(A_f, GRID)
        n = len(next(iter(ys.values()))); t = (np.arange(n)+1)*inp['dt']; W = t <= 400e-6; rows = {}
        for (m, fc), y in ys.items():
            d = float(np.linalg.norm((yf[(m, fc)]-y)[W])/np.linalg.norm(y[W]))
            wa, wb = wf_[m][1][fc][:n], ws_[m][1][fc][:n]
            rows[f'{m}_{fc/1e3:g}'] = dict(rel=d, wall_rel=float(np.linalg.norm((wa-wb)[W])/np.linalg.norm(wb[W])))
        worst = max(r['rel'] for r in rows.values()); wworst = max(r['wall_rel'] for r in rows.values())
        out[tx] = dict(worst_rel=worst, median_rel=float(np.median([r['rel'] for r in rows.values()])), wall_worst_rel=wworst,
                       passed=bool(worst <= 5e-3), t_assembly_s=t_asm, t_signals_s=t_sig, rows=rows)
        print(f'{tx}: worst {worst:.2e} (limit 5e-3), wall-term worst {wworst:.2e}, assembly {t_asm:.1f} s, signals {t_sig:.1f} s', flush=True)
    infos = []
    for p in sorted(OUT.glob('*.npz')):
        z = np.load(p)
        if str(z['version']) == VERSION: infos.append(json.loads(str(z['info'])))
    tt = {k: sum(x['t'].get(k, 0.) for x in infos) for k in ('setup', 'paths', 'one', 'cray', 'cconv', 'chains', 'pencil')}
    out['timing'] = dict(n_bins=len(infos), cpu_s=tt, cpu_h_wall_term=(tt['paths']+tt['one']+tt['cray']+tt['cconv'])/3600,
                         cpu_h_setup=tt['setup']/3600, ncols=8)
    out['t_s'] = time.time()-t0
    ra.jdump('partB_accept.json', dict(test='Part B acceptance (registration caf2867)', version=VERSION, **out))
    print(json.dumps(out['timing'], indent=0), flush=True)
    return out


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'screen'
    if cmd == 'screen': screen()
    elif cmd == 'screen5': screen5()
    elif cmd == 'full': full(int(sys.argv[2]) if len(sys.argv) > 2 else 5)
    elif cmd == 'accept': accept()
    else: raise SystemExit(__doc__)
