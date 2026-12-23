"""Part E comparison (registration 1aca5c1): frozen variant e (fast first bounce if Part B passes) against the four holdout
runs of examples/dsm_holdout4.py, receivers P3 / P5 / P7. NEW module; nothing it imports is changed.

  python -m examples.dsm_holdout4_cmp gen_check          generalised first bounce == dsm_rw_fast at B -> B (one bin)
  python -m examples.dsm_holdout4_cmp fits [procs]       fits of run (a) at S1-S3 (+ images), 900 us bins and mid-bins
  python -m examples.dsm_holdout4_cmp columns            b columns (single and S1 + S3 interacting) on the 1800 us grid
  python -m examples.dsm_holdout4_cmp walls [workers]    wall first bounce per site pair and bin (cached)
  python -m examples.dsm_holdout4_cmp compare            verdicts for (b), (c), (d), (d) - (b), with and without walls
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_stage6_second_hits as sh       # sh: Stage 6 fit settings (map v2, t_split)
from examples import dsm_causal_band5 as c5, dsm_rw_assemble as ra, dsm_rw_e as re, dsm_rw_walls as rw, dsm_stage6 as s6
from examples.dsm_holdout4 import OUT, RES, SITES, TX

VERSION = 'holdout4-cmp-1'; GRID = 'g1800'; FR = re.FROZEN
FIT = OUT/'fits'; WALLS = OUT/'walls'; COLS = OUT/'columns.npz'
A_SITE = {'S1': .020, 'S2': .010, 'S3': .010}; SHAPE = {'S1': (40, 2.), 'S2': (20, 2.), 'S3': (20, 2.)}
RX = ['P3', 'P5', 'P7']; POS = {k: (c[0]/1e3, c[1]/1e3) for k, (c, _) in SITES.items()}
CASES = {'S1': ('S1',), 'S2': ('S2',), 'S1S3': ('S1', 'S3')}
PAIRS = [('S1', 'S1'), ('S2', 'S2'), ('S3', 'S3'), ('S1', 'S3'), ('S3', 'S1')]
CASE_PAIRS = {'S1': [('S1', 'S1')], 'S2': [('S2', 'S2')], 'S1S3': [('S1', 'S1'), ('S3', 'S3'), ('S1', 'S3'), ('S3', 'S1')]}
D20_LABEL = '_g1800'


def done_cases():
    """Cases whose holdout run completed and was accepted (user halt 2026-12-22: (c) and (d) not run for now)."""
    out = []
    for c in CASES:
        p = OUT/f'{c}_{TX}'/'result.json'
        if p.exists() and json.loads(p.read_text()).get('accepted'): out.append(c)
    return out


def wall_cases():
    """Completed cases whose registered columns are finite (a non-convergent interaction has no wall term)."""
    ci = json.loads(str(np.load(COLS)['info'])) if COLS.exists() else {}
    return [c for c in done_cases() if ci.get(c, {}).get('converged', True)]


def needed_pairs():
    return [q for q in PAIRS if any(q in CASE_PAIRS[c] for c in wall_cases())]


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


_RUNS = {}


def hrun(variant='healthy'):
    tag = f'{variant}_{TX}'+('_map' if variant == 'healthy' else '')
    if tag not in _RUNS: _RUNS[tag] = da.load_run(OUT/tag)
    return _RUNS[tag]


def group_at(rh, c_mm):
    mn = rh['map_nodes']
    for nm, cc in zip(mn['names'], mn['centres_mm']):
        if np.allclose(cc, c_mm, rtol=0, atol=1e-9): return str(nm)
    raise KeyError(c_mm)


# ------------------------------------------------------------------------------------------------------------ fits
def _bins(key):
    from examples import dsm_grid1800 as g
    if key == 'g900': return np.asarray(da.BINS, float)
    g.use_band(key); f = g.mid_bins(); g.use_band('a'); return f


def _fit_jobs():
    """(site, key, name, group centre, charge items, transform or None) for every fit the comparison needs."""
    out = []
    for site, (c, _) in SITES.items():
        c = np.array(c, float)
        for key in ('g900', 'a', 'b'):
            out.append((site, key, 'P1', c, (False, True), None))
            for m in RX:
                s, j = s6.source_of(m)
                if s != TX: raise RuntimeError(f'{m}: symmetry source {s}')
                out.append((site, key, m, s6.g_inv(j, c), (True,), j))
    return out


def _fit_path(site, key, name, charge): return FIT/key/f'{site}_{name}_{"Q" if charge else "V"}.npz'


def _fit_job(job):
    site, key, name, src_c, charges, j = job
    if all(_fit_path(site, key, name, q).exists() for q in charges): return dict(job=f'{site} {key} {name}', cached=True)
    t = time.time(); rh = hrun(); c = np.array(SITES[site][0], float); grp = group_at(rh, src_c); bins = _bins(key)
    tr = None
    if j is not None:
        R = s6.OPS[j][0].astype(float); fpt = lambda xy, j=j: (s6.OPS[j][0]@(xy.T*1e3)).T/1e3+np.asarray(s6.OPS[j][1], float)/1e3
        tr = (R, fpt, f'g{j}to{site}')
    os_ = da.fit_positions([(rh, q) for q in charges], grp, c/1e3, t_split=s6.T_SPLIT, transform=tr, bins=bins, cache=False)
    for q, o in zip(charges, os_):
        p = _fit_path(site, key, name, q); p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix('.tmp.npz')
        np.savez(tmp, **o, _freqs=bins, _group=grp); os.replace(tmp, p)
    return dict(job=f'{site} {key} {name}', group=grp, s=time.time()-t)


def fits(procs=3):
    import multiprocessing as mp
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
    jobs = _fit_jobs(); t0 = time.time()
    with mp.get_context('spawn').Pool(procs) as P:
        for n, r in enumerate(P.imap_unordered(_fit_job, jobs)): print(f'fit {n+1}/{len(jobs)} {time.time()-t0:.0f} s {r}', flush=True)
    print(f'fits done {time.time()-t0:.0f} s', flush=True)


def load_fit(site, key, name, charge):
    z = np.load(_fit_path(site, key, name, charge))
    if not np.allclose(z['_freqs'], _bins(key), rtol=0, atol=1e-3): raise RuntimeError(f'{site} {key} {name}: bins differ')
    return z['coef']


# ------------------------------------------------------------------------------------------------------------ tables
def table_full(site):
    """Top-convention table of the site's recess on the 1800 us grid (807, NMAX+1, 3, 3)."""
    D, d = SHAPE[site]; F = rw.grid_freqs(GRID)
    if D == 40:
        from examples import dsm_grid1800 as g
        parts = [(np.asarray(da.BINS, float), da.load_table()[0])]+[g.table_mid_label(lab) for lab in g.MID_LABELS]
        fr = np.concatenate([p[0] for p in parts]); T = np.concatenate([p[1] for p in parts]); o = np.argsort(fr); fr, T = fr[o], T[o]
    else:
        from examples.dataset_step2_tables import tag
        from examples.dataset_step2_tables_queue import apply_conv, conv_table, load_T
        st, T1 = load_T(tag(D, d)+D20_LABEL); c, q = conv_table(D, d, False, D20_LABEL); Tt = apply_conv(T1, c)
        fr = np.array(st['freqs_hz']); T = np.zeros((len(fr), da.NMAX+1, 3, 3), complex)
        for n, Tn in Tt.items():
            if n <= da.NMAX: T[:, n] = np.nan_to_num(Tn[:, :3, :3])
    if len(fr) != len(F) or np.abs(fr-F).max() > 1e-3: raise RuntimeError(f'{site}: table bins differ from the grid')
    return T


def n_table(Tb, rel=1e-9):
    m = np.abs(Tb).reshape(Tb.shape[0], -1).max(1); return int(np.flatnonzero(m > rel*m.max()).max())


# ------------------------------------------------------------------------------------------------------------ inputs on the grid
def inputs():
    from examples import dsm_assemble_walls as aw, dsm_grid1800 as g
    rh = hrun(); dt = rh['dt']; F = rw.grid_freqs(GRID); parts = []
    for key in ('g900', 'a', 'b'):
        if key == 'g900': CW, k = da.W_table(dt), aw.wave_k(dt)
        else:
            g.use_band(key)
            try: CW, k = g.W_mid(dt), g.k_mid(dt)
            finally: g.use_band('a')
        p = dict(f=_bins(key), CW=CW, k=k)
        for s in SITES:
            p[f'inc_{s}'] = load_fit(s, key, 'P1', False); p[f'Gs_{s}'] = load_fit(s, key, 'P1', True)
            for m in RX: p[f'G_{s}_{m}'] = load_fit(s, key, m, True)
        parts.append(p)
    allf = np.concatenate([p['f'] for p in parts]); o = np.argsort(allf)
    if len(allf) != len(F) or np.abs(allf[o]-F).max() > 1e-3: raise RuntimeError('grid assembly mismatch')
    out = {k: np.concatenate([p[k] for p in parts])[o] for k in parts[0]}
    out.update(rh=rh, dt=dt, T={s: table_full(s) for s in SITES}); out['nT'] = {s: [n_table(Tb) for Tb in out['T'][s]] for s in SITES}
    return out


# ------------------------------------------------------------------------------------------------------------ free-plate multiple scattering
def graf(f_idx, inp, s, r):
    """Free-space translation s -> r at bin f_idx as (NMAX+1, 2, 3, NMAX+1, 2, 3) on max(nT_s, nT_r) orders."""
    from traxis import dsm_walls as dw
    n = max(inp['nT'][s][f_idx], inp['nT'][r][f_idx]); g = dw.direct_translation(POS[s], POS[r], inp['k'][f_idx], n)
    G = np.zeros((da.NMAX+1, 2, 3, da.NMAX+1, 2, 3), complex)
    for i in range(3): G[:n+1, :, i, :n+1, :, i] = g[i]
    return G


def solve_ms(inp, sites, rhs, tol=1e-8, maxit=200):
    """b_s = T_s (rhs_s + sum_{r != s} G_{r->s} b_r) per bin, by fixed-point iteration (registered). rhs: {s: (nb, NMAX+1, 2, 3)}
    of incident coefficients. Returns ({s: b}, info)."""
    nb = len(inp['f']); sc = lambda T, a: np.einsum('nij,nfj->nfi', T, a)
    b = {s: np.zeros((nb, da.NMAX+1, 2, 3), complex) for s in sites}; its = np.zeros(nb, int); incs = np.zeros(nb)
    for q in range(nb):
        G = {(s, r): graf(q, inp, s, r) for s in sites for r in sites if s != r} if len(sites) > 1 else {}
        x = {s: sc(inp['T'][s][q], rhs[s][q]) for s in sites}; ref = max(np.linalg.norm(x[s]) for s in sites) or 1.
        for it in range(maxit):
            new = {s: sc(inp['T'][s][q], rhs[s][q]+sum((np.tensordot(G[(r, s)], x[r], axes=3) for r in sites if r != s), 0.)) for s in sites}
            d = max(np.linalg.norm(new[s]-x[s]) for s in sites)/ref; x = new
            if d < tol or len(sites) == 1: break
        for s in sites: b[s][q] = x[s]
        its[q] = it+1; incs[q] = d
    return b, dict(iterations_max=int(its.max()), last_increment_max=float(incs.max()), converged=bool(incs.max() < tol or len(sites) == 1))


def columns():
    """b columns of every case on the grid (incident parts summed, as the variant-e wall round): single sites and S1 + S3."""
    t0 = time.time(); inp = inputs(); out = {}; info = {}
    for case, sites in CASES.items():
        rhs = {s: inp[f'inc_{s}'].sum(1) for s in sites}; b, info[case] = solve_ms(inp, sites, rhs)
        for s in sites: out[f'{case}_{s}'] = b[s]
    k = np.asarray(inp['k']).real
    np.savez(COLS, f=inp['f'], k=k, **out, **{f'nT_{s}': np.array(inp['nT'][s]) for s in SITES}, info=json.dumps(info))
    print('columns', json.dumps(info), f'{time.time()-t0:.0f} s', flush=True); return info


# ------------------------------------------------------------------------------------------------------------ generalised first bounce
def first_bounce_gen(f, cols, *, src_pos, rec_pos, nT_in, nT_out, a_in, a_out, k_mask, nmin_chain=5000):
    """dsm_rw_fast.first_bounce at level F3 + F5a with separate input (source recess) and output (receiving recess) masks
    and order limits: a = w_out M (w_in b). cols (ncols, >= nT_in+1, 2, 3). Returns (a (ncols, NMAX+1, 2, 3), info)."""
    import copy
    from examples import dsm_rw_fast as fa
    wt, DT0, de, dmm, pen, dw3 = fa._mods(); tim = {}
    S, tim['setup'] = setup_f(f); wv, rb, cg, k = S['wv'], S['rb'], S['cg'], S['k']
    rb = copy.copy(rb); rb.zones = []                                                          # F5a
    w_in = re.mask_weights(k_mask, nT_in, FR['margin'], FR['roll'], a=a_in); w_out = re.mask_weights(k_mask, nT_out, FR['margin'], FR['roll'], a=a_out)
    Nt_in = [int(np.flatnonzero(w_in[t] > 0).max()) for t in range(3)]; Nt_out = [int(np.flatnonzero(w_out[t] > 0).max()) for t in range(3)]
    Nb = max(Nt_in+Nt_out); weight = fa._weight(cg); Dmax = max(rw.CFG['D_s'], cg*rw.CFG['tau2'])
    t = time.perf_counter()
    wp = dw3.WallPaths3(src_pos, rec_pos, rw.L[0], rw.L[1], Dmax, Nb, split_switches=True, taper=0., correction=False, corner_parts=('ray',))
    one = [q for q in wp.paths if not (q[1] and q[2])]; cor = [q for q in wp.paths if q[1] and q[2]]; tim['paths'] = time.perf_counter()-t
    kw = dict(chunk=20000, path_weight=weight, nweights=1, nalpha_per=2., nmin=128)
    bw = np.zeros((len(cols), Nb+1, 2, 3), complex); n_ = min(Nb, nT_in)
    bw[:, :n_+1] = np.asarray(cols)[:, :n_+1]*w_in.T[None, :n_+1, None, :]
    acc = np.zeros((len(cols), Nb+1, 2, 3), complex)
    for lab, paths in (('one', one), ('cray', cor)):
        t = time.perf_counter(); acc += wp.apply(bw, wv.k, rb, [Nb]*3, paths=paths, **kw); tim[lab] = time.perf_counter()-t
    t = time.perf_counter(); Cacc = {}; tch = tpen = 0.; nch = 0
    for D, xw, yw, gap in cor:
        for i in (0, 2):
            wgt = weight(D, i)
            if wgt == 0: continue
            t1 = time.perf_counter(); chs = pen.chains(wp, xw, yw, k, rb, i, pen.grid(wp, xw, yw, k, nmin=nmin_chain)); tch += time.perf_counter()-t1
            t1 = time.perf_counter()
            for ch in chs:
                if not ch['conv']: continue
                C = pen.pencil_exp_fast(ch, Nb, mu_max=Nt_out[ch['tj']], nu_max=Nt_in[i])[0]
                Cacc[(i, ch['tj'])] = Cacc.get((i, ch['tj']), 0.)+wgt*C; nch += 1
            tpen += time.perf_counter()-t1
    for (i, tj), C in Cacc.items():
        B = pen.pencil_basis(C, i, tj, Nb); acc[:, :, :, tj] += np.einsum('mfnc,jnc->jmf', B, bw[:, :, :, i])
    tim['cconv'] = time.perf_counter()-t; tim['chains'] = tch; tim['pencil'] = tpen
    out = np.zeros((len(cols), da.NMAX+1, 2, 3), complex); m_ = min(Nb, nT_out)
    out[:, :m_+1] = acc[:, :m_+1]*w_out.T[None, :m_+1, None, :]
    if not np.isfinite(out).all(): raise ArithmeticError(f'{f}: non-finite')
    return out, dict(f=float(f), nT_in=nT_in, nT_out=nT_out, Nt_in=Nt_in, Nt_out=Nt_out, Nb=Nb, conv_runs=nch, t=tim)


_SET = {}


def setup_f(f):
    """Position-independent per-frequency setup (dsm_rw_fast.setup_f without its D40 table): waves, edge reflection model,
    A0 group velocity. Cached per process for the current bin."""
    from examples import dsm_rw_fast as fa
    wt, DT0, de, dmm, pen, dw3 = fa._mods(); key = rw.fkey(f)
    if key in _SET: return _SET[key], 0.
    t = time.perf_counter()
    if 'pc' not in _SET: _SET['pc'] = dmm.plate_cells(); _SET['cell'] = de.EdgeCell(_SET['pc'])
    pc, cell = _SET['pc'], _SET['cell']; wv = dmm.Waves(pc, f, DT0); rb = rw.rbin_f(f, pc, cell, wv, DT0)
    _SET[key] = dict(wv=wv, rb=rb, cg=float(wt.cg_A0(pc, f, DT0)), k=np.real(wv.k)); return _SET[key], time.perf_counter()-t


def gen_check(khz=100):
    """At one bin: first_bounce_gen(B -> B, a = 20 mm both sides, D40 orders) against dsm_rw_fast.first_bounce (F3 + F5a)."""
    from examples import dsm_rw_fast as fa
    F = rw.grid_freqs(GRID); j = int(np.argmin(np.abs(F-khz*1e3))); f = float(F[j]); T = rw.table_at(f); nT = int(n_table(T))
    inp, b = fa._b0('P1'); km = re.kmap_of(inp)[rw.fkey(f)]; col = b[j][None]
    t = time.time(); a0, i0 = fa.first_bounce(f, col, level='F3', k_mask=km, reuse=False, zone_direct=False); t0 = time.time()-t
    t = time.time(); a1, i1 = first_bounce_gen(f, col, src_pos=rw.POS['B'], rec_pos=rw.POS['B'], nT_in=nT, nT_out=nT, a_in=.020, a_out=.020, k_mask=km); t1 = time.time()-t
    n = a0.shape[1]; rel = float(np.abs(a1[:, :n]-a0).max()/np.abs(a0).max()); tail = float(np.abs(a1[:, n:]).max()) if a1.shape[1] > n else 0.
    out = dict(f=f, nT=nT, rel_max=rel, beyond=tail, t_fast_s=t0, t_gen_s=t1, Nt=i1['Nt_in'], passed=bool(rel <= 1e-12 and tail == 0.))
    print(json.dumps(out), flush=True); jdump('gen_check.json', out); return out


# ------------------------------------------------------------------------------------------------------------ walls
def _wall_path(s, r, f): return WALLS/f'{s}_{r}'/f'{rw.fkey(f)}.npz'


def _wall_worker(args):
    q, f, pairs = args; z = np.load(COLS); kk = z['k'][q]; info = {}
    try:
        for s, r in pairs:
            p = _wall_path(s, r, f)
            if p.exists(): continue
            src_cols = [f'{c}_{s}' for c in wall_cases() if s in CASES[c]]                 # completed runs with finite columns only
            cols = np.stack([z[c][q] for c in src_cols])
            a, inf = first_bounce_gen(f, cols, src_pos=POS[s], rec_pos=POS[r], nT_in=int(z[f'nT_{s}'][q]), nT_out=int(z[f'nT_{r}'][q]),
                                      a_in=A_SITE[s], a_out=A_SITE[r], k_mask=kk)
            p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_suffix('.tmp.npz')
            np.savez(tmp, version=VERSION, a=a, cols=np.array(src_cols), info=json.dumps(inf)); os.replace(tmp, p); info[f'{s}{r}'] = inf['t']
    except Exception as e:
        return dict(f=f, error=f'{type(e).__name__}: {e}')
    finally:
        _SET.pop(rw.fkey(f), None)
    return dict(f=f, t=info)


def walls(workers=5):
    import multiprocessing as mp
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
    z = np.load(COLS); F = z['f']; t0 = time.time(); bad = 0
    pairs = needed_pairs(); print('wall pairs', pairs, flush=True)
    args = sorted([(q, float(f), tuple(pairs)) for q, f in enumerate(F) if not all(_wall_path(s, r, f).exists() for s, r in pairs)], key=lambda x: -x[1])
    with mp.get_context('spawn').Pool(workers) as P:
        for n, r in enumerate(P.imap_unordered(_wall_worker, args)):
            if 'error' in r: bad += 1; print('ERROR', r, flush=True)
            if n % 20 == 0 or n == len(args)-1: print(f'walls {n+1}/{len(args)} {time.time()-t0:.0f} s: {json.dumps(r)[:200]}', flush=True)
    print(f'walls done {len(args)} bins, {bad} errors, {time.time()-t0:.0f} s', flush=True)


def load_walls(F, s, r, col):
    out = np.zeros((len(F), da.NMAX+1, 2, 3), complex)
    for q, f in enumerate(F):
        z = np.load(_wall_path(s, r, f))
        if str(z['version']) != VERSION: raise RuntimeError('wall cache version')
        out[q] = z['a'][list(z['cols']).index(col)]
    return out


# ------------------------------------------------------------------------------------------------------------ assembly and comparison
def spectra(inp, case, walls_on):
    """P[m] (main + interaction + wall), Ps likewise, for one case."""
    sites = CASES[case]; CW = inp['CW']; T = inp['T']; z = np.load(COLS); F = inp['f']
    sc = lambda T_, a: np.einsum('bnij,bnfj->bnfi', T_, a)
    P = {m: 0. for m in RX}; Ps = 0.
    for s in sites:                                                      # single scattering, early / late split (as Part A)
        bsc = da.scatter(T[s], inp[f'inc_{s}'])
        for m in RX: P[m] = P[m]+da.pairs_split(CW, bsc, inp[f'G_{s}_{m}'])
        Ps = Ps+da.pairs_split(CW, bsc, inp[f'Gs_{s}'])
    extra = {s: z[f'{case}_{s}']-sc(T[s], inp[f'inc_{s}'].sum(1)) for s in sites}            # direct interaction (0 for one site)
    if walls_on:
        a = {r: sum(load_walls(F, s, r_, f'{case}_{s}') for s, r_ in CASE_PAIRS[case] if r_ == r) for r in sites}
        bw, info = solve_ms(inp, sites, a)
        for s in sites: extra[s] = extra[s]+bw[s]
    for s in sites:
        for m in RX: P[m] = P[m]+da.pair(CW, extra[s], inp[f'G_{s}_{m}'].sum(1))
        Ps = Ps+da.pair(CW, extra[s], inp[f'Gs_{s}'].sum(1))
    return P, Ps


def signals(inp, P, Ps):
    from scipy.signal import fftconvolve
    from traxis import dsm_method as dmm
    f = inp['f']; R = c5.R_window(f); rh = inp['rh']; dt = inp['dt']; n = len(rh['volt']); per = ra.period_of(GRID)
    t = (np.arange(n)+1)*dt; ts = np.arange(n)*dt; rho = dmm.synth(R*Ps, f, per, ts, dt); out = {}
    for m in RX:
        y = dmm.synth(R*P[m], f, per, t, dt)-fftconvolve(rho, np.asarray(rh['volt'][:, rh['ids'].index(m)], float))[:n]
        for fc, zz in c5.direct_b(y, dt, c5.BURSTS).items(): out[(m, fc)] = zz
    return out


def direct(variant, minus='healthy'):
    from examples import dsm_compare as dc
    d = dc.load_records(OUT/f'{variant}_{TX}'); h = dc.load_records(OUT/(f'{minus}_{TX}'+('_map' if minus == 'healthy' else '')))
    n = min(len(d['volt']), len(h['volt']))
    if d['dt'] != h['dt'] or d['ids'] != h['ids']: raise RuntimeError('records do not pair')
    out = {}
    for m in RX:
        x = d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)]
        for fc, y in c5.direct_b(x, d['dt'], c5.BURSTS).items(): out[(m, fc)] = y
    return out, d['dt']


def rows(sig, D, dt, label):
    from traxis.mesh_pass_metrics import end_window, windowed_errors
    out = []
    for m in RX:
        for fc in c5.BURSTS:
            s = D[(m, fc)]; y = sig[(m, fc)][:len(s)]; t = (np.arange(len(s))+1)*dt; E = float(np.sum(s**2))
            r = dict(case=label, tx=TX, rx=m, fc_kHz=fc/1e3, cum={}, slc={})
            for W in sh.CUM:
                e = windowed_errors(t, y, s, W, fc); w = end_window(t, W, 1/fc)
                r['cum'][f'{W*1e6:.0f}'] = dict(W_us=W*1e6, envelope=None if e['envelope_relative'] is None else float(e['envelope_relative']),
                                                phase_periods=None if e['phase_periods'] is None else float(e['phase_periods']),
                                                F=float(np.sum((w*s)**2)/E), norm=float(np.linalg.norm(s[t <= W])))
            for a, b in sh.SLICES:
                e = sh.slice_errors(t, y, s, a, b, fc); w = sh.slice_weight(t, a, b, fc)
                r['slc'][f'{a*1e6:.0f}-{b*1e6:.0f}'] = dict(**e, F=float(np.sum((w*s)**2)/E), norm=float(np.linalg.norm(w*s)))
            r['metrics_400'] = re.row_metrics(y, s, t, fc)
            out.append(r)
    return out


def onset(rr):
    """Per counted row failing at 400 us: the first cumulative window and the first slice in which it fails."""
    out = []
    for r in rr:
        q = r['cum']['400']
        if not q['counted'] or q['passed']: continue
        fc = next((k for k in sorted(r['cum'], key=float) if r['cum'][k]['counted'] and not r['cum'][k]['passed']), None)
        fs = next((k for k in sorted(r['slc'], key=lambda x: float(x.split('-')[0])) if r['slc'][k]['counted'] and not r['slc'][k]['passed']), None)
        out.append(dict(rx=r['rx'], fc_kHz=r['fc_kHz'], envelope_400=q['envelope'], phase_400=q['phase_periods'], first_cum_fail_us=fc, first_slice_fail_us=fs))
    return out


def compare():
    t0 = time.time(); inp = inputs(); out = dict(test='Part E holdout comparison (registration 1aca5c1)', version=VERSION, frozen=FR, cases={})
    Y = {}
    cases = done_cases(); out['cases_run'] = cases
    ci = json.loads(str(np.load(COLS)['info'])); out['not_computable'] = {}
    for c in list(cases):
        if not ci.get(c, {}).get('converged', True):                   # registered shortcut undefined: report, do not compare
            out['not_computable'][c] = dict(reason='free-plate multiple-scattering iteration did not converge (registered method)', **ci[c])
            cases.remove(c); print(f'{c}: NOT COMPUTABLE as registered ({ci[c]})', flush=True)
    for case in cases:
        for wl in (True, False):
            P, Ps = spectra(inp, case, wl); Y[(case, wl)] = signals(inp, P, Ps)
    D = {case: direct(case)[0] for case in cases}; dt = inp['dt']
    if 'S1S3' in cases and 'S1' in cases:
        D['S1S3-S1'] = {k: D['S1S3'][k]-D['S1'][k] for k in D['S1S3']}
        for wl in (True, False): Y[('S1S3-S1', wl)] = {k: Y[('S1S3', wl)][k]-Y[('S1', wl)][k] for k in Y[('S1S3', wl)]}
    for case in [c for c in list(CASES)+['S1S3-S1'] if c in D]:
        for wl in (True, False):
            lab = f'{case}_{"walls" if wl else "nowalls"}'; rr = rows(Y[(case, wl)], D[case], dt, lab); sm = ra.summary(rr)
            C = [r for r in rr if r['cum']['400']['counted']]
            agg = {k: dict(worst=float(max(abs(r['metrics_400'][k]) for r in C)), median=float(np.median([abs(r['metrics_400'][k]) for r in C])))
                   for k in ('raw_error', 'amplitude_error', 'arrival_diff_us', 'arrival_diff_periods')} if C else {}
            out['cases'][lab] = dict(verdicts=re.verdicts(sm), metrics_counted_400=agg, onset=onset(rr), summary=sm, rows=rr)
            v = out['cases'][lab]['verdicts']
            print(f"{lab:22s} counted {v['counted']:2d} passed {v['passed']:2d}  1%: {v['one_percent_test']!s:5s}  training: {v['training_grade']!s:5s}  "
                  f"worst env {v['worst_envelope']:.3g} median {v['median_envelope']:.3g} worst phase {v['worst_phase']:.3g}", flush=True)
    out['t_s'] = time.time()-t0; jdump('holdout4_compare.json', out); return out


if __name__ == '__main__':
    a = sys.argv[1:]
    {'gen_check': lambda: gen_check(*(float(x) for x in a[1:])), 'fits': lambda: fits(*(int(x) for x in a[1:])), 'columns': columns,
     'walls': lambda: walls(*(int(x) for x in a[1:])), 'compare': compare}[a[0]]()
