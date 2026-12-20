"""Dataset step 2: the 9 SHARP nominal tables and their fixed checks (protocol amendment 7). Resumable; launched by the user.

python -m examples.dataset_step2_tables_queue run [--workers 12] [--until TASK]  # from the first unfinished task; --until: stop after TASK
python -m examples.dataset_step2_tables_queue console     # status + log tail every 30 s (Ctrl+C leaves it; the queue keeps running)
python -m examples.dataset_step2_tables_queue status      # one status print
python -m examples.dataset_step2_tables_queue stop        # safe stop: the runner exits before its next solve batch (cached orders kept)
python -m examples.dataset_step2_tables_queue plan        # task list, state and projected wall time (from the dry run)
python -m examples.dataset_step2_tables_queue dryrun      # tiny dry run in a separate directory (mechanics, gate logic, timing)

Files: outputs/dataset-step2/queue_tables/{queue.log, tasks.json, STOP, HALT.json, runner.json}. Tables: outputs/dataset-step2/fdtables/<tag>
(the same cache the protocol queue uses). Resume = run again: done tasks and cached orders are skipped.

Amendment 7 (docs/dataset-step2-protocol-amendment-7.md):
- Judged entries (C2, C4, C5): |T_ref| >= 1e-3 x the largest |T_ref| at the same frequency over all orders and entries (the check-1 rule,
  examples.dataset_step2_fillet.judged); error = |T - T_ref| / |T_ref| per judged entry; limits unchanged (C2 0.3 %, C4 1e-3, C5 1e-3).
- C2 compares the nominal and refined meshes in ONE mode convention (top-surface in-plane displacement real positive; fillet protocol
  addendum 1). C4 and C5 compare coefficients of the same mesh, where the convention cancels exactly (|c| = 1).
- C9 (time domain): an (order, source) record is judged if its peak >= 1e-3 x the largest peak over the C9 orders (same shape and source).
- HALT.json only on a real failure: a judged entry over its limit, or a non-finite value where the reference is judged. Entries below the
  floor are reported, never halted on. Every check records; the final task `gate` halts listing every failure. The amendment 6
  table gate is not part of this queue.
"""
import argparse
import datetime
import json
import os
import sys
import time
import traceback

import numpy as np

from examples.dataset_step2_axisym import DOCS, OUT

QDIR = OUT/'queue_tables'
LOG, STATE, STOP, HALT, RUNNER = (QDIR/x for x in ('queue.log', 'tasks.json', 'STOP', 'HALT.json', 'runner.json'))
RES = DOCS/'tables_v7'
NOMINAL = [(D, d) for D in (20, 30, 40) for d in (.75, 1.5, 2.)]
C2_SHAPES = [(20, .75), (40, 2.)]
C2_LIMIT, C4_LIMIT, C5_LIMIT, C7_FLAG, C9_LIMIT = 3e-3, 1e-3, 1e-3, 1e-2, 1e-4
C2_SUBSET = (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 32)        # protocol queue: orders used if all refined orders project > 2 h
C2_ALL_MAX_S = 2*3600
JUDGE = 1e-3
LAYOUT = (12, 1)               # optimization O2: 12 workers x 1 thread fastest; reduced to the commit headroom by fd.layout_for


def log(msg):
    QDIR.mkdir(parents=True, exist_ok=True); line = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}'
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as fh: fh.write(line+'\n')


def jload(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def _enc(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    return str(o)


def jsave(p, obj):
    from traxis import axisym_fd as fd
    p.parent.mkdir(parents=True, exist_ok=True); fd.atomic_text(p, json.dumps(obj, indent=1, default=_enc))


class Halt(Exception):
    pass


# ---------------------------------------------------------------------------------------------- measures (amendment 7)
def freq_max(T, orders):
    """Largest |T| per frequency over the given orders and all entries (non-finite = non-propagating, ignored)."""
    return np.max([np.where(np.isfinite(T[n]), np.abs(T[n]), 0.).reshape(T[n].shape[0], -1).max(1) for n in orders], axis=0)


def judged_measure(Ta, Tb, orders, limit, freqs=None, fmax=None, top=8):
    """Check-1 rule. Tb is the reference. Judged: finite Tb with |Tb| >= JUDGE x fmax(f) (fmax default: freq_max(Tb, orders)).
    Error |Ta - Tb| / |Tb| per judged entry; a non-finite Ta at a judged entry is a failure. Also reported (not judged): the worst
    entry-relative error below the floor and the worst |Ta - Tb| / fmax over every entry finite in both."""
    fmax = freq_max(Tb, orders) if fmax is None else np.asarray(fmax); thr = JUDGE*fmax[:, None, None]
    nj = nover = nnf = 0; worst = 0.; errs = []; below = 0.; absw = 0.; hits = []
    for n in orders:
        A, B = np.asarray(Ta[n]), np.asarray(Tb[n]); aB = np.abs(B); fin = np.isfinite(B); m = fin & (aB >= thr)
        bad = m & ~np.isfinite(A); nnf += int(bad.sum())
        both = fin & np.isfinite(A); d = np.abs(np.where(both, A, 0)-np.where(both, B, 0))
        e = np.where(m & both, d/np.where(aB > 0, aB, 1.), 0.); ej = e[m & both]; nj += int(m.sum()); errs.append(ej)
        nover += int((ej > limit).sum()); worst = max(worst, float(ej.max()) if ej.size else 0.)
        eb = np.where(both & ~m & (aB > 0), d/np.where(aB > 0, aB, 1.), 0.); below = max(below, float(eb.max()) if eb.size else 0.)
        absw = max(absw, float((np.where(both, d, 0.)/np.where(thr > 0, thr/JUDGE, np.inf)).max()))
        for idx in np.argwhere((e > limit) | bad):
            i, a, b = (int(v) for v in idx); hits.append(dict(order=n, f_hz=None if freqs is None else float(freqs[i]), i=a, j=b,
                                                              err=float('inf') if bad[i, a, b] else float(e[i, a, b]), rel_size=float(aB[i, a, b]/fmax[i])))
    hits.sort(key=lambda h: -h['err']); ej = np.concatenate(errs) if errs else np.zeros(0)
    return dict(limit=limit, judge=JUDGE, judged=nj, over_limit=nover, nonfinite_judged=nnf, worst=worst + (float('inf') if nnf else 0.),
                median=float(np.median(ej)) if ej.size else None, frac_over=float(nover/nj) if nj else None,
                worst_below_floor_not_judged=below, worst_abs_rel_freq_max=absw, worst_entries=hits[:top],
                passed=bool(nnf == 0 and nover == 0))


def row_measure(Ta, Tb, orders, rel_floor=1e-4):
    """The protocol queue's measure (report only): rows (n, f) with max|Tb| >= rel_floor x global max; max|Ta - Tb| / max|Tb| of the row."""
    from examples.dataset_step2_queue import table_measure
    w, at = table_measure(Ta, Tb, orders, rel_floor); return dict(rel_floor=rel_floor, worst=w, at_order_freq_index=at)


def apply_conv(T, c):
    """T'_ij = c_i T_ij / c_j (top-surface convention); c (nf, 5), non-finite c (mode absent) -> 1."""
    c = np.where(np.isfinite(c), c, 1.); return {n: T[n]*c[:, :, None]/c[:, None, :] for n in T}


def conv_table(D, d, refine, label=''):
    """Top-surface convention factors c (nf, 5) of a table mesh at its bins, with the cells and dt the split used (fillet protocol
    addendum 1, mode_conv). Also q = |u_top| / max|u| per mode (a near-zero q would make the convention itself ambiguous). Cached."""
    from examples.dataset_step2_axisym import T_PLATE
    from examples.dataset_step2_fdtables import FDIR, table_mesh
    from examples.dataset_step2_tables import LAB, geometry, tag
    from traxis import axisym_harmonic as ax, axisym_waves as aw
    fdir = FDIR/(tag(D, d, refine)+label); path = fdir/'conv_top.npz'
    if path.exists(): z = np.load(path); return z['c'], z['q']
    st = json.loads((fdir/'state.json').read_text()); freqs = np.array(st['freqs_hz']); dt = st['dt_s']
    *_, hp = geometry(D, d, refine, T_PLATE); ze = geometry(D, d, refine, T_PLATE)[3]
    m = table_mesh(D, d, refine, (ax.E_PA, ax.NU, ax.RHO), T_PLATE)
    cells = {k: aw.cell(5, hp, ze, m.lam, m.mu, m.rho, k) for k in ('lamb', 'sh')}
    c = np.full((len(freqs), 5), np.nan+0j); q = np.full((len(freqs), 5), np.nan)
    for i, f in enumerate(freqs):
        ms = aw.ModeSet(cells, hp, float(f), dt)
        for j, lab in enumerate(ms.labels):
            if lab in LAB:
                comp = 0 if ms.kind[j] == 'lamb' else 1; u = ms.prof[j][-1, comp]
                c[i, LAB.index(lab)] = u/abs(u); q[i, LAB.index(lab)] = abs(u)/np.abs(ms.prof[j][:, comp]).max()
    np.savez(path, c=c, q=q); return c, q


# ---------------------------------------------------------------------------------------------- table helpers
def _pool(workers, nnz):
    from traxis import axisym_fd as fd
    W, T = fd.layout_for(nnz, workers)
    log(f'  {fd.SOLVER}: {W} workers x {T} threads (requested <= {workers}, nnz {nnz/1e6:.2f} M, commit headroom {fd.available_commit()/1e9:.1f} GB)')
    return fd.Pool(W, fd.SOLVER, T)


def _nnz(D, d, refine=False):
    from examples.dataset_step2_axisym import T_PLATE
    from examples.dataset_step2_fdtables import table_mesh
    from traxis import axisym_harmonic as ax
    return table_mesh(D, d, refine, (ax.E_PA, ax.NU, ax.RHO), T_PLATE).system(0, defect=False).K.nnz


def shape_task(D, d, workers, *, refine=False, orders=None, clamp_half=False, label='', freqs=None, fields_orders=None):
    """One table (C1 order rule when orders is None). Fit-node fields are kept for the C9 orders of the C9 shapes, as in the
    protocol queue. Writes a per-table integrity record; a non-finite coefficient inside the propagating block is a real failure."""
    from examples.dataset_step2_fdtables import BINS, C9_ORDERS, C9_SHAPES, run_shape
    if fields_orders is None: fields_orders = C9_ORDERS if ((D, d) in C9_SHAPES and not refine and not clamp_half and not label) else ()
    pool = _pool(workers, _nnz(D, d, refine))
    try:
        sh = run_shape(D, d, refine=refine, orders=orders, clamp_half=clamp_half, pool=pool, label=label,
                       freqs=BINS if freqs is None else freqs, extra=(), fields_orders=fields_orders)
    finally:
        pool.close()
    st = sh.fstate; ords = sorted(int(k) for k in st['orders']); nonfin = []
    for n in ords:
        z = np.load(sh.fdir/f'n{n}.npz')
        for i in range(sh.nb):
            p = int(z['nprop'][i])
            for key in ('T1', 'T2'):
                if not np.all(np.isfinite(z[key][i][:p, :p])): nonfin.append(dict(order=n, f_hz=float(sh.freqs[i]), which=key))
    o = st['orders']
    rec = dict(tag=sh.tag, N=st.get('N'), orders=ords, wall_s=st.get('shape_wall_s'), dofs_full=st.get('dofs_full'), dt_s=st['dt_s'],
               max_residual=max(o[str(n)]['max_residual'] for n in ords), fallbacks=sum(o[str(n)]['fallbacks'] for n in ords),
               retries=sum(o[str(n)]['retries'] for n in ords), peak_worker_rss=max(o[str(n)]['peak_worker_rss'] for n in ords),
               layout=sorted({(o[str(n)]['workers'], o[str(n)]['threads']) for n in ords}), nonfinite_propagating=nonfin[:20],
               n_nonfinite_propagating=len(nonfin))
    jsave(RES/f'table_{sh.tag}.json', rec)
    log(f"  {sh.tag}: N {rec['N']}, orders {len(ords)}, max residual {rec['max_residual']:.1e}, fallbacks {rec['fallbacks']}, "
        f"layouts {rec['layout']}, non-finite propagating {len(nonfin)}")
    if nonfin: raise Halt(f'{sh.tag}: {len(nonfin)} non-finite coefficients inside the propagating block (first {nonfin[0]})')
    return {k: rec[k] for k in ('tag', 'N', 'wall_s', 'max_residual', 'fallbacks', 'layout')}


def load_T(tag_, which='T1'):
    from examples.dataset_step2_fdtables import FDIR
    st = json.loads((FDIR/tag_/'state.json').read_text()); orders = sorted(int(k) for k in st['orders'])
    return st, {n: np.load(FDIR/tag_/f'n{n}.npz')[which] for n in orders}


# ---------------------------------------------------------------------------------------------- check tasks
def t_C4_C7_C8(workers, shapes=None, label=''):
    """C4 (gate, <= 1e-3, judged entries of T1), C7 (flag > 1e-2) and C8 (report) for every nominal table."""
    from examples.dataset_step2_fdtables import FDIR
    from examples.dataset_step2_tables import tag
    rows = []
    for D, d in (shapes or NOMINAL):
        tg = tag(D, d)+label; st, T1 = load_T(tg, 'T1'); _, T2 = load_T(tg, 'T2'); orders = sorted(T1); fr = np.array(st['freqs_hz'])
        c4 = judged_measure(T2, T1, orders, C4_LIMIT, fr); c7 = 0.; c8 = 0.; fm = freq_max(T1, orders)
        for n in orders:
            z = np.load(FDIR/tg/f'n{n}.npz')
            for i, f in enumerate(fr):
                if not 20e3 <= f <= 480e3: continue
                p = int(z['nprop'][i]); Tm = T1[n][i][:p, :p]
                if not np.all(np.isfinite(Tm)): continue
                S = np.eye(p)+2*Tm; c7 = max(c7, float(np.linalg.norm(S.conj().T@S-np.eye(p), 2))); c8 = max(c8, float(abs(Tm-Tm.T).max()/fm[i]))
        rows.append(dict(shape=f'{D} x {d}', tag=tg, N=st.get('N'), C4=c4, C4_protocol_row_measure=row_measure(T2, T1, orders),
                         C7=c7, C7_flag=c7 > C7_FLAG, C8_rel_freq_max=c8))
        log(f"  {tg}: C4 worst {c4['worst']:.2e} over {c4['judged']} judged ({c4['over_limit']} > 1e-3; below floor, not judged: "
            f"{c4['worst_below_floor_not_judged']:.1e}), C7 {c7:.2e}, C8 {c8:.2e}")
    jsave(RES/f'C4_C7_C8{label}.json', rows)
    return [dict(tag=r['tag'], C4=r['C4']['worst'], C7=r['C7'], C8=r['C8_rel_freq_max']) for r in rows]


def t_C5(workers):
    """C5: the two highest clamped orders of 40 x 2 with half the clamp radius vs the full clamp (<= 1e-3). Reference: the half-clamp
    result; floor: 1e-3 of the frequency maximum over ALL orders of the nominal 40 x 2 table."""
    from examples.dataset_step2_tables import tag
    st, T = load_T(tag(40, 2.)); N = st['N']
    clamped = sorted(n for n in range(N+1) if st['orders'][str(n)]['clamp_r_m'] > 0)[-2:]
    shape_task(40, 2., workers, orders=clamped, clamp_half=True)
    _, Th = load_T(tag(40, 2., clamp_half=True)); fm = freq_max(T, list(range(N+1)))
    out = dict(orders=clamped, C5=judged_measure({n: T[n] for n in clamped}, {n: Th[n] for n in clamped}, clamped, C5_LIMIT,
                                                np.array(st['freqs_hz']), fmax=fm), protocol_row_measure=row_measure(T, Th, clamped))
    out['note'] = 'no judged entry: the clamped orders are below the floor at every frequency' if out['C5']['judged'] == 0 else ''
    jsave(RES/'C5.json', out); c = out['C5']
    log(f"  C5 orders {clamped}: worst {c['worst']:.2e} over {c['judged']} judged; below floor, not judged: {c['worst_below_floor_not_judged']:.1e}")
    return dict(worst=c['worst'], judged=c['judged'], passed=c['passed'])


def c9_rows(base, odd, orders, D, d):
    """C9 rows for one shape: |y900 - y1800| over [0, 850 us] relative to the record's own peak, the record's peak, and judged
    (peak >= 1e-3 x the largest peak over the C9 orders, same source). Same synthesis as dataset_step2_fdtables.c9."""
    from examples.dataset_step2_fdtables import C9_P, C9_WIN, _c9_record
    rows = []
    for n in orders:
        ze, zo = np.load(base/f'n{n}.npz'), np.load(odd/f'n{n}.npz')
        if 'Xs' not in ze.files: raise RuntimeError(f'{base.name} n={n}: cache has no fit-node fields')
        if float(ze['dt']) != float(zo['dt']) or float(ze['clamp_r']) != float(zo['clamp_r']): raise RuntimeError('dt / clamp differ between the bin sets')
        fe, fo = ze['freqs'], zo['freqs']; Se, So = ze['Xs'].astype(complex), zo['Xs'].astype(complex)
        ya, ta = _c9_record(fe, Se, C9_P[0]); f9 = np.r_[fe, fo]; o = np.argsort(f9); yb, _ = _c9_record(f9[o], np.concatenate([Se, So])[o], C9_P[1])
        w = ta <= C9_WIN; a, b = ya[w], yb[:len(ta)][w]
        for s in range(a.shape[-1]):
            pk = float(abs(b[..., s]).max()); rows.append(dict(shape=f'{D} x {d}', order=n, source=s, peak=pk, err=float(abs(a[..., s]-b[..., s]).max())))
    for r in rows:
        pmax = max(x['peak'] for x in rows if x['source'] == r['source']); r['ratio'] = r['err']/r['peak'] if r['peak'] > 0 else float('inf')
        r['ratio_rel_max_peak'] = r['err']/pmax; r['judged'] = r['peak'] >= JUDGE*pmax
    return rows


def t_C9(workers, shapes=None, orders=None, label=''):
    """C9 (amendment 5 synthesis; amendment 7 floor): <= 1e-4 for every judged (order, source) record."""
    from examples.dataset_step2_fdtables import C9_ORDERS, C9_SHAPES, FDIR, ODD1800, run_shape
    from examples.dataset_step2_tables import tag
    orders = list(orders or C9_ORDERS); rows = []
    for D, d in (shapes or C9_SHAPES):
        base = FDIR/(tag(D, d)+label); st = json.loads((base/'state.json').read_text())
        missing = [n for n in orders if str(n) not in st['orders']]
        if missing: raise RuntimeError(f'{base.name}: orders {missing} not cached')
        pool = _pool(workers, _nnz(D, d))
        try:
            sh = run_shape(D, d, orders=list(orders), pool=pool, freqs=ODD1800, extra=(), label=label+'_c9odd1800', fields_orders=orders)
        finally:
            pool.close()
        rows += c9_rows(base, sh.fdir, orders, D, d)
    j = [r for r in rows if r['judged']]
    out = dict(limit=C9_LIMIT, judge=JUDGE, rows=rows, worst_judged=max((r['ratio'] for r in j), default=0.), n_judged=len(j),
               worst_all_unfloored=max(r['ratio'] for r in rows), worst_rel_max_peak=max(r['ratio_rel_max_peak'] for r in rows))
    out['passed'] = out['worst_judged'] <= C9_LIMIT; jsave(RES/f'C9{label}.json', out)
    log(f"  C9: worst judged {out['worst_judged']:.2e} ({len(j)}/{len(rows)} records judged), unfloored {out['worst_all_unfloored']:.2e}")
    return {k: out[k] for k in ('worst_judged', 'n_judged', 'worst_all_unfloored', 'passed')}


def t_C2(D, d, workers):
    """C2: nominal vs refined (H/2, 4 layers) table, <= 0.3 % per judged entry, both in the top-surface mode convention. Orders: all
    if the refined orders project to <= 2 h from the measured order 0, otherwise the protocol subset. Records; the final gate halts."""
    from examples.dataset_step2_fdtables import FDIR
    from examples.dataset_step2_tables import tag
    st0, _ = load_T(tag(D, d)); N = st0['N']; ref = tag(D, d, refine=True); st = jload(FDIR/ref/'state.json', {})
    if '0' not in st.get('orders', {}): shape_task(D, d, workers, refine=True, orders=[0]); st = jload(FDIR/ref/'state.json')
    t0 = st['orders']['0']['wall_s']; proj = t0*(N+1)
    orders = list(range(N+1)) if proj <= C2_ALL_MAX_S else sorted({n for n in C2_SUBSET if n <= N} | {N})
    log(f'  C2 {D} x {d}: N {N}, refined order 0 took {t0:.0f} s, all orders project to {proj/3600:.2f} h -> orders {orders}')
    shape_task(D, d, workers, refine=True, orders=orders)
    _, Tc = load_T(tag(D, d)); _, Tr = load_T(ref); Tc = {n: Tc[n] for n in orders}; Tr = {n: Tr[n] for n in orders}
    cc, qc = conv_table(D, d, False); cr, qr = conv_table(D, d, True); fr = np.array(st0['freqs_hz'])
    meas = judged_measure(apply_conv(Tc, cc), apply_conv(Tr, cr), orders, C2_LIMIT, fr)
    stored = judged_measure(Tc, Tr, orders, C2_LIMIT, fr, top=0)
    flips = int(np.sum(np.isfinite(cc) & np.isfinite(cr) & (np.abs(cc-cr) > 1)))
    out = dict(shape=f'{D} x {d}', N=N, orders=orders, subset=len(orders) < N+1, C2=meas, C2_stored_convention=stored,
               convention_flips_nominal_vs_refined=flips, min_q_top=dict(nominal=float(np.nanmin(qc)), refined=float(np.nanmin(qr))),
               protocol_row_measure=row_measure(Tc, Tr, orders), note='fmax over the orders run (the subset if subset)')
    jsave(RES/f'C2_{D}x{d}.json', out)
    log(f"  C2 {D} x {d}: worst {meas['worst']:.3%} over {meas['judged']} judged, {meas['over_limit']} over 0.3 % ({(meas['frac_over'] or 0):.0%}); "
        f"median {meas['median']:.3%}; convention flips {flips}; stored-convention worst {stored['worst']:.3%}")
    return dict(worst=meas['worst'], judged=meas['judged'], over=meas['over_limit'], passed=meas['passed'], flips=flips)


def failures(label=''):
    """Every real failure on record (amendment 7): C4 / C5 / C2 judged entries over their limits or non-finite; C9 judged records."""
    bad = []
    for r in jload(RES/f'C4_C7_C8{label}.json') or []:
        if not r['C4']['passed']: bad.append(f"C4 {r['tag']}: {r['C4']['over_limit']}/{r['C4']['judged']} judged > 1e-3 (worst {r['C4']['worst']:.2e})")
    c5 = jload(RES/f'C5{label}.json')
    if c5 and not c5['C5']['passed']: bad.append(f"C5: {c5['C5']['over_limit']}/{c5['C5']['judged']} judged > 1e-3 (worst {c5['C5']['worst']:.2e})")
    c9 = jload(RES/f'C9{label}.json')
    if c9 and not c9['passed']: bad.append(f"C9: worst judged {c9['worst_judged']:.2e} > 1e-4")
    for D, d in C2_SHAPES:
        r = jload(RES/f'C2_{D}x{d}{label}.json')
        if r and not r['C2']['passed']: bad.append(f"C2 {D} x {d}: {r['C2']['over_limit']}/{r['C2']['judged']} judged > 0.3 % (worst {r['C2']['worst']:.2%})")
    return bad


def t_gate(workers, label='', expect=None):
    """Final gate: HALT.json listing every real failure. Each check is required to have run (expect = result files)."""
    for f in (expect if expect is not None else ['C4_C7_C8', 'C5', 'C9']+[f'C2_{D}x{d}' for D, d in C2_SHAPES]):
        if not (RES/f'{f}{label}.json').exists(): raise RuntimeError(f'gate: {f}{label}.json missing')
    bad = failures(label)
    if bad: raise Halt('FAIL: '+' | '.join(bad))
    return dict(passed=True)


def t_summary(workers):
    from examples.dataset_step2_tables import tag
    out = dict(tables=[jload(RES/f'table_{tag(D, d)}.json') for D, d in NOMINAL], C4_C7_C8=jload(RES/'C4_C7_C8.json'), C5=jload(RES/'C5.json'),
               C9={k: v for k, v in (jload(RES/'C9.json') or {}).items() if k != 'rows'},
               C2={f'{D}x{d}': (jload(RES/f'C2_{D}x{d}.json') or {}).get('C2') for D, d in C2_SHAPES}, failures=failures())
    jsave(RES/'summary.json', out); return dict(written=str(RES/'summary.json'))


def tasks(workers):
    T = [(f'table_{D}x{d}', lambda D=D, d=d: shape_task(D, d, workers)) for D, d in NOMINAL]
    T += [('C4_C7_C8', lambda: t_C4_C7_C8(workers)), ('C5_40x2', lambda: t_C5(workers)), ('C9_wrap', lambda: t_C9(workers))]
    T += [(f'C2_{D}x{d}', lambda D=D, d=d: t_C2(D, d, workers)) for D, d in C2_SHAPES]
    T += [('summary', lambda: t_summary(workers)), ('gate', lambda: t_gate(workers))]
    return T


# ---------------------------------------------------------------------------------------------- runner / console
def run(workers, until=None, task_list=None):
    from traxis import axisym_fd as fd
    QDIR.mkdir(parents=True, exist_ok=True); fd.LAYOUT = LAYOUT
    tl = task_list if task_list is not None else tasks(workers); names = [n for n, _ in tl]
    if until is not None and until not in names: log(f'unknown task {until}'); return 1
    if HALT.exists(): log(f'HALT.json present ({jload(HALT)["reason"]}): not starting. Inspect, then delete it to continue.'); return 2
    if STOP.exists(): STOP.unlink()
    fd.STOP_FILE = str(STOP); state = jload(STATE, {})
    jsave(RUNNER, dict(pid=os.getpid(), started=time.time(), workers=workers))
    log(f'queue start (pid {os.getpid()}, workers <= {workers}, layout {LAYOUT}, swap stop > 4 GB)' + (f', until {until}' if until else ''))
    try:
        for name, fn in tl:
            if state.get(name, {}).get('status') == 'done': continue
            log(f'TASK {name}: start'); t0 = time.time(); state[name] = dict(status='running', started=t0); jsave(STATE, state)
            try:
                res = fn()
            except fd.StopRequested:
                state[name]['status'] = 'stopped'; jsave(STATE, state); log(f'TASK {name}: stopped on request (cached orders kept)'); return 0
            except fd.SwapLimit as e:
                state[name]['status'] = 'stopped'; jsave(STATE, state); log(f'TASK {name}: STOPPED, {e}'); return 3
            except Halt as e:
                state[name]['status'] = 'halted'; jsave(STATE, state); jsave(HALT, dict(task=name, reason=str(e), time=time.time()))
                log(f'TASK {name}: HALT, {e}'); return 2
            except Exception as e:
                state[name].update(status='error', error=repr(e)); jsave(STATE, state); log(f'TASK {name}: ERROR {e!r}\n{traceback.format_exc()}'); return 1
            state[name] = dict(status='done', started=t0, wall_s=time.time()-t0, result=res); jsave(STATE, state)
            log(f'TASK {name}: done in {(time.time()-t0)/60:.1f} min')
            if name == until: log(f'stopped after {until} (--until); run again to continue'); return 0
        log('queue finished'); return 0
    finally:
        if RUNNER.exists(): RUNNER.unlink()


def status():
    from traxis import axisym_fd as fd
    import psutil
    state = jload(STATE, {}); names = [n for n, _ in tasks(1)]; r = jload(RUNNER); alive = bool(r) and psutil.pid_exists(r['pid'])
    print(f'runner: {"RUNNING pid "+str(r["pid"]) if alive else "not running"}   swap {fd.swap_used()/1e9:.2f} GB (stop > 4)   '
          f'commit headroom {fd.available_commit()/1e9:.1f} GB   STOP file {"present" if STOP.exists() else "absent"}   HALT {"PRESENT" if HALT.exists() else "none"}')
    print(f"tasks done {sum(state.get(n, {}).get('status') == 'done' for n in names)}/{len(names)}")
    nxt = next((m for m in names if state.get(m, {}).get('status') != 'done'), None)
    for n in names:
        s = state.get(n, {}); st = s.get('status', 'pending')
        extra = f"{s['wall_s']/60:.1f} min" if 'wall_s' in s else (f"since {datetime.datetime.fromtimestamp(s['started']):%H:%M}" if st == 'running' else '')
        if st != 'pending' or n == nxt: print(f'  {st:8s} {n} {extra}')


def console():
    try:
        while True:
            os.system('cls' if os.name == 'nt' else 'clear'); status(); print('\n--- queue.log (last 25 lines) ---')
            if LOG.exists(): print(''.join(LOG.read_text(encoding='utf-8').splitlines(True)[-25:]))
            print('\n(Ctrl+C leaves the console; the queue keeps running. Safe stop: python -m examples.dataset_step2_tables_queue stop)'); time.sleep(30)
    except KeyboardInterrupt:
        pass


def plan():
    proj = (jload(RES/'projection.json', {}) or {}).get('projection_s', {}); state = jload(STATE, {}); tot = rem = 0.
    for i, (n, _) in enumerate(tasks(1)):
        st = state.get(n, {}).get('status', 'pending'); p = proj.get(n); tot += p or 0; rem += (p or 0) if st != 'done' else 0
        print(f'{i:2d} {n:16s} {st:8s}' + (f'   ~{p/3600:.2f} h' if p else ''))
    print(f'projected total ~{tot/3600:.2f} h, remaining ~{rem/3600:.2f} h (estimate: {RES/"projection.json"})')


# ---------------------------------------------------------------------------------------------- dry run
def _gate_unit():
    """Synthetic checks of the gate logic (no solves)."""
    rng = np.random.default_rng(0); nf = 4; orders = [0, 1]
    B = {n: (rng.standard_normal((nf, 5, 5))+1j*rng.standard_normal((nf, 5, 5)))*(1. if n == 0 else 1e-2) for n in orders}
    B[1][:, 4, 4] = 1e-6                                       # far below the floor
    A = {n: B[n]*(1+1e-5) for n in orders}; A[1][:, 4, 4] = 5e-6   # 400 % error, below the floor: must not fail
    r = {}
    r['below_floor_ignored'] = judged_measure(A, B, orders, 1e-3)['passed'] is True
    A2 = {n: A[n].copy() for n in orders}; A2[0][2, 0, 0] *= 1.01   # 1 % on a judged entry: must fail
    m = judged_measure(A2, B, orders, 1e-3); r['judged_over_limit_fails'] = (m['passed'] is False and m['over_limit'] == 1
                                                                          and m['worst_entries'][0]['order'] == 0 and m['worst_entries'][0]['i'] == 0)
    A3 = {n: A[n].copy() for n in orders}; A3[0][1, 2, 2] = np.nan     # non-finite where the reference is judged: must fail
    r['nonfinite_judged_fails'] = judged_measure(A3, B, orders, 1e-3)['passed'] is False
    B4 = {n: B[n].copy() for n in orders}; B4[0][3, 3, :] = np.nan; B4[0][3, :, 3] = np.nan   # non-propagating mode: not judged
    A4 = {n: A[n].copy() for n in orders}; A4[0][3, 3, :] = np.nan; A4[0][3, :, 3] = np.nan
    r['nonpropagating_excluded'] = judged_measure(A4, B4, orders, 1e-3)['passed'] is True
    c = np.ones((nf, 5), complex); c[:, 1] = -1                 # an A0 sign flip in one mesh: the convention must undo it
    Af = {n: B[n]*c[:, :, None]/c[:, None, :] for n in orders}
    r['flip_without_conv_fails'] = judged_measure(Af, B, orders, 3e-3)['passed'] is False
    r['flip_with_conv_passes'] = judged_measure(apply_conv(Af, c), B, orders, 3e-3)['passed'] is True
    return r


def dryrun(workers=12):
    """Tiny dry run in outputs/dataset-step2/queue_tables_dry with the queue's own runner and task functions:
    (1) gate logic on synthetic data; (2) preflight of every table and refined mesh (build, nnz, layout, cache state);
    (3) 30 x 1.5 orders 0 and 8 at all 404 bins (label _dry7; order 0 keeps fit-node fields), a stop request, resume, re-run skip;
    (4) C4/C7/C8, the C9 synthesis and the mode convention on that data; (5) per-order timing -> projection.json."""
    global QDIR, LOG, STATE, STOP, HALT, RUNNER
    import shutil
    from examples.dataset_step2_fdtables import FDIR
    from examples.dataset_step2_tables import tag
    from traxis import axisym_fd as fd
    out = dict(gate_unit=_gate_unit()); print('gate logic:', out['gate_unit'], flush=True)
    if not all(out['gate_unit'].values()): raise SystemExit('gate logic FAILED')
    pre = []; fd.LAYOUT = LAYOUT
    for item in [(D, d, False) for D, d in NOMINAL]+[(D, d, True) for D, d in C2_SHAPES]:
        D, d, ref = item; t0 = time.time(); nnz = _nnz(D, d, ref); W, T = fd.layout_for(nnz, workers); st = jload(FDIR/tag(D, d, ref)/'state.json', {})
        pre.append(dict(tag=tag(D, d, ref), nnz=nnz, layout=[W, T], cached_orders=sorted(int(k) for k in st.get('orders', {})), build_s=time.time()-t0))
    out['preflight'] = pre; print('preflight:', *[f"{p['tag']}: nnz {p['nnz']/1e6:.2f} M, layout {p['layout']}, cached {p['cached_orders']}" for p in pre], sep='\n  ', flush=True)
    real = (QDIR, LOG, STATE, STOP, HALT, RUNNER); QDIR = OUT/'queue_tables_dry'; shutil.rmtree(QDIR, ignore_errors=True)
    LOG, STATE, STOP, HALT, RUNNER = (QDIR/x for x in ('queue.log', 'tasks.json', 'STOP', 'HALT.json', 'runner.json'))
    for t in ('D30_d1.5_dry7', 'D30_d1.5_dry7_c9odd1800'): shutil.rmtree(FDIR/t, ignore_errors=True)
    try:
        mini = lambda n: (f'table_dry_n{n}', lambda: shape_task(30, 1.5, workers, orders=[n], label='_dry7', fields_orders=[0]))
        tl = [mini(0), ('user_stop', lambda: STOP.write_text('stop') and {}), mini(8),
              ('C4_C7_C8_dry', lambda: t_C4_C7_C8(workers, shapes=[(30, 1.5)], label='_dry7')),
              ('C9_dry', lambda: t_C9(workers, shapes=[(30, 1.5)], orders=[0], label='_dry7')),
              ('gate_dry', lambda: t_gate(workers, label='_dry7', expect=['C4_C7_C8', 'C9']))]
        t0 = time.time(); r1 = run(workers, task_list=tl); s1 = jload(STATE); w1 = time.time()-t0
        tl[1] = ('user_stop', lambda: {})
        t0 = time.time(); r2 = run(workers, task_list=tl); s2 = jload(STATE); w2 = time.time()-t0
        halt2 = jload(HALT); r3 = run(workers, task_list=tl)  # must refuse to start while HALT.json exists
        HALT.unlink()                                          # 'the user decided': the gate runs again, done tasks are skipped
        t0 = time.time(); r4 = run(workers, task_list=tl); w4 = time.time()-t0; s4 = jload(STATE)
        names = [n for n, _ in tl]
        out['mechanics'] = dict(stop_mid_run=dict(exit=r1, statuses={k: s1.get(k, {}).get('status') for k in names}, s=w1),
                                resume=dict(exit=r2, statuses={k: s2.get(k, {}).get('status') for k in names}, s=w2, halt=halt2),
                                restart_with_halt_refused=dict(exit=r3),
                                rerun_after_halt_removed=dict(exit=r4, s=w4, statuses={k: s4.get(k, {}).get('status') for k in names}))
        print('mechanics:', out['mechanics'], flush=True)
        stt = jload(FDIR/'D30_d1.5_dry7'/'state.json'); o = stt['orders']
        out['order_timing'] = {n: dict(wall_s=o[n]['wall_s'], split_s=o[n]['split_s'], workers=o[n]['workers'], threads=o[n]['threads'],
                                       peak_worker_rss=o[n]['peak_worker_rss'], max_residual=o[n]['max_residual']) for n in o}
        t0 = time.time(); c, q = conv_table(30, 1.5, False, '_dry7'); out['conv'] = dict(s=time.time()-t0, min_q_top=float(np.nanmin(q)),
                                                                                       negative_factors=int(np.sum(np.real(c) < 0)), max_abs_imag=float(np.nanmax(abs(c.imag))))
        print('convention:', out['conv'], flush=True)
        out['C9_dry'] = {k: v for k, v in jload(RES/'C9_dry7.json').items()}
        out['dry_log_tail'] = LOG.read_text(encoding='utf-8').splitlines()[-12:]
    finally:
        QDIR, LOG, STATE, STOP, HALT, RUNNER = real
    # projection: protocol v5 per-table estimate scaled by the measured 404-bin order (n = 8) vs the v5 per-order basis at 30 x 1.5
    v5 = json.loads((DOCS/'fd_pilot_v5.json').read_text())['projection']; per_v5 = v5['table_30x1.5']/(25+4)
    meas = out['order_timing']['8']['wall_s']; k = meas/per_v5; proj = {}
    for n, _ in tasks(1):                         # task names match the v5 keys (table_20x0.75, C2_40x2.0, ...) except C4_C7_C8
        proj[n] = v5[n]*k if n in v5 else 60.     # C4_C7_C8, summary, gate: analysis only (no solves)
    out['projection'] = dict(per_order_v5_basis_s=per_v5, measured_n8_s=meas, scale=k, projection_s=proj,
                             tables_h=sum(v for n, v in proj.items() if n.startswith('table_'))/3600, total_h=sum(proj.values())/3600,
                             basis='fd_pilot_v5.json per task x (measured 404-bin order n=8 at 30 x 1.5 / v5 per-order basis 1607 s / 29 orders); '
                                   'C4/C7/C8, summary and gate: 60 s each (analysis only)')
    jsave(RES/'projection.json', out['projection']); jsave(RES/'dryrun.json', out)
    print(f"projection: tables {out['projection']['tables_h']:.2f} h, whole queue {out['projection']['total_h']:.2f} h (scale {k:.3f})", flush=True)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['run', 'console', 'status', 'stop', 'plan', 'dryrun'])
    p.add_argument('--workers', type=int, default=12); p.add_argument('--until', default=None, help='stop after this task (e.g. C9_wrap)')
    a = p.parse_args()
    if a.cmd == 'run': sys.exit(run(a.workers, a.until))
    elif a.cmd == 'dryrun': dryrun(a.workers)
    elif a.cmd == 'console': console()
    elif a.cmd == 'status': status()
    elif a.cmd == 'stop': QDIR.mkdir(parents=True, exist_ok=True); STOP.write_text('stop'); print('STOP requested: the runner exits before its next solve batch.')
    elif a.cmd == 'plan': plan()
