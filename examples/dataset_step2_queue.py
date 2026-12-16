"""Long-run queue for dataset step 2 (protocol amendments 1, 2, 4, 5 and 6). Resumable; NOT launched automatically.

python -m examples.dataset_step2_queue run [--workers 10] [--start-at TASK]   # run from the first unfinished task (resumes after a stop/restart)
python -m examples.dataset_step2_queue console              # debug console: status + log tail every 30 s (Ctrl+C leaves it, queue keeps running)
python -m examples.dataset_step2_queue status               # one status print
python -m examples.dataset_step2_queue stop                 # safe stop: the runner exits before its next solve batch (<= ~2 min)
python -m examples.dataset_step2_queue plan                 # task list + projected wall time (from the pilot)

Files: outputs/dataset-step2/queue/{queue.log, tasks.json (state), STOP, HALT.json, runner.json}.
Resumability: every order of every shape / round model is an atomically written cache file; a task is marked done
only after its result is written; a re-run skips done tasks and cached orders. A failed fixed check writes HALT.json
and stops the queue (remove HALT.json only after deciding how to proceed). Swap use > 4 GB stops the queue (amendment 2).
Solver: MKL PARDISO (amendment 4). Workers x threads per task: the pilot's best layout (fd_pilot_v4.json), reduced to the
commit headroom (axisym_fd.layout_for). Amendment 5: 900 us bins; the last three tasks (wandowski_LF / _HF GPU runs,
wandowski_analyse) are not interruptible mid-run: a stop request takes effect before the next one starts (<= ~5 min).
"""
import argparse
import datetime
import json
import math
import os
import sys
import time
import traceback

import numpy as np

from examples.dataset_step2_axisym import DOCS, OUT

QDIR = OUT/'queue'; LOG = QDIR/'queue.log'; STATE = QDIR/'tasks.json'; STOP = QDIR/'STOP'; HALT = QDIR/'HALT.json'; RUNNER = QDIR/'runner.json'
NOMINAL = [(D, d) for D in (20, 30, 40) for d in (.75, 1.5, 2.)]
C2_SHAPES = [(20, .75), (40, 2.)]
C2_LIMIT, C4_LIMIT, C5_LIMIT, C7_FLAG = 3e-3, 1e-3, 1e-3, 1e-2
C2_SUBSET = (0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 26, 32)


def log(msg):
    QDIR.mkdir(parents=True, exist_ok=True); line = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}'
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as fh: fh.write(line+'\n')


def jload(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def jsave(p, obj):
    from traxis import axisym_fd as fd
    QDIR.mkdir(parents=True, exist_ok=True)
    fd.atomic_text(p, json.dumps(obj, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o) if isinstance(o, np.floating) else str(o)))


class Halt(Exception):
    pass


# ---------------------------------------------------------------------------------------------- table helpers
def _pool(workers, nnz):
    from traxis import axisym_fd as fd
    W, T = fd.layout_for(nnz, workers)
    log(f'  {fd.SOLVER}: {W} workers x {T} threads (requested <= {workers}, nnz {nnz/1e6:.2f} M, commit headroom {fd.available_commit()/1e9:.1f} GB)')
    return fd.Pool(W, fd.SOLVER, T)


def _shape_nnz(D, d, refine=False, material=None, T=None):
    from examples.dataset_step2_fdtables import table_mesh
    from examples.dataset_step2_axisym import T_PLATE
    from traxis import axisym_harmonic as ax
    m = table_mesh(D, d, refine, material or (ax.E_PA, ax.NU, ax.RHO), T or T_PLATE); return m.system(0, defect=False).K.nnz


def shape_task(D, d, workers, *, refine=False, orders=None, clamp_half=False, label='', freqs=None, extra=None):
    from examples.dataset_step2_fdtables import C9_ORDERS, C9_SHAPES
    from examples.dataset_step2_fdtables import BINS, run_shape
    pool = _pool(workers, _shape_nnz(D, d, refine))
    try:
        sh = run_shape(D, d, refine=refine, orders=orders, clamp_half=clamp_half, pool=pool, label=label,
                       freqs=BINS if freqs is None else freqs, extra=() if extra is None else extra,
                       fields_orders=C9_ORDERS if ((D, d) in C9_SHAPES and not refine and not clamp_half and not label) else ())
    finally:
        pool.close()
    return dict(tag=sh.tag, N=sh.fstate.get('N'), orders=sorted(int(k) for k in sh.fstate['orders']), wall_s=sh.fstate.get('shape_wall_s'))


def load_T(tag, which='T1'):
    from examples.dataset_step2_fdtables import FDIR
    st = json.loads((FDIR/tag/'state.json').read_text()); orders = sorted(int(k) for k in st['orders'])
    return st, {n: np.load(FDIR/tag/f'n{n}.npz')[which] for n in orders}


def table_measure(Ta, Tb, orders, rel_floor=1e-4):
    """Protocol C2 measure: over orders and frequencies where max|T_n(f)| >= rel_floor x the global max of Tb:
    max_ij |Ta - Tb| / max_ij |Tb| (worst over (n, f))."""
    gmax = max(np.nanmax(abs(Tb[n])) for n in orders); worst = 0.; at = None
    for n in orders:
        for i in range(Tb[n].shape[0]):
            mb = np.nanmax(abs(Tb[n][i]))
            if not np.isfinite(mb) or mb < rel_floor*gmax: continue
            r = float(np.nanmax(abs(Ta[n][i]-Tb[n][i]))/mb)
            if r > worst: worst, at = r, (n, i)
    return worst, at


def nominal_N(D, d):
    from examples.dataset_step2_tables import tag
    st, _ = load_T(tag(D, d)); return st['N']


# ---------------------------------------------------------------------------------------------- tasks
def _rf_period():
    from examples.dataset_step2b_rf import accepted_period
    P = accepted_period()
    if P is None: raise Halt('check (b): validation V1 of the real-frequency synthesis has not passed (amendment 4, section 5): '
                             'the complex-frequency route (1200 kHz, W4) applies and is not prepared in this queue')
    return P


def t_checkb_round(variant, workers):
    """Round model, healthy, orders to the incident rule, real-frequency synthesis, W4 (amendment 4)."""
    from examples.dataset_step2b_accuracy import axi_mesh_variant, VARIANTS
    from examples.dataset_step2b_rf import ModelRF
    P = _rf_period(); pool = _pool(workers, axi_mesh_variant(*VARIANTS[variant]).system(0, defect=False).K.nnz)
    try:
        res = ModelRF(variant, pool, P).run_rule('healthy', 'healthy')
    finally:
        pool.close()
    return res


def t_checkb_decide_v6(workers):
    """Amendment 6: the fixed rule with a minimum size: if BOTH refinement changes are below 10 % of the check (b) limits
    (envelope < 3e-4, phase < 2e-4 periods) the step passes. Writes check_b_decision_v6.json (the v1 halt stays on record)."""
    from examples.dataset_step2b_rf import FLOOR_V6, decide
    _rf_period(); dec = decide(out='check_b_decision_v6.json', floor=FLOOR_V6)['decision']
    if not dec['below_floor'] and dec['less_accurate'] == '3D':
        raise Halt('check (b): the 3D slab is the less accurate model and a change is above the amendment 6 floor: STOP')
    return dec


def t_checkb_compare_v6(workers):
    """Amendment 6: the check (b) comparison (round model vs the same 3D records; envelope <= 0.3 %, phase <= 0.002 periods,
    every judged scattered channel). Below the floor: the unrefined round model A0; otherwise (round less accurate): A3.
    A FAIL is recorded here and stops the work at the table gate (gate_tables), before any table."""
    from examples.dataset_step2b_accuracy import axi_mesh_variant, VARIANTS
    from examples.dataset_step2b_rf import rerun
    from traxis import axisym_fd as fd
    _rf_period(); dec = jload(DOCS/'check_b_decision_v6.json')['decision']
    if dec.get('below_floor'): v = 'A0'
    elif dec['less_accurate'] == 'round': v = 'A3'
    else: raise Halt('decision v6 is STOP: no comparison')
    W, T = fd.layout_for(axi_mesh_variant(*VARIANTS[v]).system(0, defect=False).K.nnz, workers)
    out = rerun([str(W), str(T)], v, 'check_b_compare_v6.json')
    log(f"  check (b) comparison ({v}): {'PASS' if out['all_pass'] else 'FAIL'}, worst envelope {out['worst_envelope']:.4%}, phase {out['worst_phase_periods']:.5f}")
    return dict(variant=v, all_pass=out['all_pass'], worst_envelope=out['worst_envelope'], worst_phase=out['worst_phase_periods'], judged=out['judged_channels'])


def diligent_trimmed_args(which):
    """Amendment 6: experiment holes 30/40/50 mm at the nominal 50 % depth (1.5 mm); FE: the 72 mm hole only (Stage 1 fixed rule)."""
    from examples.dataset_step2_fd_diligent import shape_args
    if which == 'exp': return [a for a in shape_args('exp') if abs(a[1]-1.5) < 1e-9]
    return [a for a in shape_args('fe') if a[0] == 72]


def t_diligent_trimmed(which, workers):
    from examples.dataset_step2_fd_diligent import MAT
    from examples.dataset_step2_fdtables import run_shape
    args = diligent_trimmed_args(which)
    for D, d, T, fb, fx, frule in args:
        pool = _pool(workers, _shape_nnz(D, d, material=MAT, T=T))
        try:
            run_shape(D, d, material=MAT, T=T, pool=pool, rule_f=frule, rule='s0s0', freqs=fb, extra=fx)
        finally:
            pool.close()
    return dict(shapes=[f'{a[0]} x {a[1]}' for a in args])


def t_diligent_analyse_trimmed(workers):
    """Amendment 6: verdicts per protocol 2d (unchanged limits). FE gate value: every judged 72 mm point PASS (>= 1 judged).
    The experiment comparison is reported only (no gate)."""
    from examples.dataset_step2_fd_diligent import analyse
    r = analyse(depths=(.5,), fe_holes=(72,), out='diligent_fd_trimmed_v6.json')
    judged = [x for x in r['fe'] if x['verdict'] in ('PASS', 'FAIL')]
    fe_pass = bool(judged) and all(x['verdict'] == 'PASS' for x in judged)
    gate = dict(fe_judged=len(judged), fe_pass=fe_pass, exp_counts_50pct=r['exp'][0]['counts'], fe_counts=r['fe_counts'])
    jsave(DOCS/'diligent_trimmed_gate_v6.json', gate); log(f"  Diligent FE 72 mm: {'PASS' if fe_pass else 'FAIL'} ({r['fe_counts']}); experiment 50 %: {gate['exp_counts_50pct']}")
    return gate


def t_gate_tables(workers):
    """Amendment 6 gate (kept for the table run; NOT in this run's queue): tables start only if the check (b) comparison
    and the Diligent FE (72 mm) comparison both pass."""
    cb = jload(DOCS/'check_b_compare_v6.json'); dg = jload(DOCS/'diligent_trimmed_gate_v6.json'); bad = []
    if not cb or not cb.get('all_pass'): bad.append('check (b) comparison')
    if not dg or not dg.get('fe_pass'): bad.append('Diligent FE 72 mm')
    if bad: raise Halt(f'table gate: {", ".join(bad)} did not pass: no table work')
    return dict(passed=True)


def t_stop_v6(workers):
    log('  STOP (amendment 6): tables, C2, C5, C4/C7/C8, C9, the other Diligent shapes and the tolerance grid stay pending; '
        'wait for the user before any table work'); return dict(stop=True)


def t_checkb_decide(workers):
    from examples.dataset_step2b_rf import decide
    _rf_period(); res = decide(); dec = res['decision']
    if dec['less_accurate'] == '3D': raise Halt('check (b): the 3D slab is the less accurate model (source-matched refinement, W4): STOP (affects the main solver)')
    return dec


def t_checkb_rerun(workers):
    from examples.dataset_step2b_accuracy import axi_mesh_variant, VARIANTS
    from examples.dataset_step2b_rf import rerun
    from traxis import axisym_fd as fd
    _rf_period(); dec = jload(DOCS/'check_b_decision_v4.json')['decision']
    if dec['less_accurate'] != 'round': raise Halt('decision is not "round": no re-run')
    W, T = fd.layout_for(axi_mesh_variant(*VARIANTS['A3']).system(0, defect=False).K.nnz, workers)
    out = rerun([str(W), str(T)], 'A3')
    if not out['all_pass']: raise Halt(f"check (b) re-run FAIL: worst envelope {out['worst_envelope']:.4%}, phase {out['worst_phase_periods']:.5f}")
    return dict(worst_envelope=out['worst_envelope'], worst_phase=out['worst_phase_periods'], judged=out['judged_channels'])


def t_C9(workers):
    from examples.dataset_step2_fdtables import c9
    pool = _pool(workers, _shape_nnz(40, 2.))
    try:
        out = c9(pool)
    finally:
        pool.close()
    if not out['passed']: raise Halt(f"C9 (period wrap) FAIL: {out['worst']:.2e} > 1e-4")
    return dict(worst=out['worst'])


def t_C2(D, d, workers):
    from examples.dataset_step2_tables import tag
    N = nominal_N(D, d); ref = tag(D, d, refine=True)
    from examples.dataset_step2_fdtables import FDIR
    st = jload(FDIR/ref/'state.json', {}); done = st.get('orders', {})
    if '0' not in done: shape_task(D, d, workers, refine=True, orders=[0]); st = jload(FDIR/ref/'state.json')
    t0 = st['orders']['0']['wall_s']; proj = t0*(N+1)
    orders = list(range(N+1)) if proj <= 2*3600 else sorted({n for n in C2_SUBSET if n <= N} | {N})
    log(f'  C2 {D} x {d}: N {N}, refined order 0 took {t0:.0f} s, all orders project to {proj/3600:.2f} h -> orders {orders}')
    shape_task(D, d, workers, refine=True, orders=orders)
    _, Tc = load_T(tag(D, d)); _, Tr = load_T(ref); worst, at = table_measure(Tc, Tr, orders)
    out = dict(shape=f'{D} x {d}', N=N, orders=orders, subset=len(orders) < N+1, worst=worst, at_order_freq_index=at, limit=C2_LIMIT, passed=worst <= C2_LIMIT)
    jsave(DOCS/f'C2_fd_{D}x{d}.json', out)
    if not out['passed']: raise Halt(f'C2 FAIL {D} x {d}: {worst:.4%} > 0.3 %')
    return out


def t_C5(workers):
    from examples.dataset_step2_tables import tag
    st, T = load_T(tag(40, 2.)); N = st['N']
    clamped = sorted(n for n in range(N+1) if st['orders'][str(n)]['clamp_r_m'] > 0)[-2:]
    shape_task(40, 2., workers, orders=clamped, clamp_half=True)
    _, Th = load_T(tag(40, 2., clamp_half=True)); worst, at = table_measure(T, Th, clamped)
    out = dict(orders=clamped, worst=worst, at=at, limit=C5_LIMIT, passed=worst <= C5_LIMIT); jsave(DOCS/'C5_fd.json', out)
    if not out['passed']: raise Halt(f'C5 FAIL: {worst:.2e}')
    return out


def t_table_checks(workers):
    """C4 (fixed, <= 1e-3), C7 and C8 (report) for every nominal table."""
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_fdtables import FDIR
    rows = []
    for D, d in NOMINAL:
        st, T1 = load_T(tag(D, d), 'T1'); _, T2 = load_T(tag(D, d), 'T2'); N = st['N']; orders = list(range(N+1))
        c4, at = table_measure(T2, T1, orders); fr = np.array(st['freqs_hz']); c7 = 0.; c8 = 0.
        for n in orders:
            z = np.load(FDIR/tag(D, d)/f'n{n}.npz'); gm = np.nanmax(abs(T1[n]))
            for i, f in enumerate(fr):
                if not 20e3 <= f <= 480e3: continue
                p = int(z['nprop'][i]); Tm = T1[n][i][:p, :p]
                if not np.all(np.isfinite(Tm)): continue
                S = np.eye(p)+2*Tm; c7 = max(c7, float(np.linalg.norm(S.conj().T@S-np.eye(p), 2)))
                c8 = max(c8, float(abs(Tm-Tm.T).max()/gm))
        rows.append(dict(shape=f'{D} x {d}', N=N, C4=c4, C4_pass=c4 <= C4_LIMIT, C7=c7, C7_flag=c7 > C7_FLAG, C8=c8))
        log(f'  {D} x {d}: N {N}, C4 {c4:.2e}, C7 {c7:.2e}, C8 {c8:.2e}')
    jsave(DOCS/'tables_fd_checks.json', rows)
    bad = [r for r in rows if not r['C4_pass']]
    if bad: raise Halt(f"C4 FAIL: {[r['shape'] for r in bad]}")
    return rows


def t_diligent(which, workers):
    from examples.dataset_step2_fd_diligent import MAT, shape_args
    from examples.dataset_step2_fdtables import run_shape
    for D, d, T, fb, fx, frule in shape_args(which):
        pool = _pool(workers, _shape_nnz(D, d, material=MAT, T=T))
        try:
            run_shape(D, d, material=MAT, T=T, pool=pool, rule_f=frule, rule='s0s0', freqs=fb, extra=fx)
        finally:
            pool.close()
    return dict(shapes=len(shape_args(which)))


def t_diligent_analyse(workers):
    from examples.dataset_step2_fd_diligent import analyse
    r = analyse(); return dict(exp=[e['counts'] for e in r['exp']], fe=r['fe_counts'])


def t_wandowski_run(which):
    """Amendment 5: GPU run of the truncated Wandowski half model (LF ~5 min, HF ~4 min); not interruptible mid-run, the
    stop file is honoured before it starts."""
    from traxis import axisym_fd as fd
    from examples.dataset_step2_wandowski import WDIR, run
    fd.stop_check(); run(which); m = json.loads((WDIR/f'{which}.json').read_text())
    return dict(dofs=m['solver']['dofs'], steps=m['steps'], dt_s=m['dt_s'], wall_s=m['wall_s'])


def t_wandowski_analyse():
    """Amendment 5: comparison against the raw measured signals (3 % arrival limit). Last task: a FAIL is recorded, not halted on."""
    from examples.dataset_step2_wandowski import analyse
    return analyse()['summary']


def tol_shapes():
    out = []
    for D, d in NOMINAL: out += [(D, d, round(D+.2, 4), d), (D, d, D, round(d+.1, 4))]
    return out+[(30, 1.5, 29.8, 1.5)]


def t_tolerance(D0, d0, D, d, workers):
    from examples.dataset_step2_fdtables import BINS
    N = nominal_N(D0, d0); return shape_task(D, d, workers, orders=list(range(N+1)), freqs=BINS, extra=())     # amendment 5: all 404 bins


def t_tolerance_report(workers):
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_fdtables import BINS
    sel = np.arange(len(BINS)); rows = []
    for D, d in NOMINAL:
        st, T0 = load_T(tag(D, d)); N = st['N']; orders = list(range(N+1)); T0s = {n: T0[n][sel] for n in orders}
        r = dict(shape=f'{D} x {d}')
        for key, (Dx, dx, step) in dict(dD=(round(D+.2, 4), d, .2), dd=(D, round(d+.1, 4), .1)).items():
            _, Tx = load_T(tag(Dx, dx)); w, at = table_measure(Tx, T0s, orders); r[key+'_rel_change'] = w; r[key+'_per_mm'] = w/step
        r['spread_pm0.1mm'] = max(r['dD_per_mm'], r['dd_per_mm'])*.1; rows.append(r)
    st, T0 = load_T(tag(30, 1.5)); orders = list(range(st['N']+1)); T0s = {n: T0[n][sel] for n in orders}
    _, Tp = load_T(tag(30.2, 1.5)); _, Tm = load_T(tag(29.8, 1.5))
    one, _ = table_measure(Tp, T0s, orders); cen, _ = table_measure(Tp, Tm, orders)
    out = dict(rows=rows, linearity=dict(one_sided_rel_change=one, central_rel_change_over_0p4mm=cen, ratio=(one/.2)/(cen/.4) if cen else None))
    jsave(DOCS/'tolerance_grid_fd.json', out); return out['linearity']


def tasks(workers):
    """Amendment 6 run (the user's order): check (b) -> trimmed Diligent -> Wandowski -> STOP."""
    T = []
    for v in ('A0', 'A1', 'A2'): T.append((f'checkb_incident_{v}', lambda v=v: t_checkb_round(v, workers)))
    T.append(('checkb_decide_v6', lambda: t_checkb_decide_v6(workers)))
    T.append(('checkb_compare_v6', lambda: t_checkb_compare_v6(workers)))
    T.append(('diligent_exp_50pct', lambda: t_diligent_trimmed('exp', workers))); T.append(('diligent_fe_D72', lambda: t_diligent_trimmed('fe', workers)))
    T.append(('diligent_analyse_trimmed', lambda: t_diligent_analyse_trimmed(workers)))
    for w in ('LF', 'HF'): T.append((f'wandowski_{w}', lambda w=w: t_wandowski_run(w)))
    T.append(('wandowski_analyse', t_wandowski_analyse))
    T.append(('STOP_before_tables', lambda: t_stop_v6(workers)))
    return T


def pending_tasks(workers):
    """Amendment 6: kept for later, NOT run by this queue (the user decides before any table work). gate_tables first."""
    T = [('gate_tables', lambda: t_gate_tables(workers))]
    for D, d in NOMINAL: T.append((f'table_{D}x{d}', lambda D=D, d=d: shape_task(D, d, workers)))
    for D, d in C2_SHAPES: T.append((f'C2_{D}x{d}', lambda D=D, d=d: t_C2(D, d, workers)))
    T.append(('C5_40x2', lambda: t_C5(workers))); T.append(('tables_C4_C7_C8', lambda: t_table_checks(workers))); T.append(('C9_wrap', lambda: t_C9(workers)))
    T.append(('diligent_exp', lambda: t_diligent('exp', workers))); T.append(('diligent_fe', lambda: t_diligent('fe', workers)))
    T.append(('diligent_analyse', lambda: t_diligent_analyse(workers)))
    for D0, d0, D, d in tol_shapes(): T.append((f'tol_{D}x{d}', lambda a=(D0, d0, D, d): t_tolerance(*a, workers)))
    T.append(('tolerance_report', lambda: t_tolerance_report(workers)))
    return T


# ---------------------------------------------------------------------------------------------- runner / console
def run(workers, start_at=None, task_list=None):
    from traxis import axisym_fd as fd
    QDIR.mkdir(parents=True, exist_ok=True)
    pv = jload(DOCS/'fd_pilot_v4.json', {})
    if pv.get('best_layout'): fd.LAYOUT = tuple(pv['best_layout'])
    tl = task_list if task_list is not None else tasks(workers); names = [n for n, _ in tl]
    if start_at is not None and start_at not in names: log(f'unknown task {start_at}'); return 1
    skip = set(names[:names.index(start_at)]) if start_at else set()
    if HALT.exists(): log(f'HALT.json present ({jload(HALT)["reason"]}): not starting. Inspect, then delete it to continue.'); return 2
    if STOP.exists(): STOP.unlink()
    fd.STOP_FILE = str(STOP); state = jload(STATE, {})
    jsave(RUNNER, dict(pid=os.getpid(), started=time.time(), workers=workers))
    log(f'queue start (pid {os.getpid()}, workers <= {workers})')
    try:
        for name, fn in tl:
            if state.get(name, {}).get('status') == 'done': continue
            if name in skip: log(f'TASK {name}: skipped this run (--start-at {start_at}); stays pending'); continue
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
        log('queue finished'); return 0
    finally:
        if RUNNER.exists(): RUNNER.unlink()


def status():
    from traxis import axisym_fd as fd
    import psutil
    state = jload(STATE, {}); names = [n for n, _ in tasks(1)]; r = jload(RUNNER)
    alive = bool(r) and psutil.pid_exists(r['pid'])
    print(f'runner: {"RUNNING pid "+str(r["pid"]) if alive else "not running"}   swap {fd.swap_used()/1e9:.2f} GB (stop > 4)   '
          f'commit headroom {fd.available_commit()/1e9:.1f} GB   STOP file {"present" if STOP.exists() else "absent"}   HALT {"PRESENT" if HALT.exists() else "none"}')
    done = sum(state.get(n, {}).get('status') == 'done' for n in names); print(f'tasks done {done}/{len(names)}')
    for n in names:
        s = state.get(n, {}); st = s.get('status', 'pending')
        extra = f"{s['wall_s']/60:.1f} min" if 'wall_s' in s else (f"since {datetime.datetime.fromtimestamp(s['started']):%H:%M}" if st == 'running' else '')
        if st != 'pending' or n == next((m for m in names if state.get(m, {}).get('status') != 'done'), None): print(f'  {st:8s} {n} {extra}')


def console():
    try:
        while True:
            os.system('cls' if os.name == 'nt' else 'clear'); status(); print('\n--- queue.log (last 25 lines) ---')
            if LOG.exists(): print(''.join(LOG.read_text(encoding='utf-8').splitlines(True)[-25:]))
            print('\n(Ctrl+C leaves the console; the queue keeps running. Safe stop: python -m examples.dataset_step2_queue stop)'); time.sleep(30)
    except KeyboardInterrupt:
        pass


def selftest():
    """Queue mechanics on two tiny tasks in a separate directory: run, re-run (skips), stop file, resume."""
    global QDIR, LOG, STATE, STOP, HALT, RUNNER
    import shutil
    from examples.dataset_step2_fdtables import BINS
    QDIR = OUT/'queue_selftest'; shutil.rmtree(QDIR, ignore_errors=True); LOG, STATE, STOP, HALT, RUNNER = (QDIR/x for x in ('queue.log', 'tasks.json', 'STOP', 'HALT.json', 'runner.json'))
    from examples.dataset_step2_fdtables import FDIR
    for t in ('D30_d1.5_selftest4',): shutil.rmtree(FDIR/t, ignore_errors=True)
    mini = lambda n: (f'mini_n{n}', lambda: shape_task(30, 1.5, 3, orders=[n], freqs=BINS[::30], extra=(), label='_selftest4'))
    tl = [mini(0), ('user_stop', lambda: STOP.write_text('stop') and {}), mini(1)]      # 'user_stop' = the stop command issued mid-run
    out = {}; QDIR.mkdir(parents=True)
    t0 = time.time(); r = run(3, task_list=tl); st = jload(STATE)
    out['stop_mid_run'] = dict(exit=r, statuses={k: st.get(k, {}).get('status') for k in ('mini_n0', 'user_stop', 'mini_n1')}, s=time.time()-t0)
    tl[1] = ('user_stop', lambda: {})
    t0 = time.time(); r = run(3, task_list=tl); st = jload(STATE); out['resume'] = dict(exit=r, statuses={k: st[k]['status'] for k in ('mini_n0', 'user_stop', 'mini_n1')}, s=time.time()-t0)
    t0 = time.time(); r = run(3, task_list=tl); out['rerun_skips'] = dict(exit=r, s=time.time()-t0)
    jsave(QDIR/'selftest.json', out); print(out); return out


def plan():
    proj = jload(DOCS/'fd_pilot_v6.json', {}).get('projection', {}); state = jload(STATE, {})
    for i, (n, _) in enumerate(tasks(1)):
        st = state.get(n, {}).get('status', 'pending'); print(f'{i:2d} {n:28s} {st:8s}' + (f"   ~{proj[n]/3600:.2f} h" if n in proj else ''))
    todo = [n for n, _ in tasks(1) if state.get(n, {}).get('status') != 'done' and n in proj]
    print(f"remaining ~{sum(proj[n] for n in todo)/3600:.2f} h (estimate; docs/research-results/dataset-step2/fd_pilot_v6.json)")
    print('pending, NOT run by this queue (amendment 6): ' + ', '.join(n for n, _ in pending_tasks(1)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['run', 'console', 'status', 'stop', 'plan', 'selftest']); p.add_argument('--workers', type=int, default=10)
    p.add_argument('--start-at', default=None, help='skip (leave pending) every unfinished task before this one, for this run only')
    a = p.parse_args()
    if a.cmd == 'run': sys.exit(run(a.workers, a.start_at))
    elif a.cmd == 'selftest': selftest()
    elif a.cmd == 'console': console()
    elif a.cmd == 'status': status()
    elif a.cmd == 'stop': QDIR.mkdir(parents=True, exist_ok=True); STOP.write_text('stop'); print('STOP requested: the runner exits before its next solve batch.')
    elif a.cmd == 'plan': plan()
