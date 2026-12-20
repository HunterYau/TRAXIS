"""DSM Stage 2 queue (docs/dsm-stage2-protocol.md): ONE sharp nominal table (40 x 2 mm) + C4, C5, the fixed C9 (window
0-400 us), the near-field gap confirmation and the below-40 kHz check. C2 is not run.

Reuses examples.dataset_step2_tables_queue (amendment 7) unchanged: its runner, table task, C4/C5 tasks and gate read the
module globals QDIR / LOG / STATE / STOP / HALT / RUNNER / RES, which this module points to its own directories.

  python -m examples.dsm_table_queue run [--workers 12]     # resumable; HALT.json only on a real failure
  python -m examples.dsm_table_queue status | stop
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

import examples.dataset_step2_tables_queue as Q

QDIR = Path('outputs/dsm/queue_table'); RES = Path('docs/research-results/dsm/stage2')
Q.QDIR = QDIR; Q.LOG, Q.STATE, Q.STOP, Q.HALT, Q.RUNNER = (QDIR/x for x in ('queue.log', 'tasks.json', 'STOP', 'HALT.json', 'runner.json')); Q.RES = RES
SHAPE = (40, 2.)
C9_WIN_FIXED = 400e-6
NF_LIMIT = 1e-3; LOW_LIMIT = 1e-3
G_AB = .15209372712298546                      # A-B edge gap (Stage 1 layout.json)
BURSTS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3)


def c9_rows_fixed(base, odd, orders, D, d):
    """As Q.c9_rows, with both windows: 'err' over [0, 850 us] (amendment 5/7 definition, reported) and 'err400' over
    [0, 400 us] (fixed definition, gated)."""
    from examples.dataset_step2_fdtables import C9_P, C9_WIN, _c9_record
    rows = []
    for n in orders:
        ze, zo = np.load(base/f'n{n}.npz'), np.load(odd/f'n{n}.npz')
        if 'Xs' not in ze.files: raise RuntimeError(f'{base.name} n={n}: cache has no fit-node fields')
        if float(ze['dt']) != float(zo['dt']) or float(ze['clamp_r']) != float(zo['clamp_r']): raise RuntimeError('dt / clamp differ between the bin sets')
        fe, fo = ze['freqs'], zo['freqs']; Se, So = ze['Xs'].astype(complex), zo['Xs'].astype(complex)
        ya, ta = _c9_record(fe, Se, C9_P[0]); f9 = np.r_[fe, fo]; o = np.argsort(f9); yb, _ = _c9_record(f9[o], np.concatenate([Se, So])[o], C9_P[1])
        yb = yb[:len(ta)]
        for s in range(ya.shape[-1]):
            pk = float(abs(yb[..., s]).max()); w8 = ta <= C9_WIN; w4 = ta <= C9_WIN_FIXED
            rows.append(dict(shape=f'{D} x {d}', order=n, source=s, peak=pk, err=float(abs(ya[w8][..., s]-yb[w8][..., s]).max()),
                             err400=float(abs(ya[w4][..., s]-yb[w4][..., s]).max())))
    for r in rows:
        pmax = max(x['peak'] for x in rows if x['source'] == r['source'])
        r['ratio'] = r['err']/r['peak'] if r['peak'] > 0 else float('inf'); r['ratio400'] = r['err400']/r['peak'] if r['peak'] > 0 else float('inf')
        r['judged'] = r['peak'] >= Q.JUDGE*pmax
    return rows


def t_C9_fixed(workers):
    from examples.dataset_step2_fdtables import C9_ORDERS, FDIR, ODD1800, run_shape
    from examples.dataset_step2_tables import tag
    D, d = SHAPE; base = FDIR/tag(D, d); orders = list(C9_ORDERS)
    st = json.loads((base/'state.json').read_text()); missing = [n for n in orders if str(n) not in st['orders']]
    if missing: raise RuntimeError(f'{base.name}: orders {missing} not cached')
    pool = Q._pool(workers, Q._nnz(D, d))
    try:
        sh = run_shape(D, d, orders=orders, pool=pool, freqs=ODD1800, extra=(), label='_c9odd1800', fields_orders=orders)
    finally:
        pool.close()
    rows = c9_rows_fixed(base, sh.fdir, orders, D, d); j = [r for r in rows if r['judged']]
    out = dict(limit=Q.C9_LIMIT, judge=Q.JUDGE, window_fixed_s=C9_WIN_FIXED, rows=rows, n_judged=len(j),
               worst_judged=max((r['ratio400'] for r in j), default=0.), worst_judged_original_850us=max((r['ratio'] for r in j), default=0.),
               worst_all_unfloored=max(r['ratio400'] for r in rows), passed_original_definition=max((r['ratio'] for r in j), default=0.) <= Q.C9_LIMIT)
    out['passed'] = out['worst_judged'] <= Q.C9_LIMIT; Q.jsave(RES/'C9.json', out)
    Q.log(f"  C9 fixed [0, 400 us]: worst judged {out['worst_judged']:.2e} ({len(j)}/{len(rows)} judged); "
          f"original [0, 850 us]: {out['worst_judged_original_850us']:.2e}")
    return {k: out[k] for k in ('worst_judged', 'worst_judged_original_850us', 'n_judged', 'passed')}


def _kappa():
    g = json.loads(Path('docs/research-results/dsm/stage1/gap.json').read_text())['rows']['fine']
    f = np.array([r['f_hz'] for r in g]); k = np.array([r['kappa'] for r in g]); return lambda x: np.interp(x, f, k)


def t_nearfield(workers):
    from examples.dataset_step2_axisym import band_weight_v4
    from examples.dataset_step2_fdtables import FDIR
    from examples.dataset_step2_tables import tag
    st, T1 = Q.load_T(tag(*SHAPE)); orders = sorted(T1); fr = np.array(st['freqs_hz']); fm = Q.freq_max(T1, orders); kap = _kappa()
    W = band_weight_v4(fr); worst = dict(q=0.); rows = []
    for n in orders:
        z = np.load(FDIR/tag(*SHAPE)/f'n{n}.npz'); res = z['res_s'][:, 0]; mx = np.array([np.nanmax(abs(T1[n][i])) for i in range(len(fr))])
        jud = (W > 0) & (mx >= Q.JUDGE*fm) & np.isfinite(res)
        q = res*np.exp(-kap(fr)*(G_AB-.015))
        for i in np.flatnonzero(jud):
            if q[i] > worst['q']: worst = dict(q=float(q[i]), order=n, f_hz=float(fr[i]), res_s=float(res[i]))
        rows.append(dict(order=n, judged_bins=int(jud.sum()), max_res_s=float(np.nanmax(np.where(jud, res, np.nan))) if jud.any() else None,
                         max_q=float(np.nanmax(np.where(jud, q, np.nan))) if jud.any() else None))
    out = dict(limit=NF_LIMIT, gap_m=G_AB, rule='q = res_s(annulus 1) exp(-kappa (g_AB - 15 mm))', worst=worst, rows=rows, passed=worst['q'] <= NF_LIMIT)
    Q.jsave(RES/'nearfield.json', out); Q.log(f"  near field: worst q {worst['q']:.2e} (order {worst.get('order')}, {worst.get('f_hz', 0)/1e3:.1f} kHz, res_s {worst.get('res_s', 0):.2e})")
    return dict(worst_q=worst['q'], passed=out['passed'])


def low_fractions(f_lo=20e3, f_hi=40e3):
    from examples.dataset_step2_axisym import band_weight_v4
    from examples.q5_phase3_strip import burst
    dt = 1e-8; n = 2**18; t = np.arange(n)*dt; f = np.fft.rfftfreq(n, dt); W = band_weight_v4(f); out = {}
    for fc in BURSTS:
        B = abs(np.fft.rfft(burst(t, fc)))*W; m = (f >= f_lo) & (f < f_hi)
        out[f'{fc/1e3:g}'] = dict(E_low=float((B[m]**2).sum()/(B**2).sum()), A_low=float(B[m].sum()/B.sum()))
    return out


def t_low(workers):
    from examples.dataset_step2_fdtables import FDIR
    from examples.dataset_step2_tables import tag
    st, T1 = Q.load_T(tag(*SHAPE), 'T1'); _, T2 = Q.load_T(tag(*SHAPE), 'T2'); orders = sorted(T1); fr = np.array(st['freqs_hz'])
    eps = {}
    for lo, hi in ((20e3, 40e3), (40e3, 50e3)):
        sel = (fr >= lo) & (fr < hi); idx = np.flatnonzero(sel)
        c4 = Q.judged_measure({n: T2[n][idx] for n in orders}, {n: T1[n][idx] for n in orders}, orders, Q.C4_LIMIT, fr[idx])
        c7 = 0.
        for n in orders:
            z = np.load(FDIR/tag(*SHAPE)/f'n{n}.npz')
            for i in idx:
                p = int(z['nprop'][i]); Tm = T1[n][i][:p, :p]
                if p and np.all(np.isfinite(Tm)): S = np.eye(p)+2*Tm; c7 = max(c7, float(np.linalg.norm(S.conj().T@S-np.eye(p), 2)))
        eps[f'{lo/1e3:g}-{hi/1e3:g}'] = dict(C4_worst=c4['worst'], C4_judged=c4['judged'], C7=c7, eps=max(c4['worst'] or 0., c7))
    fr20, fr40 = low_fractions(20e3, 40e3), low_fractions(40e3, 50e3)
    e = eps['20-40']['eps']; bound = {k: v['A_low']*e for k, v in fr20.items()}
    out = dict(limit=LOW_LIMIT, eps=eps, fractions_20_40=fr20, fractions_40_50=fr40, bound_20_40=bound, worst_bound=max(bound.values()),
               could_affect=max(bound.values()) > LOW_LIMIT)
    Q.jsave(RES/'below40.json', out); Q.log(f"  below 40 kHz: eps {e:.2e}, worst A_low x eps {out['worst_bound']:.2e} (50 kHz A_low {fr20['50']['A_low']:.3f})")
    if out['could_affect']: raise Q.Halt(f"below-40 kHz content could affect results: A_low x eps = {out['worst_bound']:.2e} > {LOW_LIMIT:g}")
    return dict(worst_bound=out['worst_bound'], could_affect=out['could_affect'])


def tasks(workers):
    D, d = SHAPE
    return [(f'table_{D}x{d}', lambda: Q.shape_task(D, d, workers)), ('C4_C7_C8', lambda: Q.t_C4_C7_C8(workers, shapes=[SHAPE])),
            ('C5_40x2', lambda: Q.t_C5(workers)), ('C9_fixed', lambda: t_C9_fixed(workers)),
            ('gate', lambda: Q.t_gate(workers, expect=['C4_C7_C8', 'C5', 'C9'])), ('nearfield', lambda: t_nearfield(workers)),
            ('below40', lambda: t_low(workers))]


if __name__ == '__main__':
    a = sys.argv[1:]; w = int(a[a.index('--workers')+1]) if '--workers' in a else 12
    Q.tasks = tasks                                   # status() lists this queue's tasks
    if a[0] == 'run': sys.exit(Q.run(w, task_list=tasks(w)))
    elif a[0] == 'status': Q.status()
    elif a[0] == 'stop': QDIR.mkdir(parents=True, exist_ok=True); Q.STOP.write_text('stop'); print('STOP requested')
    elif a[0] == 'fractions': print(json.dumps(low_fractions(), indent=1))
