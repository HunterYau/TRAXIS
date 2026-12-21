"""DSM Stage 5 tests on the absorbing-edge plate and the record-route test (docs/dsm-stage5-protocol.md):
5.3, 5.4a, 5.4b, 5.5, 5.6b, 5.7 and the 5.10 negative controls on 5.7.
  python -m examples.dsm_stage5_abs <t53|t54a|t54b|t55|t56b|t57|t510|all>
Runs used: outputs/dsm/stage5/abs_healthy_{T,R,S}_map, abs_single_T (5.6b: outputs/dsm/stage3/single_P1).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_compare as dc

RES = Path('docs/research-results/dsm/stage5'); RUNS = Path('outputs/dsm/stage5')
CENTRE = {'C': (.180, .180), 'Cs': (.190, .180)}; WIN = 200e-6; T_SPLIT = 125e-6
JUDGED = (100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3); ENV_LIM, PH_LIM = 5e-3, 5e-3


def jdump(name, obj):
    if da.MAP_V2 is not None: name = name.replace('.json', '_v2.json')
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def runs():
    return {x: da.load_run(RUNS/f'abs_healthy_{x}_map') for x in 'TRS'}


def qseq(run):
    """Charge sequence of the voltage-driven transmitter in its own run: q_j = C (delta_j0 - w_{j-1}), t = j dt."""
    w = da.transmitter_w(run); c = run['cap'][run['ids'].index(run['tx'])]; return c*np.r_[1., -w]


def causal(y, q, n):
    from scipy.signal import fftconvolve
    return fftconvolve(np.asarray(y, float), q)[:n]


def prefit():
    """All map fits of the abs tests in two batches (one basis per bin and group)."""
    R = runs()
    da.fit_positions([(R[x], q) for x in 'TRS' for q in (False, True)], 'C', CENTRE['C'], t_split=T_SPLIT, log=print)
    da.fit_positions([(R['T'], False)]+[(R[x], True) for x in 'TRS'], 'Cs', CENTRE['Cs'], t_split=T_SPLIT, log=print)


# ------------------------------------------------------------------------------------------------------------ 5.3
def t53():
    from examples.dataset_step2_axisym import band_weight_v4
    R = runs(); out = {}; worst = 0.
    for x, run in R.items():
        fit = da.fit_position(run, 'C', CENTRE['C'], t_split=T_SPLIT)
        keep = (band_weight_v4(da.BINS) > 0) & (fit['energy'] >= 1e-3*fit['energy'].max())
        w = float(fit['residual'][keep].max()); j = int(np.flatnonzero(keep)[np.argmax(fit['residual'][keep])])
        out[x] = dict(worst=w, at_kHz=float(da.BINS[j]/1e3), judged_bins=int(keep.sum()), median=float(np.median(fit['residual'][keep])))
        worst = max(worst, w)
    res = dict(test='5.3 decomposition vs map: fit residual, abs healthy maps at C', limit=1e-2, per_run=out, worst=worst, passed=worst <= 1e-2)
    jdump('t53.json', res); print(json.dumps(res)); return res


# ------------------------------------------------------------------------------------------------------------ 5.4a
def _cmp_rows(ya, yb, dt, n, label):
    """v3-route bursts of two direct-type signals, window WIN; yb is the reference."""
    from examples.dataset_step2_axisym import band_v4, bursts
    rows = []
    for fc in dc.BURSTS:
        a = band_v4(bursts(ya, dt, [fc])[fc], dt); b = band_v4(bursts(yb, dt, [fc])[fc], dt)
        m = dc.metrics(a, b, dt, fc, WIN); rows.append(dict(pair=label, fc_kHz=fc/1e3, **m))
    return rows


def t54a():
    R = runs(); rows = []
    for a, b in (('T', 'R'), ('T', 'S'), ('R', 'S')):
        ra, rb = R[a], R[b]; n = min(len(ra['volt']), len(rb['volt']))
        y1 = causal(ra['volt'][:n, ra['ids'].index(b)], qseq(rb), n)       # V_b^(a) * q_b^(b)
        y2 = causal(rb['volt'][:n, rb['ids'].index(a)], qseq(ra), n)       # V_a^(b) * q_a^(a)
        rows += _cmp_rows(y1, y2, ra['dt'], n, f'{a}{b}')
    we = max(r['envelope'] for r in rows); wp = max(r['phase_periods'] for r in rows)
    res = dict(test='5.4a healthy reciprocity, direct runs: V_b^(a) q_b^(b) vs V_a^(b) q_a^(a), v3 bursts, window 0-200 us',
               limit=dict(envelope=1e-3, phase_periods=1e-3), worst_envelope=we, worst_phase=wp, passed=we <= 1e-3 and wp <= 1e-3, rows=rows)
    jdump('t54a.json', res); print({k: v for k, v in res.items() if k != 'rows'}); return res


# ------------------------------------------------------------------------------------------------------------ assembly
def assembled(tx, receivers, *, T=None, scale=1., site='C', inc=None, R=None):
    R = R or runs(); run = R[tx]; dt = run['dt']; steps = len(run['volt'])
    if T is None: T, _ = da.load_table()
    CW = da.W_table(dt)
    return da.assemble(run, R, site, CENTRE[site], T*scale, CW, t_split=T_SPLIT, steps=steps, receivers=receivers,
                       inc_run=None if inc is None else R[inc]), dt, steps


def asm_bursts(y, dt):
    return da.bursts_of(y, dt, dc.BURSTS)


def t54b(key='y'):
    """key 'y' (protocol definition): V_b^sc(a) q_b vs V_a^sc(b) q_a. key 'main' (definition fix, recorded): the pure
    scattered transfer P(b^(a), g_b) q_b vs P(b^(b), g_a) q_a. V^sc contains -V_b^h(a) (*) P(b^(a), g_a), which depends on
    the transmitter's own scattered charge; that term is not symmetric in a <-> b in exact physics either (only the
    charge-to-open-voltage transfer H^sc_ba = H^sc_ab is), so the protocol quantity is not a reciprocity test."""
    R = runs(); rows = []
    for a, b in (('T', 'R'), ('T', 'S'), ('R', 'S')):
        oa, dt, n = assembled(a, [b], R=R); ob, _, _ = assembled(b, [a], R=R)
        y1 = causal(oa[b][key], qseq(R[b]), n); y2 = causal(ob[a][key], qseq(R[a]), n)
        B1, B2 = asm_bursts(y1, dt), asm_bursts(y2, dt)
        for fc in dc.BURSTS: rows.append(dict(pair=f'{a}{b}', fc_kHz=fc/1e3, **dc.metrics(B1[fc], B2[fc], dt, fc, WIN)))
    # judged as in 5.7: rows whose reference norm is >= 1 % of the larger of the pairs with the same burst
    for fc in dc.BURSTS:
        sel = [r for r in rows if r['fc_kHz'] == fc/1e3]; mx = max(r['norm_dir'] for r in sel)
        for r in sel: r['judged'] = r['norm_dir'] >= 1e-2*mx
    J = [r for r in rows if r['judged']]
    we = max(r['envelope'] for r in J); wp = max(r['phase_periods'] for r in J)
    res = dict(test='5.4b assembled reciprocity: scattered charge products T->R vs R->T etc., abs plate, assembled route, window 0-200 us',
               limit=dict(envelope=1e-2, phase_periods=5e-3), worst_envelope=we, worst_phase=wp, passed=we <= 1e-2 and wp <= 5e-3, rows=rows)
    if key != 'y': res['test'] += ' [DEFINITION FIX: pure scattered transfer P(b, g_m) q_m; see docstring]'
    jdump('t54b.json' if key == 'y' else 't54b_fixdef.json', res); print({k: v for k, v in res.items() if k != 'rows'}); return res


# ------------------------------------------------------------------------------------------------------------ 5.5
def t55():
    R = runs(); T, _ = da.load_table(); o, dt, n = assembled('T', ['R', 'S'], T=np.zeros_like(T), R=R)
    zero = all(not np.any(o[m]['y']) for m in ('R', 'S'))
    run = R['T']; pred_eq = all(np.array_equal(run['volt'][:, run['ids'].index(m)]+o[m]['y'], run['volt'][:, run['ids'].index(m)]) for m in ('R', 'S'))
    res = dict(test='5.5 zero table: V^sc == 0 bitwise and prediction == healthy direct bitwise', vsc_zero=bool(zero),
               prediction_equal=bool(pred_eq), passed=bool(zero and pred_eq))
    jdump('t55.json', res); print(res); return res


# ------------------------------------------------------------------------------------------------------------ 5.6b
def t56b():
    """Record-end ('cut') artifact: assembled route (DFT of the zero-padded record on the 900 us grid, W4, synth, burst) vs
    the direct v3 route (burst, band_v4) on the same record; Stage 3 single-defect P1 run (450 us), window 0-400 us."""
    from examples.dataset_step2_axisym import band_v4, bursts
    from traxis import dsm_method as dmm
    from examples.dataset_step2_axisym import band_weight_v4
    d = dc.load_records('outputs/dsm/stage3/single_P1'); dt = d['dt']; n = len(d['volt']); t = (np.arange(n)+1)*dt; rows = []
    W4 = band_weight_v4(da.BINS)
    for m in [p for p in d['ids'] if p != d['tx']]:
        y = d['volt'][:, d['ids'].index(m)]
        X = np.exp(-2j*np.pi*da.BINS[:, None]*t[None, :])@y     # bin DFT on the 900 us grid (zero padded; synth convention, no dt)
        ya = dmm.synth(W4*X, da.BINS, da.PERIOD, t, dt); A = da.bursts_of(ya, dt, dc.BURSTS)
        yb = dmm.synth(X, da.BINS, da.PERIOD, t, dt)                                 # route B: flat bins, then the v3 rule
        for fc in dc.BURSTS:
            b = band_v4(bursts(y, dt, [fc])[fc], dt); rows.append(dict(route='A', rx=m, fc_kHz=fc/1e3, **dc.metrics(A[fc], b, dt, fc, 400e-6)))
            rB = band_v4(bursts(yb, dt, [fc])[fc], dt); rows.append(dict(route='B', rx=m, fc_kHz=fc/1e3, **dc.metrics(rB, b, dt, fc, 400e-6)))
    RA = [r for r in rows if r['route'] == 'A']; RB = [r for r in rows if r['route'] == 'B']
    res = dict(test='5.6b assembled route vs direct v3 route on the same record (report only). Route A (protocol): W4 on the 900 us '
                    'bins, synth, burst. Route B (amendment 1): flat weight on the 900 us bins, synth on the record slots, then the v3 rule '
                    '(burst, band_v4); its only error is the content outside the bins (< 21.1 kHz, > 469.9 kHz)', record='outputs/dsm/stage3/single_P1',
               worst_envelope=max(r['envelope'] for r in RA), worst_phase=max(r['phase_periods'] for r in RA),
               route_B=dict(worst_envelope=max(r['envelope'] for r in RB), worst_phase=max(r['phase_periods'] for r in RB)), rows=rows)
    jdump('t56b.json', res); print({k: v for k, v in res.items() if k != 'rows'}); return res


# ------------------------------------------------------------------------------------------------------------ 5.7 / 5.10
def compare_case(o, dt, label):
    S, _ = dc.direct_signals(RUNS/'abs_single_T', RUNS/'abs_healthy_T_map', ['R', 'S'])
    rows = []
    for m in ('R', 'S'):
        A = asm_bursts(o[m]['y'], dt)
        for fc in dc.BURSTS: rows.append(dict(case=label, rx=m, fc_kHz=fc/1e3, **dc.metrics(A[fc], S[(m, fc)], dt, fc, WIN)))
    for fc in dc.BURSTS:
        sel = [r for r in rows if r['fc_kHz'] == fc/1e3]; mx = max(r['norm_dir'] for r in sel)
        for r in sel: r['judged'] = bool(fc in JUDGED and r['norm_dir'] >= 1e-2*mx)
    J = [r for r in rows if r['judged']]
    return rows, J


def t57():
    R = runs(); o, dt, n = assembled('T', ['R', 'S'], R=R); rows, J = compare_case(o, dt, 'method')
    we = max(r['envelope'] for r in J); wp = max(r['phase_periods'] for r in J)
    res = dict(test='5.7 absorbing edges, single recess C, T->R and T->S, bursts 100-300 kHz judged (50 kHz reported)',
               limit=dict(envelope=ENV_LIM, phase_periods=PH_LIM), worst_envelope=we, worst_phase=wp,
               passed=we <= ENV_LIM and wp <= PH_LIM, judged=len(J), rows=rows)
    jdump('t57.json', res); print({k: v for k, v in res.items() if k != 'rows'})
    for r in rows: print(f"  {r['rx']} {r['fc_kHz']:5.0f} kHz env {r['envelope']:.2e} ph {r['phase_periods']:.2e} {'J' if r['judged'] else '-'}")
    return res


def t510():
    R = runs(); T, _ = da.load_table(); out = {}; stop = False
    cases = {'table x 1.1': dict(scale=1.1), 'table x (-1)': dict(scale=-1.), 'defect shifted 10 mm (Cs)': dict(site='Cs'),
             'wrong transmitter (R incident map)': dict(inc='R')}
    for name, kw in cases.items():
        o, dt, n = assembled('T', ['R', 'S'], T=T, R=R, **kw); rows, J = compare_case(o, dt, name)
        we = max(r['envelope'] for r in J); wp = max(r['phase_periods'] for r in J)
        med = float(np.median([max(r['envelope']/ENV_LIM, r['phase_periods']/PH_LIM) for r in J]))
        clear = (we >= 3*ENV_LIM or wp >= 3*PH_LIM) and med > 1.
        out[name] = dict(worst_envelope=we, worst_phase=wp, median_row_over_limit=med, clearly_fails=bool(clear), rows=rows)
        print(name, {k: v for k, v in out[name].items() if k != 'rows'}, flush=True); stop |= not clear
    res = dict(test='5.10 negative controls on 5.7 (judged rows of 5.7): must clearly fail (worst >= 3 x limit and median row over the limit)',
               controls=out, all_clearly_fail=not stop, STOP=stop)
    jdump('t510_abs.json', res); return res


if __name__ == '__main__':
    t0 = time.time(); a = sys.argv[1]
    if '--v2' in sys.argv: da.MAP_V2 = dict(ramp=25e-6, end=WIN)                     # docs/dsm-stage5-amendment1.md
    fns = dict(t54b_fix=lambda: t54b('main'), prefit=prefit, t53=t53, t54a=t54a, t54b=t54b, t55=t55, t56b=t56b, t57=t57, t510=t510)
    for k in (fns if a == 'all' else [a]): print('==', k, flush=True); fns[k]()
    print(f'{time.time()-t0:.0f} s')
