"""C3 (registration of 2026-12-23): the one-time comparison of the frozen method L2 with the direct runs. NEW module.

  python -m examples.dsm_final_holdout S1        step C2: case (b) by number of bounces, and the P5 residual (allowed before the freeze)
  python -m examples.dsm_final_holdout final     (d), (d) - (b), (c), spot B from P2; refuses a second run and uncommitted code
"""
import json
import subprocess
import sys

import numpy as np

from examples import dsm_full_method as fm, dsm_holdout4_cmp as hc, dsm_later_bounces as lb, dsm_rw_assemble as ra, dsm_rw_e as re, dsm_stage6_second_hits as sh


def method(case, J=None):
    """{(m, fc): signal} of the saved method result with J bounces (default: the rule's number)."""
    z = np.load(fm.OUT/f'signals_{case}.npz'); keys = [(a, float(b)) for a, b in (str(k).split('|') for k in z['keys'])]; J = int(z['J']) if J is None else J
    y = z['main']+(z['bounces'][:J].sum(0) if J else 0.); return {k: y[i] for i, k in enumerate(keys)}


def judge(sig, D, dt, label, tx='P1'):
    rr = ra.rows(sig, D, dt, tx, sorted({k[0] for k in D}), label) if tx == 'P2' else hc.rows(sig, D, dt, label); sm = ra.summary(rr)
    if tx == 'P2':
        for r in rr: s = D[(r['rx'], r['fc_kHz']*1e3)]; r['metrics_400'] = re.row_metrics(sig[(r['rx'], r['fc_kHz']*1e3)], s, (np.arange(len(s))+1)*dt, r['fc_kHz']*1e3)
    C = [r for r in rr if r['cum']['400']['counted']]; by = {}
    for r in C: by.setdefault(r['rx'], []).append(r['cum']['400']['envelope'])
    v = re.verdicts(sm); print(f"{label:22s} counted {v['counted']} passed {v['passed']} 1%: {v['one_percent_test']} training: {v['training_grade']} worst env {v['worst_envelope']:.4f} median {v['median_envelope']:.4f} worst phase {v['worst_phase']:.5f}", flush=True)
    return dict(verdicts=v, rows_within_5pct=int(sum(r['cum']['400']['envelope'] <= .05 for r in C)), by_receiver={m: dict(worst=max(x), median=float(np.median(x))) for m, x in by.items()}, onset=hc.onset(rr), summary=sm,
                metrics={k: dict(worst=float(max(abs(r['metrics_400'][k]) for r in C)), median=float(np.median([abs(r['metrics_400'][k]) for r in C]))) for k in ('raw_error', 'amplitude_error', 'arrival_diff_periods')}, rows=rr)


def s1():
    D, dt = hc.direct('S1'); J = int(np.load(fm.OUT/'signals_S1.npz')['J']); out = dict(case='S1', J_rule=J, by_J={j: judge(method('S1', j), D, dt, f'S1 J={j}') for j in range(J+1)})
    out['first_J_training'] = next((j for j in range(J+1) if out['by_J'][j]['verdicts']['training_grade']), None); y = method('S1'); n = np.linalg.norm; res = {}
    for (m, fc), d in D.items():
        t = (np.arange(len(d))+1)*dt*1e6; r = d-y[(m, fc)][:len(d)]; r1 = d-method('S1', 1)[(m, fc)][:len(d)]; tot = n(d[t <= 400]); e = lambda x: {f'{a}-{b}': round(float(n(x[(t > a) & (t <= b)])/tot), 4) for a, b in ((0, 100), (100, 150), (150, 200), (200, 250), (250, 300), (300, 350), (350, 400))}
        res[f'{m}_{fc/1e3:g}'] = dict(total=float(n(r[t <= 400])/tot), slices=e(r), slices_one_bounce=e(r1))
    out['residual'] = res; print('first J at training grade', out['first_J_training']); fm.jdump('C2_S1_vs_direct.json', out); [print(k, round(v['total'], 4), v['slices']) for k, v in res.items()]; return out


def final():
    res = fm.RES/'C3_final_holdout.json'
    if res.exists(): raise SystemExit('the final comparison has already been run; one run only')
    git = lambda *a: subprocess.run(['git', *a], capture_output=True, text=True, check=True).stdout.strip()
    if git('status', '--porcelain', '--', 'examples', 'traxis', 'docs/dsm-stage6-ray-walls-protocol.md'): raise SystemExit('uncommitted changes: freeze first')
    out = dict(commit=git('rev-parse', 'HEAD'), version=fm.VERSION, cases={}); cases = {'S1': 'S1', 'S2': 'S2', 'S1S3': 'S1S3', 'B_P2': 'B_P2'}; Y = {c: method(c) for c in cases}; out['J'] = {c: int(np.load(fm.OUT/f'signals_{c}.npz')['J']) for c in cases}      # method first
    D, dt = {}, None
    for c in ('S1', 'S2', 'S1S3'): D[c], dt = hc.direct(c)
    Dp, dp = ra.direct('P2', [m for m in fm.pr.ALL if m != 'P2']); D['d-b'] = {k: D['S1S3'][k]-D['S1'][k] for k in D['S1']}; Y['d-b'] = {k: Y['S1S3'][k]-Y['S1'][k] for k in Y['S1']}
    for c, lab in (('S1S3', '(d) S1+S3'), ('d-b', '(d)-(b)'), ('S2', '(c) S2')): out['cases'][lab] = judge(Y[c], D[c], dt, lab)
    out['cases']['spot B P2'] = judge(Y['B_P2'], Dp, dp, 'spot B P2', tx='P2'); fm.jdump('C3_final_holdout.json', out); return out


if __name__ == '__main__': {'S1': s1, 'final': final}[sys.argv[1]]()
