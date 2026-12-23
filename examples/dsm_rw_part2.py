"""Stage 6 ray walls, Part 2 driver (registration 8bfc149 + implementation details 328d6d1): W1, W2/K5, K6, cumulative
comparison a-e, negative control, holdout. NEW module; results in docs/research-results/dsm/stage6/ray_walls/part2_*.json.

  python -m examples.dsm_rw_part2 w1 P1          Pi test (decides whether rounds are windowed)
  python -m examples.dsm_rw_part2 checks P1      W2 / K5 on variant d (with the W1 decision)
  python -m examples.dsm_rw_part2 k6             kernel causality (sum of parts and each part)
  python -m examples.dsm_rw_part2 compare P1     variants a-e vs the direct run
  python -m examples.dsm_rw_part2 control P1     variant d with the wall part built for B + 10 mm in x
"""
import json
import sys
import time

import numpy as np

from examples import dsm_rw_assemble as ra

GRID = 'g1800'; PARTS = {'a': [], 'b': ['one'], 'c': ['one', 'cray'], 'd': ['one', 'cray', 'cconv']}
W1_FILE = 'part2_W1_{tx}.json'


def pi_decision(tx='P1'):
    """Pi from W1 (P1 decides; registered): {} (default window) if W1 passed, None (uncut) otherwise."""
    p = ra.RES/W1_FILE.format(tx='P1')
    if not p.exists(): raise RuntimeError('run w1 P1 first')
    return {} if json.loads(p.read_text())['passed'] else None


def w1(tx='P1'):
    t0 = time.time(); inp = ra.inputs(GRID, tx); r = ra.check_W1(GRID, tx, PARTS['d'], inp)
    r.update(test='W1: Pi cut vs uncut (K_w = 1, 2), processed wall rounds, 0-400 us, limit 1e-3', tx=tx, t_s=time.time()-t0)
    ra.jdump(W1_FILE.format(tx=tx), r); print('W1 worst', r['worst'], 'passed', r['passed'], flush=True); return r


def checks(tx='P1'):
    t0 = time.time(); inp = ra.inputs(GRID, tx); pi = pi_decision(tx)
    A = ra.assemble(GRID, tx, parts=PARTS['d'], pi=pi, inp=inp); r = ra.check_W2_K5(A, GRID, tx)
    r.update(test='W2 (wall wrap) and K5 (last round), variant d', tx=tx, K=A['K'], pi=pi is not None, t_s=time.time()-t0)
    ra.jdump(f'part2_W2K5_{tx}.json', r)
    print({k: r[k] for k in ('W2_worst', 'W2_raw_end_worst', 'W2_passed', 'K5_worst', 'K5_passed')}, flush=True); return r


def k6():
    from examples import dsm_rw_walls as rw
    t0 = time.time(); f = rw.grid_freqs(GRID); r = ra.check_K6(GRID, f, PARTS['d'])
    r.update(test='K6: kernel energy in [0, t_min) and [P - 200 us, P), x R, limit 1e-4', t_min_us=(.230/ra.C_S0-10e-6)*1e6, t_s=time.time()-t0)
    ra.jdump('part2_K6.json', r); print(json.dumps(r, indent=0, default=str)[:1500], flush=True); return r


def compare(tx='P1', variants=('a', 'b', 'c', 'd'), label='', wall_loader=None, save=True):
    t0 = time.time(); inp = ra.inputs(GRID, tx); pi = pi_decision(tx); D, dt = ra.direct(tx, inp['rx'])
    if abs(dt-inp['dt']) > 1e-15: raise RuntimeError('direct and healthy dt differ')
    out = dict(test=f'Part 2 cumulative comparison{label}', tx=tx, grid=GRID, pi=pi is not None, variants={})
    sig_d = None
    for v in variants:
        A = ra.assemble(GRID, tx, parts=PARTS[v], pi=pi, inp=inp, wall_loader=wall_loader)
        sig = ra.signals(A, GRID, rounds=None if PARTS[v] else [])
        rr = ra.rows(sig, D, dt, tx, inp['rx'], v); sm = ra.summary(rr)
        out['variants'][v] = dict(parts=PARTS[v], K=A['K'] if PARTS[v] else 0, summary=sm, rows=rr)
        c4 = sm['cum 400']
        print(f'{label} {tx} {v}: [0,400] counted {c4["counted"]} passed {c4["passed"]} worst env {c4["worst_envelope"]:.3g} '
              f'median {c4["median_envelope"]:.3g} worst phase {c4["worst_phase"]:.3g}  ({time.time()-t0:.0f} s)', flush=True)
        if v == 'd':
            sig_d = sig
            # e: first bounce only vs all rounds (variant d)
            sig1 = ra.signals(A, GRID, rounds=[1]); rr1 = ra.rows(sig1, D, dt, tx, inp['rx'], 'e'); sm1 = ra.summary(rr1)
            diff = {}
            t = (np.arange(len(D[next(iter(D))]))+1)*dt; W = t <= 400e-6
            for (m, fc), s in D.items():
                diff[f'{m}_{fc/1e3:g}'] = float(np.linalg.norm((sig1[(m, fc)][:len(s)]-sig_d[(m, fc)][:len(s)])[W])/np.linalg.norm(s[W]))
            out['variants']['e'] = dict(parts=PARTS['d'], K=1, summary=sm1, rows=rr1, e_minus_d_rel=diff, e_minus_d_worst=max(diff.values()))
            print(f'{label} {tx} e: [0,400] worst env {sm1["cum 400"]["worst_envelope"]:.3g}; |e - d| worst {max(diff.values()):.3g}', flush=True)
    d4 = out['variants'].get('d', {}).get('summary', {}).get('cum 400')
    if d4 is not None:
        out['passed_d'] = bool(d4['counted'] > 0 and d4['all_passed'])
        out['inconclusive'] = bool(d4['counted'] == 0)
    out['t_s'] = time.time()-t0
    if save: ra.jdump(f'part2_compare{label}_{tx}.json', out)
    return out


def control(tx='P1', dx_mm=10.):
    """Negative control (Part 2b A2, registration 31deb3a): the FROZEN variant e (dsm_rw_e: first bounce, same order masks and
    processing) with the wall part built for B moved dx_mm in x; main term and fits unchanged. Criteria: >= 80 % of counted
    [0, 400 us] rows fail 1 % / 0.005; median envelope >= 3 x frozen e; worst >= 2 x frozen e. (Earlier version evaluated d.)"""
    from examples import dsm_rw_e as re, dsm_rw_walls as rw
    lab = rw.pos_label({'B': (rw.POS['B'][0]+dx_mm*1e-3, rw.POS['B'][1])})
    ref = json.loads((ra.RES/f'part2b_e_{tx}.json').read_text())['verdicts']
    r = re.evaluate(tx, label=lab, name=f'part2b_control_{tx}.json'); v = r['verdicts']
    C = [q for q in r['rows'] if q['cum']['400']['counted']]; nfail = sum(not q['cum']['400']['passed'] for q in C)
    crit = dict(fail_fraction=nfail/max(len(C), 1), median_ratio=v['median_envelope']/ref['median_envelope'],
                worst_ratio=v['worst_envelope']/ref['worst_envelope'])
    crit['clearly_fails'] = bool(len(C) > 0 and crit['fail_fraction'] >= .8 and crit['median_ratio'] >= 3 and crit['worst_ratio'] >= 2)
    r['control'] = crit; ra.jdump(f'part2b_control_{tx}.json', r); print('control', crit, flush=True); return r


if __name__ == '__main__':
    cmd = sys.argv[1]; a = sys.argv[2:]
    {'w1': lambda: w1(*a), 'checks': lambda: checks(*a), 'k6': k6, 'compare': lambda: compare(*a), 'control': lambda: control(*a)}[cmd]()
