"""Confirm on the Step 1 domain (Q5-2.5) with the FLAT floor interface (z = 1.5 mm): patch-filled vs plain-grid
healthy difference relative to the local defect signal (Step 1, warped interface: <= 1.02e-4).
Deterministic kernel. Same dt / steps / probes as Step 1.
Plain grids compared: 'plain-mid' (layers at T/2: the existing Step 1 plain runs, reused) and
'plain-flat' (plain grid with its layer interface at 1.5 mm, new).
python -m examples.q5_recess_flat_plain run|analyze
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from examples import q5_recess_patch as Q

OUT = Path('outputs/q5-recess-flat'); STEP1 = Path('outputs/q5-recess')
Q.INTERFACE_Z = Q.DEPTH; Q.DETERMINISTIC = True
Q.MESHES = {'Q5-2.5': (5, .0025, .0175, 3, 4), 'Q5-2.5-plain': (5, .0025, None, 0, 0)}


def stage_run():
    OUT.mkdir(parents=True, exist_ok=True); shutil.copy(STEP1/'setup.json', OUT/'setup.json')
    Q.stage_run(OUT, 'Q5-2.5'); Q.stage_run(OUT, 'Q5-2.5-plain')


def stage_analyze():
    setup = json.loads((OUT/'setup.json').read_text())
    R_ = {}
    for m in ('S0', 'A0'):
        R_['patch', 'healthy', m] = Q.load(OUT, f'Q5-2.5_healthy_{m}'); R_['patch', 'defect', m] = Q.load(OUT, f'Q5-2.5_defect_{m}')
        R_['plain-flat', m] = Q.load(OUT, f'Q5-2.5-plain_healthy_{m}'); R_['plain-mid', m] = Q.load(STEP1, f'Q5-2.5-plain_healthy_{m}')
    rec, dt, lab = R_['patch', 'healthy', 'S0']; n = len(rec); assert abs(dt-setup['dt_s']) < 1e-20
    taper = np.ones(n); m5 = int(round(5e-6/dt)); taper[-m5:] = .5*(1+np.cos(np.pi*np.arange(1, m5+1)/m5))
    rows = []
    for inc in ('S0', 'A0'):
        hp = Q.ring_channels(R_['patch', 'healthy', inc][0], lab); dp = Q.ring_channels(R_['patch', 'defect', inc][0], lab)
        plains = {k: Q.ring_channels(R_[k, inc][0], lab) for k in ('plain-flat', 'plain-mid')}
        for fc in Q.FREQS:
            for ch in ('S0', 'A0', 'SH0'):
                sc = {a: Q.env(Q.conv((dp[a, ch]-hp[a, ch])*taper, dt, fc)) for a in Q.ANGLES}; ringmax = max(v.max() for v in sc.values())
                for a in Q.ANGLES:
                    if ch == 'SH0' and a in (0, 180): continue
                    row = dict(incident=inc, frequency_hz=fc, channel=ch, angle=int(a))
                    for k, hq in plains.items():
                        diff = Q.env(Q.conv((hp[a, ch]-hq[a, ch])*taper, dt, fc)).max()
                        row[k] = dict(over_defect_signal_here=float(diff/sc[a].max()), over_ring_max_defect_signal=float(diff/ringmax))
                    rows.append(row)
    res = dict(rows=rows, summary={})
    for k in ('plain-flat', 'plain-mid'):
        for f_lo in (50e3, 100e3):
            sel = [r for r in rows if r['frequency_hz'] >= f_lo]
            res['summary'][f'{k}_from_{int(f_lo/1e3)}kHz'] = dict(
                max_over_defect_signal_here=max(r[k]['over_defect_signal_here'] for r in sel),
                max_over_ring_max_defect_signal=max(r[k]['over_ring_max_defect_signal'] for r in sel))
    runs = {p.stem: json.loads(p.read_text()) for p in OUT.glob('Q5-2.5*.json')}
    res['runs'] = {k: dict(dofs=v['dofs'], wall_s=v['wall_s'], peak_rss_bytes=v['peak_rss_bytes'],
                           process_lifetime_peak_bytes=v['process_lifetime_peak_bytes'],
                           peak_cupy_pool_bytes=v['peak_cupy_pool_bytes'], peak_device_used_bytes=v['peak_device_used_bytes']) for k, v in runs.items()}
    d = Path('docs/research-results/q5-recess-flat-plain'); d.mkdir(parents=True, exist_ok=True)
    (d/'results.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res['summary'], indent=1))
    worst = sorted(rows, key=lambda r: -r['plain-flat']['over_defect_signal_here'])[:5]
    for r in worst: print('worst plain-flat', r['incident'], int(r['frequency_hz']/1e3), r['channel'], r['angle'], '%.2e' % r['plain-flat']['over_defect_signal_here'])


if __name__ == '__main__':
    {'run': stage_run, 'analyze': stage_analyze}[sys.argv[1]]()
