"""DSM Stage 5 tests on the free-edge plate (docs/dsm-stage5-protocol.md): 5.8a, 5.8b, 5.9 and the 5.10 negative controls on
5.8b; plus two checks of the coupled solver (no limits in the protocol; reported): the zero-coupling regression against
examples.dsm_assemble and the truncation-time sensitivity (t0 = 300 vs 280 us).
  python -m examples.dsm_stage5_free <t58a|t58b|t59|t510|checks|all>
Runs: outputs/dsm/stage5/free_healthy_{T,R,S}_map, free_single_T (recess B), free_two_T (A + B).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_compare as dc

RES = Path('docs/research-results/dsm/stage5'); RUNS = Path('outputs/dsm/stage5')
CENTRE = {"A": (.115, .140), "B": (.265, .140), "Bs": (.275, .140)}; WIN = 250e-6; T_SPLIT = 125e-6   # v2: 150e-6 (amendment 1)
ENV_LIM, PH_LIM = 1e-2, 5e-3


def jdump(name, obj):
    if da.MAP_V2 is not None: name = name.replace('.json', '_v2.json')
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


_R = {}


def runs():
    if not _R: _R.update({x: da.load_run(RUNS/f'free_healthy_{x}_map') for x in 'TRS'})
    return _R


def asm(sites, *, walls, interact, scale=1., inc=None, wall_sites=None, t0=300e-6, receivers=('R', 'S')):
    R = runs(); run = R['T']; T, _ = da.load_table(); CW = da.W_table(run['dt'])
    out, info = aw.assemble_walls(run, R, list(sites), [CENTRE[s] for s in sites], T*scale, CW, plate='free', t_split=T_SPLIT,
                                  steps=len(run['volt']), receivers=list(receivers), walls=walls, interact=interact, t0=t0,
                                  inc_run=None if inc is None else R[inc], wall_sites=wall_sites)
    return out, info, run['dt']


def compare(o, dt, defect_run, label):
    S, _ = dc.direct_signals(RUNS/defect_run, RUNS/'free_healthy_T_map', ['R', 'S']); rows = []
    for m in ('R', 'S'):
        A = da.bursts_of(o[m]['y'], dt, dc.BURSTS)
        for fc in dc.BURSTS: rows.append(dict(case=label, rx=m, fc_kHz=fc/1e3, **dc.metrics(A[fc], S[(m, fc)], dt, fc, WIN)))
    for fc in dc.BURSTS:
        sel = [r for r in rows if r['fc_kHz'] == fc/1e3]; mx = max(r['norm_dir'] for r in sel)
        for r in sel: r['judged'] = bool(r['norm_dir'] >= 1e-2*mx)
    J = [r for r in rows if r['judged']]
    return rows, J, max(r['envelope'] for r in J), max(r['phase_periods'] for r in J)


def show(rows):
    for r in rows: print(f"  {r['rx']} {r['fc_kHz']:5.0f} kHz env {r['envelope']:.2e} ph {r['phase_periods']:.2e} {'J' if r['judged'] else '-'}")


def prefit():
    """All map fits of the free-plate tests, one batch per group (one basis per bin)."""
    R = runs()
    for g in ('B', 'A', 'Bs'):
        items = [(R['T'], False), (R['T'], True), (R['R'], True), (R['S'], True)]+([(R['R'], False)] if g == 'B' else [])
        for it in items: da.fit_positions([it], g, CENTRE[g], t_split=T_SPLIT, log=print)     # one at a time: ~0.6 GB (GPU runs share the RAM)


def t58a():
    o, info, dt = asm(['B'], walls=False, interact=False); rows, J, we, wp = compare(o, dt, 'free_single_T', 'no wall')
    res = dict(test='5.8a free edges, single recess B, no wall correction (report only)', worst_envelope=we, worst_phase=wp, rows=rows)
    jdump('t58a.json', res); print({k: v for k, v in res.items() if k != 'rows'}); show(rows); return res


def t58b():
    o, info, dt = asm(['B'], walls=True, interact=False); rows, J, we, wp = compare(o, dt, 'free_single_T', 'wall')
    res = dict(test='5.8b free edges, single recess B, with the wall correction', limit=dict(envelope=ENV_LIM, phase_periods=PH_LIM),
               worst_envelope=we, worst_phase=wp, passed=we <= ENV_LIM and wp <= PH_LIM, coupled=info, rows=rows)
    jdump('t58b.json', res); print({k: v for k, v in res.items() if k != 'rows'}); show(rows); return res


def t59():
    o, info, dt = asm(['A', 'B'], walls=True, interact=True); rows, J, we, wp = compare(o, dt, 'free_two_T', 'two')
    res = dict(test='5.9 free edges, two recesses A + B, wall correction + all orders of interaction', limit=dict(envelope=ENV_LIM, phase_periods=PH_LIM),
               worst_envelope=we, worst_phase=wp, passed=we <= ENV_LIM and wp <= PH_LIM, coupled=info, rows=rows)
    o2, info2, _ = asm(['A', 'B'], walls=False, interact=True); _, _, we2, wp2 = compare(o2, dt, 'free_two_T', 'two, no wall')
    o3, info3, _ = asm(['A', 'B'], walls=False, interact=False); _, _, we3, wp3 = compare(o3, dt, 'free_two_T', 'two, uncoupled')
    res['report'] = {'interaction only (no wall)': dict(worst_envelope=we2, worst_phase=wp2),
                     'superposition (no wall, no interaction)': dict(worst_envelope=we3, worst_phase=wp3)}
    jdump('t59.json', res); print({k: v for k, v in res.items() if k != 'rows'}); show(rows); return res


def t510():
    cases = {'table x 1.1': dict(scale=1.1), 'table x (-1)': dict(scale=-1.), 'defect shifted 10 mm (Bs)': dict(sites=['Bs']),
             'wrong transmitter (R incident map)': dict(inc='R')}
    out = {}; stop = False
    for name, kw in cases.items():
        sites = kw.pop('sites', ['B']); o, info, dt = asm(sites, walls=True, interact=False, **kw)
        rows, J, we, wp = compare(o, dt, 'free_single_T', name)
        med = float(np.median([max(r['envelope']/ENV_LIM, r['phase_periods']/PH_LIM) for r in J]))
        clear = (we >= 3*ENV_LIM or wp >= 3*PH_LIM) and med > 1.
        out[name] = dict(worst_envelope=we, worst_phase=wp, median_row_over_limit=med, clearly_fails=bool(clear), rows=rows)
        print(name, {k: v for k, v in out[name].items() if k != 'rows'}, flush=True); stop |= not clear
    res = dict(test='5.10 negative controls on 5.8b: must clearly fail (worst >= 3 x limit and median judged row over the limit)',
               controls=out, all_clearly_fail=not stop, STOP=stop)
    jdump('t510_free.json', res); return res


def checks():
    """(i) walls = interact = False reproduces examples.dsm_assemble.assemble; (ii) t0 sensitivity of 5.8b."""
    R = runs(); run = R['T']; T, _ = da.load_table(); CW = da.W_table(run['dt']); steps = len(run['volt'])
    ref = da.assemble(run, R, 'B', CENTRE['B'], T, CW, t_split=T_SPLIT, steps=steps, receivers=['R', 'S'])
    o, _, dt = asm(['B'], walls=False, interact=False)
    reg = max(float(np.abs(o[m]['y']-ref[m]['y']).max()/np.abs(ref[m]['y']).max()) for m in ('R', 'S'))
    o1, _, _ = asm(['B'], walls=True, interact=False, t0=300e-6); o2, _, _ = asm(['B'], walls=True, interact=False, t0=280e-6)
    rows = []
    for m in ('R', 'S'):
        A1, A2 = da.bursts_of(o1[m]['y'], dt, dc.BURSTS), da.bursts_of(o2[m]['y'], dt, dc.BURSTS)
        for fc in dc.BURSTS: rows.append(dict(rx=m, fc_kHz=fc/1e3, **dc.metrics(A2[fc], A1[fc], dt, fc, WIN)))
    res = dict(test='coupled-solver checks (report): (i) zero coupling vs dsm_assemble, max |dy| / max |y|; (ii) 5.8b assembled with '
                    't0 = 280 vs 300 us (envelope / phase of the difference)', regression=reg,
               t0_sensitivity=dict(worst_envelope=max(r['envelope'] for r in rows), worst_phase=max(r['phase_periods'] for r in rows), rows=rows))
    jdump('t5_free_checks.json', res); print({k: (v if k != 't0_sensitivity' else {a: b for a, b in v.items() if a != 'rows'}) for k, v in res.items()}); return res


if __name__ == '__main__':
    t0 = time.time(); a = sys.argv[1]
    if '--v2' in sys.argv: da.MAP_V2 = dict(ramp=25e-6, end=WIN); T_SPLIT = 150e-6     # docs/dsm-stage5-amendment1.md
    fns = dict(prefit=prefit, checks=checks, t58a=t58a, t58b=t58b, t59=t59, t510=t510)
    for k in (fns if a == 'all' else [a]): print('==', k, flush=True); fns[k]()
    print(f'{time.time()-t0:.0f} s')
