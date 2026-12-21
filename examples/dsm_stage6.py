"""DSM Stage 6: validation on the 500 x 500 mm plate (docs/dsm-stage6-protocol.md) with the symmetry rotation (stage 4f).

Transmitters P1, P2 (direct runs on the shared mesh: healthy with maps, single = B removed, two = A + B removed);
receivers: the other 7 PZTs. Receiver maps of P3..P8 come from the P1 / P2 healthy maps by the square symmetry: if
m = g(s) (g in D4, s in {P1, P2}), then u^(m)(p) = R_g u^(s)(g^-1 p), so the map of m at a recess site c is the map of s at
g^-1(c) (one of the 16 recorded image positions) with its points mapped by g and its vectors rotated by R_g. The charge
kernel of m is that of s (same PZT, same bond, symmetric mesh).
  python -m examples.dsm_stage6 <healthy|prefit|case1|case2|case3|all>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_compare as dc
from examples.dsm_stage1 import PZT8, REC500

RES = Path('docs/research-results/dsm/stage6'); RUNS = Path('outputs/dsm/stage3')
L = 500.; WIN = 400e-6; T_SPLIT = 200e-6; ENV_LIM, PH_LIM = 1e-2, 5e-3
# D4 operations p' = R p + t (mm), in the order of examples.dsm_stage1.images
OPS = [(np.eye(2), (0, 0)), (np.array([[0, 1], [1, 0]]), (0, 0)), (np.array([[-1, 0], [0, 1]]), (L, 0)), (np.array([[1, 0], [0, -1]]), (0, L)),
       (-np.eye(2), (L, L)), (np.array([[0, -1], [1, 0]]), (L, 0)), (np.array([[0, 1], [-1, 0]]), (0, L)), (np.array([[0, -1], [-1, 0]]), (L, L))]


def jdump(name, obj):
    if da.MAP_V2 is not None: name = name.replace('.json', '_v2.json')
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def g_apply(j, p):
    R, t = OPS[j]; return R@np.asarray(p, float)+np.asarray(t, float)


def g_inv(j, p):
    R, t = OPS[j]; return R.T@(np.asarray(p, float)-np.asarray(t, float))


def source_of(m):
    """(s, j) with g_j(s) = m, s in (P1, P2)."""
    for s in ('P1', 'P2'):
        for j in range(8):
            if np.allclose(g_apply(j, PZT8[s]), PZT8[m]): return s, j
    raise KeyError(m)


_R = {}


def run(name):
    if name not in _R: _R[name] = da.load_run(RUNS/name)
    return _R[name]


def group_at(runh, c_mm):
    """Name of the map group centred at c_mm."""
    mn = np.load(Path(runh['dir'])/'map_nodes.npz')
    for nm, cc in zip(mn['names'], mn['centres_mm']):
        if np.allclose(cc, c_mm): return str(nm)
    raise KeyError(c_mm)


def site_fit(m, site, *, charge, tx_for_inc=None):
    """Fit of PZT m's healthy map (voltage- or charge-driven) at recess site ('A'/'B'), through the symmetry if m is not
    P1/P2."""
    c = np.array(REC500[site], float)
    if m in ('P1', 'P2'):
        rh = run(f'healthy_{m}_map'); return da.fit_position(rh, group_at(rh, c), c/1e3, charge=charge, t_split=T_SPLIT)
    s, j = source_of(m); rh = run(f'healthy_{s}_map'); src_c = g_inv(j, c); R = OPS[j][0].astype(float)
    fpt = lambda xy, j=j: (OPS[j][0]@(xy.T*1e3)).T/1e3+np.asarray(OPS[j][1], float)/1e3
    return da.fit_position(rh, group_at(rh, src_c), c/1e3, charge=charge, t_split=T_SPLIT, transform=(R, fpt, f'g{j}to{site}'))


def assemble(tx, sites, *, walls, interact, receivers):
    """Uses dsm_assemble_walls with the receiver fits supplied through a patched fit_position (symmetry)."""
    rh = run(f'healthy_{tx}_map'); T, _ = da.load_table(); CW = da.W_table(rh['dt'])
    orig = da.fit_position
    def fp(r, name, centre, *, charge=False, t_split=None, **kw):
        if isinstance(r, dict) and r.get('_sym'): return site_fit(r['_m'], name[0], charge=charge)     # group 'A0' -> site 'A'
        return orig(r, name, centre, charge=charge, t_split=t_split, **kw)
    rx = {m: dict(_sym=True, _m=m) for m in receivers}
    da.fit_position = fp
    try:
        # incident / transmitter maps at the true site groups of the transmitter run (group names = 'A0' / 'B0')
        out, info = aw.assemble_walls(rh, rx, [f'{s}0' for s in sites], [np.array(REC500[s])/1e3 for s in sites], T, CW, plate='val',
                                      t_split=T_SPLIT, steps=len(rh['volt']), receivers=list(receivers), walls=walls, interact=interact,
                                      t0=420e-6, wall_sites=list(sites))
    finally:
        da.fit_position = orig
    return out, info, rh['dt']


def compare(o, dt, tx, defect, receivers, label):
    S, _ = dc.direct_signals(RUNS/f'{defect}_{tx}', RUNS/f'healthy_{tx}_map', receivers); rows = []
    for m in receivers:
        A = da.bursts_of(o[m]['y'], dt, dc.BURSTS)
        for fc in dc.BURSTS: rows.append(dict(case=label, tx=tx, rx=m, fc_kHz=fc/1e3, **dc.metrics(A[fc], S[(m, fc)], dt, fc, WIN)))
    for fc in dc.BURSTS:
        sel = [r for r in rows if r['fc_kHz'] == fc/1e3]; mx = max(r['norm_dir'] for r in sel)
        for r in sel:
            r['judged'] = bool(r['norm_dir'] >= 1e-2*mx); r['passed'] = bool(r['envelope'] <= ENV_LIM and r['phase_periods'] <= PH_LIM)
    return rows


def case(k):
    sites, walls, interact, defect = {1: (['B'], False, False, 'single'), 2: (['B'], True, False, 'single'), 3: (['A', 'B'], True, True, 'two')}[k]
    rows = []; infos = {}
    for tx in ('P1', 'P2'):
        rec = [m for m in PZT8 if m != tx]; o, info, dt = assemble(tx, sites, walls=walls, interact=interact, receivers=rec)
        rows += compare(o, dt, tx, defect, rec, f'case {k}'); infos[tx] = info
    J = [r for r in rows if r['judged']]
    res = dict(test=f'Stage 6 case {k}: sites {sites}, walls {walls}, interaction {interact}', limit=dict(envelope=ENV_LIM, phase_periods=PH_LIM),
               judged=len(J), passed_rows=sum(r['passed'] for r in J), worst_envelope=max(r['envelope'] for r in J),
               worst_phase=max(r['phase_periods'] for r in J), all_passed=all(r['passed'] for r in J), coupled=infos, rows=rows)
    jdump(f'case{k}.json', res); print({a: b for a, b in res.items() if a not in ('rows', 'coupled')})
    for r in rows: print(f"  {r['tx']}->{r['rx']} {r['fc_kHz']:5.0f} env {r['envelope']:.2e} ph {r['phase_periods']:.2e} {'J' if r['judged'] else '-'}{'' if r['passed'] else ' FAIL'}")
    return res


def healthy():
    """Healthy part (reported): mirror-symmetric pairs of direct healthy records (mesh symmetry) as v3 bursts."""
    from examples.dataset_step2_axisym import band_v4, bursts
    rows = []
    for tx, pairs in (('P1', [('P2', 'P8'), ('P3', 'P7'), ('P4', 'P6')]), ('P2', [('P1', 'P3'), ('P8', 'P4'), ('P7', 'P5')])):
        r = dc.load_records(RUNS/f'healthy_{tx}_map'); dt = r['dt']
        for a, b in pairs:
            ya, yb = r['volt'][:, r['ids'].index(a)], r['volt'][:, r['ids'].index(b)]
            for fc in dc.BURSTS:
                A = band_v4(bursts(ya, dt, [fc])[fc], dt); B = band_v4(bursts(yb, dt, [fc])[fc], dt)
                rows.append(dict(tx=tx, pair=f'{a}~{b}', fc_kHz=fc/1e3, **dc.metrics(A, B, dt, fc, WIN)))
    res = dict(test='healthy symmetry: direct healthy records of mirror-image receiver pairs (report)', worst_envelope=max(x['envelope'] for x in rows),
               worst_phase=max(x['phase_periods'] for x in rows), rows=rows)
    jdump('healthy_symmetry.json', res); print({a: b for a, b in res.items() if a != 'rows'}); return res


def prefit():
    """All fits in batches per (source run, group)."""
    for s in ('P1', 'P2'):
        rh = run(f'healthy_{s}_map'); mn = np.load(Path(rh['dir'])/'map_nodes.npz')
        print(s, 'groups', list(mn['names']), flush=True)
    for tx in ('P1', 'P2'):
        for site in ('A', 'B'):
            c = np.array(REC500[site]); rh = run(f'healthy_{tx}_map'); g = group_at(rh, c)
            da.fit_positions([(rh, False), (rh, True)], g, c/1e3, t_split=T_SPLIT, log=print)
    for m in PZT8:
        if m in ('P1', 'P2'): continue
        for site in ('A', 'B'): site_fit(m, site, charge=True)


if __name__ == '__main__':
    t0 = time.time(); a = sys.argv[1]
    if '--v2' in sys.argv: da.MAP_V2 = dict(ramp=25e-6, end=WIN); T_SPLIT = 225e-6     # docs/dsm-stage5-amendment1.md
    fns = dict(healthy=healthy, prefit=prefit, case1=lambda: case(1), case2=lambda: case(2), case3=lambda: case(3))
    for k in (fns if a == 'all' else [a]): print('==', k, flush=True); fns[k]()
    print(f'{time.time()-t0:.0f} s')
