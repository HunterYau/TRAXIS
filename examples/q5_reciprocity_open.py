"""Open-receiver reciprocity on the Step 5 layout (user decision 3, 2026-12-14). Report only.

python -m examples.q5_reciprocity_open <run TAG DRIVE | analyze | channels>

Everything below is fixed BEFORE any result of these runs.

Electrode conditions = those of every 8-PZT run: the transmitter is voltage-driven (1 V impulse at step 0, then 0 V,
i.e. shorted), the other PZT is open. Exact relation (examples.q5_plate8_protocol, docs/q5-reciprocity-open.md):
    V_B^(A) * Q_B^(B) = V_A^(B) * Q_A^(A),   Q_x^(x) = C_x (V_x - w_x),   w_x = the transmitter's G u / C channel.
Model: the Step 5 layout (examples.q5_step5_layout) as its reciprocity pair RECIP-AB / RECIP-BA: coarse mesh, defect
(recess elements dropped), absorbing frame and bond dashpots on, A bond 30 um, B bond 60 um (so the layout is not
mirror symmetric), NCE51; the only difference from RECIP-AB/BA is the receiver: open instead of shorted.
dt0 = layout_plan dt_aux_s (4.6124 ns, the RECIP pair's step), record 450 us, no probes, residual check every 1000 steps.
One fresh process per run. Runs (tag x drive A / B):
  default     SolverConfig() (adopted stack: ME4 2x, plate 'auto' = FP32 on the RTX 3060 Ti)   <- the FIXED CHECK
  me4x2-fp64  as default, plate_precision='fp64'                                            (diagnostic)
  me4x1-fp64  ME4 at dt0 (me4_multiple=1), FP64                                             (diagnostic)
  cd-fp64     central difference at dt0, FP64                                               (diagnostic)
  cd-fp32     central difference at dt0, FP32                                               (diagnostic)
Check (default only): bursts (5-cycle Hann, the 8 frequencies, whole record) of both sides,
  max |lhs - rhs| / max |rhs| <= 1e-5 at every frequency. The plain V_B^(A) vs V_A^(B) is reported alongside.
Diagnostics (report only, no pass/fail): same measure for every tag.
Prediction written before the runs (from the engine's equations and tests/test_port_reciprocity.py): the relation is an
exact identity of the CD update, so cd-fp64 should be at roundoff (<= 1e-10); under ME4 the open receiver's g g'/C term
is applied inside z = u - dt^2/12 M^-1 K u, so it enters squared and the identity has an O(dt^2) defect:
me4x2-fp64 / me4x1-fp64 ~ 4. FP32 adds its own noise floor (cd-fp32 - cd-fp64).
"""
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

OUT = Path('outputs/q5-reciprocity-open'); DOCS = Path('docs/research-results/q5-reciprocity-open')
L_US = 450
TAGS = {'default': {}, 'me4x2-fp64': dict(plate_precision='fp64'), 'me4x1-fp64': dict(plate_precision='fp64', me4_multiple=1),
        'cd-fp64': dict(plate_precision='fp64', time_scheme='cd'), 'cd-fp32': dict(plate_precision='fp32', time_scheme='cd')}
ORDER = [(t, d) for t in TAGS for d in ('A', 'B')]


def build(drive, config):
    from examples import q5_step5_layout as S5
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.q5_solver import CoupledSolver
    from traxis.sparse_pzt import build_body
    m = S5.MESHES['coarse']
    pz = [dict(c=(x, 0.), R=.0035, **m['pzt']) for x in (S5.XA, S5.XB)]
    mesh = build_mesh(S5.LX, S5.LY, m['h'], S5.TH, pzt_patches=pz, recess=dict(c=(S5.XR, 0.), R=S5.RR, depth=S5.DEPTH, **m['recess']))
    hm, _ = plate_material(); pm, _ = pzt_material()
    base, fixed, info = host_system(mesh, hm, defect=True, deterministic=True)
    elec = ('voltage', 'open') if drive == 'A' else ('open', 'voltage')
    bonds = (S5.bond(30e-6), S5.bond(60e-6)); first = 3*len(mesh.points); bodies = []
    for p, e, bd in zip(mesh.patches, elec, bonds):
        b = build_body(mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                       first_dof=first, bond=bd, body_mass=config.body_mass); bodies.append(b); first = b.next_dof
    eta = frame_eta(mesh.points, S5.LX, S5.LY, S5.W)
    return CoupledSolver(config, base, fixed, bodies, eta, mesh=mesh, material=hm, defect=True), bodies


def run(tag, drive):
    import psutil
    from examples import q5_step5_layout as S5
    from traxis.q5_solver import SolverConfig, json_meta
    cfg = SolverConfig(**TAGS[tag]); d = OUT/f'{tag}-{drive}'; d.mkdir(parents=True, exist_ok=True)
    (d/'result.json').unlink(missing_ok=True)
    plan = json.loads((S5.OUT/'layout_plan.json').read_text()); dt0 = plan['_common']['dt_aux_s']
    s0 = math.ceil(L_US*1e-6/dt0-1e-9); t0 = time.perf_counter()
    try:
        print(f'{tag}-{drive}: building, free RAM {psutil.virtual_memory().available/1e9:.1f} GB', flush=True)
        solver, bodies = build(drive, cfg)
        act = 0 if drive == 'A' else 1; rec = (1, 0) if drive == 'A' else (0, 1)
        imp = np.zeros(s0); imp[0] = 1.
        last = [0.]
        def prog(done, tot, el):
            if el - last[0] > 30: last[0] = el; print(f'  {done}/{tot} steps, {el:.0f} s', flush=True)
        r = solver.run(dt0, imp, s0, actuator=act, receivers=rec, residual_check_every=1000, progress=prog)
        meta = dict(tag=tag, drive=drive, config=cfg.as_dict(), dt0_s=dt0, steps0=s0, receivers=['AB'[i] for i in rec],
                    capacitance_f=[float(b.cap) for b in bodies], record_convention='slot k = u^(k+1) at t = (k+1) dt; '
                    'columns: open receiver voltage, then the transmitter G u / C', **r.metadata)
        np.savez(d/'records.npz', volt=r.volt, dt=r.dt, meta=json_meta(meta))
        (d/'result.json').write_text(json.dumps(dict(completed=True, wall_s=r.wall_s, steps=r.steps, total_s=time.perf_counter()-t0,
                                                     max_residual=r.max_residual)))
        print(f'DONE {tag}-{drive}: {r.steps} steps, {r.wall_s:.0f} s, residual {r.max_residual:.2e}', flush=True)
    except Exception:
        (d/'result.json').write_text(json.dumps(dict(completed=False, error=traceback.format_exc()))); raise


def _load(tag, drive):
    z = dict(np.load(OUT/f'{tag}-{drive}'/'records.npz')); z['meta'] = json.loads(str(z['meta'])); return z


def analyze():
    from examples import q5_plate8_protocol as P
    res = dict(relation='V_B^(A) * Q_B^(B) = V_A^(B) * Q_A^(A)', limit=P.RECIPROCITY_LIMIT, fixed_check='default', tags={})
    for tag in TAGS:
        if not all((OUT/f'{tag}-{d}'/'records.npz').exists() for d in 'AB'): continue
        a, b = _load(tag, 'A'), _load(tag, 'B'); dt = float(a['dt'])
        if float(b['dt']) != dt: raise ValueError('time steps differ')
        n = min(len(a['volt']), len(b['volt'])); capA, capB = a['meta']['capacitance_f']
        if b['meta']['capacitance_f'] != [capA, capB]: raise ValueError('capacitances differ between the runs')
        v_b_a, w_a = a['volt'][:, 0], a['volt'][:, 1]; v_a_b, w_b = b['volt'][:, 0], b['volt'][:, 1]
        lhs, rhs = P.port_reciprocity_sides(v_b_a, w_a, capA, v_a_b, w_b, capB, n)
        ex = P.burst_mismatch(lhs, rhs, dt, n); pl = P.burst_mismatch(v_b_a, v_a_b, dt, n)
        res['tags'][tag] = dict(dt_s=dt, steps=n, config=a['meta']['config'], plate_precision_used=a['meta']['solver']['plate_precision_used'],
                                capacitance_f=[capA, capB], exact_relation=ex, worst_exact=max(ex.values()), plain_vv=pl, worst_plain=max(pl.values()),
                                max_residual=max(a['meta']['max_residual'], b['meta']['max_residual']))
        if tag == 'default': res['tags'][tag]['passed'] = bool(max(ex.values()) <= P.RECIPROCITY_LIMIT)
    t = res['tags']
    if 'me4x2-fp64' in t and 'me4x1-fp64' in t: res['me4_dt_ratio'] = t['me4x2-fp64']['worst_exact']/t['me4x1-fp64']['worst_exact']
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'analysis.json').write_text(json.dumps(res, indent=1))
    for k, v in t.items(): print(f"{k:11s} exact {v['worst_exact']:.2e}  plain {v['worst_plain']:.2e}  {v.get('passed', '')}")
    if 'me4_dt_ratio' in res: print('ME4 2x / 1x:', res['me4_dt_ratio'])
    return res


def channels():
    """Added after the runs (report only, no pass/fail): each recorded channel and both relation sides, on bursts,
    vs cd-fp64; and receiver voltages vs me4x1-fp64. Writes channels.json next to analysis.json."""
    from examples import q5_plate8_protocol as P
    from traxis.record_time import burst_response

    def q(tag):
        a, b = _load(tag, 'A'), _load(tag, 'B'); n = min(len(a['volt']), len(b['volt'])); cA, cB = a['meta']['capacitance_f']
        lhs, rhs = P.port_reciprocity_sides(a['volt'][:, 0], a['volt'][:, 1], cA, b['volt'][:, 0], b['volt'][:, 1], cB, n)
        return float(a['dt']), dict(V_B_of_A=a['volt'][:n, 0], V_A_of_B=b['volt'][:n, 0], w_A=a['volt'][:n, 1], w_B=b['volt'][:n, 1], lhs=lhs, rhs=rhs)

    def diff(x, dx, r, dr):
        s = int(round(dx/dr)); out = {}
        for f in P.FREQS:
            _, yr = burst_response(r, dr, f); _, y = burst_response(x, dx, f); yr = yr[s-1::s][:len(y)]; y = y[:len(yr)]
            out[f'{f/1e3:g}'] = float(np.max(np.abs(y-yr))/np.max(np.abs(yr)))
        return out
    data = {t: q(t) for t in TAGS}; res = dict(vs_cd_fp64={}, receiver_vs_me4x1_fp64={})
    dr, R = data['cd-fp64']; d1, R1 = data['me4x1-fp64']
    for t, (dt, Q) in data.items():
        if t != 'cd-fp64': res['vs_cd_fp64'][t] = {k: diff(Q[k], dt, R[k], dr) for k in Q}
        if t != 'me4x1-fp64': res['receiver_vs_me4x1_fp64'][t] = {k: diff(Q[k], dt, R1[k], d1) for k in ('V_B_of_A', 'V_A_of_B')}
    (DOCS/'channels.json').write_text(json.dumps(res, indent=1))
    for t, v in res['vs_cd_fp64'].items(): print(t, {k: f"{max(e.values()):.2e}" for k, e in v.items()})
    for t, v in res['receiver_vs_me4x1_fp64'].items(): print('rx vs me4x1', t, {k: f"{max(e.values()):.2e}" for k, e in v.items()})
    return res


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'analyze': analyze()
    elif sys.argv[1] == 'channels': channels()
    else: raise SystemExit(__doc__)
