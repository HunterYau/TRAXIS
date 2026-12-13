"""Adoption wiring checks (Step 3 of the adoption request; small tests, each <= 10 min, fresh process per run).

Runs go through the wired runner examples/q5_step5_layout.py (new defaults: records in outputs/q5-step5/adopted/;
--plate-precision fp64: outputs/q5-step5/adopted-fp64/) or, for the legacy reference, through the same layout builder with
SolverConfig.legacy() and the deterministic host kernel of the original reference runs (outputs/q5-speedup-a).

  legacy CASE      --legacy-reference path on the Step 5 layout -> outputs/q5-adoption/legacy-CASE.npz
  analyze          checks 1-4 -> docs/research-results/q5-adoption/wiring.json

Fixed criteria (set before any run):
  1. default C-D, C-H bitwise identical to the round-2 best stack (outputs/q5-speedup-tests-2/C-?-ig-me4x2.npz)
  2. legacy C-D bitwise identical to the original reference outputs/q5-speedup-a/C-D-consistent.npz. That path is not run-to-run
     bitwise reproducible (atomic reductions in the body CG; round (a): repeats differ by 2.5e-13), so it is reported with
     the reference's own repeat spread (C-D-consistent vs C-D-consistent-rep); PASS = bitwise, or no larger than 10 x that spread
  3. plate_precision fp64 with the new stack: reciprocity <= 1e-5 (bursts, 8 frequencies); vs the reference within the round-2
     limits (envelope <= 0.3%, phase <= 0.002 periods, packet arrival <= 0.005 periods); ms/step reported
  4. h and j off in the default run's metadata; default ms/step within 5% of the round-2 C-D-ig-me4x2 (4.398 ms/step)
"""
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_speedup_tests2 as T2
from examples import q5_step5_layout as S5

OUT = Path('outputs/q5-adoption'); DOCS = Path('docs/research-results/q5-adoption')
ADOPTED, FP64 = S5.OUT/'adopted', S5.OUT/'adopted-fp64'
RECIP_LIMIT = 1e-5


def legacy(case):
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_solver import SolverConfig, json_meta
    OUT.mkdir(parents=True, exist_ok=True); path = OUT/f'legacy-{case}.npz'
    plan = json.loads((S5.OUT/'layout_plan.json').read_text()); dt, steps = plan['_common']['dt_main_s'], plan['_common']['steps_main']
    print(f'ESTIMATE legacy {case}: 2.62M DOFs, {steps} steps at {dt*1e9:.4f} ns, ~290 s (consistent FP64 reference), < 2 GB RAM, < 2.5 GB device; '
          f'free RAM {psutil.virtual_memory().available/1e9:.1f} GB', flush=True)
    plog = OUT/'progress'/f'legacy-{case}.log'; plog.parent.mkdir(parents=True, exist_ok=True); plog.write_text('')
    with PeakMonitor() as mon:
        solver, probes, info = S5.build(case, config=SolverConfig.legacy(), deterministic_host=True)
        imp = np.zeros(steps); imp[0] = 1.; t0 = time.perf_counter()

        def log(msg):
            with plog.open('a') as f: f.write(json.dumps(dict(phase='propagating', steps_completed=solver.slab.residual_log[-1]['step'],
                                                              requested_steps=steps, elapsed_seconds=time.perf_counter()-t0, detail=f'legacy {case}'))+'\n')
        r = solver.run(dt, imp, steps, actuator=0, receivers=(1, 0), probes=probes, residual_check_every=1000, log=log)
        del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta = dict(case=case, **r.metadata, **mon.peaks())
    np.savez(path, disp=r.disp, volt=r.volt, dt=r.dt, meta=json_meta(meta))
    (OUT/'progress'/f'legacy-{case}.result.json').write_text(json.dumps(dict(completed=True, wall_seconds=r.wall_s, error=None)))
    print('DONE legacy', case, f'{r.wall_s:.0f} s ({r.metadata["s_per_step"]*1e3:.2f} ms/step)', flush=True)


def _load(p):
    """Round-2 engine records are stored raw (member axis, voltages of all bodies in body order); T2._load maps member 0 to
    the run_fused receiver order (non-actuators then the actuator), the layout every other record uses."""
    return T2._load(p, 0)


def _bitwise(a, b):
    same = all(np.array_equal(a[k], b[k]) for k in ('disp', 'volt')) and a['disp'].shape == b['disp'].shape
    rel = max(float(abs(a[k]-b[k]).max()/abs(b[k]).max()) for k in ('disp', 'volt')) if a['disp'].shape == b['disp'].shape else None
    return dict(bitwise=bool(same), max_rel_to_peak=rel)


def _recip(ab, ba):
    from traxis.record_time import burst_response
    cap = ab['meta']['capacitance_f']; dt = ab['dt']; A = ab['volt'][:, 0]*cap[1]; B = ba['volt'][:, 0]*cap[0]; rows = []
    for fc in S5.FREQS:
        _, x = burst_response(A, dt, fc); _, y = burst_response(B, dt, fc); rows.append(dict(f_khz=fc/1e3, max_rel=float(abs(x-y).max()/abs(x).max())))
    w = max(r['max_rel'] for r in rows); return dict(worst=w, rows=rows, pass_=bool(w <= RECIP_LIMIT))


def _metrics(test, ref):
    out = {}
    for tag, args in (('defect', (test['C-D'], ref['C-D'])), ('healthy', (test['C-H'], ref['C-H'])),
                      ('defect_minus_healthy', (test['C-D'], ref['C-D'], test['C-H'], ref['C-H']))):
        s = T2.T1.judge(T2.rows(*args), T2.ENV)
        out[tag] = {k: s[k] for k in ('pass_', 'worst_envelope', 'worst_phase', 'worst_packet_arrival', 'failures', 'unmatched_packets')}
    out['pass_'] = all(out[t]['pass_'] for t in ('defect', 'healthy', 'defect_minus_healthy')); return out


def analyze():
    R2 = T2.OUT; A = T2.OUTA; res = dict(criteria=__doc__.split('Fixed criteria (set before any run):')[1].strip())
    # 1. default == round-2 best stack, bitwise
    c1 = {c: _bitwise(_load(ADOPTED/f'{c}.npz'), _load(R2/f'{c}-ig-me4x2.npz')) for c in ('C-D', 'C-H')}
    res['1_default_vs_round2_best'] = dict(cases=c1, pass_=all(v['bitwise'] for v in c1.values()))
    # 2. legacy == original reference (bitwise, or within the reference's own repeat spread)
    lg, ref, rep = _load(OUT/'legacy-C-D.npz'), _load(A/'C-D-consistent.npz'), _load(A/'C-D-consistent-rep.npz')
    a, spread = _bitwise(lg, ref), _bitwise(rep, ref)
    res['2_legacy_vs_reference'] = dict(legacy_vs_reference=a, reference_repeat_spread=spread,
                                        pass_=bool(a['bitwise'] or (a['max_rel_to_peak'] is not None and a['max_rel_to_peak'] <= 10*max(spread['max_rel_to_peak'], 1e-300))))
    # 3. fp64 precision with the new stack
    f = {c: _load(FP64/f'{c}.npz') for c in ('C-D', 'C-H', 'RECIP-AB', 'RECIP-BA')}
    refs = {c: _load(A/f'{c}-consistent.npz') for c in ('C-D', 'C-H')}
    rc = _recip(f['RECIP-AB'], f['RECIP-BA'])
    rc_ref = _recip(_load(S5.OUT/'RECIP-AB.npz'), _load(S5.OUT/'RECIP-BA.npz'))                     # Step 5 reference runs (FP64, CD)
    rc_def = _recip(_load(ADOPTED/'RECIP-AB.npz'), _load(ADOPTED/'RECIP-BA.npz')) if (ADOPTED/'RECIP-AB.npz').exists() else None
    m = _metrics({c: f[c] for c in ('C-D', 'C-H')}, refs)
    res['3_fp64'] = dict(precision_used={c: f[c]['meta']['solver']['plate_precision_used'] for c in f}, reciprocity=rc,
                         reciprocity_reference_step5=rc_ref, reciprocity_default_fp32=rc_def, vs_reference=m,
                         ms_per_step={c: f[c]['meta']['s_per_step']*1e3 for c in ('C-D', 'C-H')},
                         ms_per_dt0={c: f[c]['meta']['s_per_dt0']*1e3 for c in ('C-D', 'C-H')},
                         pass_=bool(rc['pass_'] and m['pass_'] and all(f[c]['meta']['solver']['plate_precision_used'] == 'fp64' for c in f)))
    # 4. h and j off by default; timing
    d = {c: _load(ADOPTED/f'{c}.npz')['meta'] for c in ('C-D', 'C-H')}; r2 = {c: _load(R2/f'{c}-ig-me4x2.npz')['meta']['s_per_step'] for c in d}
    rows = {c: dict(batched_transmitters=d[c]['solver']['batched_transmitters'], running_dft=d[c]['solver']['running_dft'],
                    config=d[c]['solver']['config'], plate_precision_used=d[c]['solver']['plate_precision_used'],
                    plate_precision_reason=d[c]['solver']['plate_precision_reason'], git=d[c]['git'],
                    ms_per_step=d[c]['s_per_step']*1e3, round2_ms_per_step=r2[c]*1e3, ratio=d[c]['s_per_step']/r2[c]) for c in d}
    res['4_h_j_off_and_timing'] = dict(cases=rows, pass_=all(not v['batched_transmitters'] and not v['running_dft'] and abs(v['ratio']-1) <= .05
                                                             for v in rows.values()))
    for k in [k for k in res if k[0].isdigit()]: print(k, 'PASS' if res[k]['pass_'] else 'FAIL', flush=True)
    print(json.dumps(res, indent=1, default=float)[:6000], flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'wiring.json').write_text(json.dumps(res, indent=1, default=float))


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'legacy': legacy(sys.argv[2])
    elif a == 'analyze': analyze()
    else: raise SystemExit(__doc__)
