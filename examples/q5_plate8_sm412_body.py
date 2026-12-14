"""Stage A check 3b: the Step 2 PZT body qualification (examples/q5_step2_thickness.py) repeated with SM412-fitted v2
instead of NCE51. Everything else is unchanged:
  - the C2 quarter-symmetry slab of examples/q5_rim_refinement (2.5 mm grid + conforming rim-aligned Q5 patches,
    quarter actuator 1 V impulse, half receiver open circuit, absorbing frame, probes at r = 15 / 25 mm);
  - reference = the refined Q5 x Q5 body (C2), test = the adopted Q5 x Q3 body (z_order 3), both with SM412-fitted;
  - dt by the Step 2 setup rule (examples.q5_rim_refinement.stage_setup): the earlier common dt (3.2517 ns, 27,678
    steps, outputs/q5-rim/setup.json) is kept if it is <= 0.95 x the smallest coupled stable step; otherwise
    dt = 0.95 x that step and steps = round(90 us / dt) (same 90 us record). SM412 lowers the Q5-body reference's
    stable step to 3.126 ns, so the rule gives 2.969 ns for both runs (reported as a difference from Step 2);
  - metrics and limit of Step 2 (examples.q5_rim_refinement.compare): "judged" = worst over 100-300 kHz outside the
    270-285 kHz dip, pointwise, before the first frame reflection; PASS if judged envelope < 1 %. Phase, dip and
    50 kHz (frame-affected) values are reported as before.
python -m examples.q5_plate8_sm412_body <setup | run <tag> | analyze>"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_rim_refinement as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/q5-8pzt/sm412-body'; DOCS = ROOT/'docs/research-results/q5-8pzt'
STEP2 = ROOT/'outputs/q5-rim/setup.json'
MATERIAL = 'sm412-fitted'
RUNS = {'C2-sm412': None, 'C2-z3-sm412': 3}           # Q5 x Q5 reference, Q5 x Q3 adopted body
LIMIT = .01


def material():
    from traxis.material_config import pzt_material
    return pzt_material(MATERIAL)


def stage_setup():
    import cupy as cp
    import psutil
    OUT.mkdir(parents=True, exist_ok=True); pm, pinfo = material(); old = json.loads(STEP2.read_text()); meta = {}
    for tag, z in RUNS.items():
        slab, probes, info = R.build('C2', pm, z_order=z)
        info['step_s'] = R.step_time(slab, probes, .9*info['coupled_dt_s'], steps=200)
        info.update(device_bytes=int(cp.get_default_memory_pool().total_bytes()), rss_bytes=psutil.Process().memory_info().rss,
                    estimate_s=old['steps']*info['step_s'])
        meta[tag] = info
        print(f"SETUP {tag}: {info['vector_dofs']:,} host DOFs, bodies {[b['tied']+b['free'] for b in info['bodies']]}, coupled dt "
              f"{info['coupled_dt_s']*1e9:.3f} ns, ~{info['estimate_s']:.0f} s, device {info['device_bytes']/1e9:.2f} GB, "
              f"RSS {info['rss_bytes']/1e9:.2f} GB", flush=True)
        del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    rule = .95*min(m['coupled_dt_s'] for m in meta.values()); keep = bool(old['dt_s'] <= rule)
    dt, steps = (old['dt_s'], old['steps']) if keep else (rule, int(round(R.T_REC/rule)))
    for m in meta.values(): m['estimate_s'] = steps*m['step_s']
    s = dict(material=pinfo, step2_dt_s=old['dt_s'], step2_steps=old['steps'], dt_rule_s=rule, step2_dt_allowed=keep, dt_s=dt, steps=steps, configs=meta)
    (OUT/'setup.json').write_text(json.dumps(s, indent=1))
    print('Step 2 dt', old['dt_s'], 'kept' if keep else f'above 0.95 x SM412 coupled step -> dt {dt} s, {steps} steps (Step 2 rule)', flush=True)


def stage_run(tag):
    """One run per fresh process (python -m examples.q5_plate8_sm412_body run <tag>); progress for the debug console."""
    import cupy as cp
    from examples.q5_fullplate_runs import Progress
    s = json.loads((OUT/'setup.json').read_text()); z = RUNS[tag]
    pm, _ = material(); dt, steps = s['dt_s'], s['steps']; m = s['configs'][tag]; d = OUT/tag; d.mkdir(parents=True, exist_ok=True)
    (d/'result.json').unlink(missing_ok=True); (d/'progress.log').unlink(missing_ok=True); prog = Progress(d/'progress.log', tag, steps, dt)
    if m['estimate_s'] > R.LIMIT_S or m['device_bytes'] > R.LIMIT_B or m['rss_bytes'] > R.LIMIT_B: raise RuntimeError('over a small-test limit')
    prog.event('building', extra=dict(detail=f"{tag}: ~{m['estimate_s']:.0f} s, {steps} steps at {dt*1e9:.4f} ns"))
    slab, probes, info = R.build('C2', pm, z_order=z)
    imp = np.zeros(steps); imp[0] = 1.; prog.event('propagating'); t0 = time.perf_counter()
    res = slab.run(dt, imp, steps, probes=probes); wall = time.perf_counter()-t0
    np.savez(OUT/f'{tag}.npz', disp=res.disp, volt=res.volt, dt=dt, wall_s=wall); print('DONE', tag, f'{wall:.0f} s', flush=True)
    prog.event('done', done=steps, extra=dict(detail=f'{tag} done in {wall:.0f} s')); prog.fh.close()
    (d/'result.json').write_text(json.dumps(dict(completed=True, wall_s=wall)))
    del slab, res; gc.collect(); cp.get_default_memory_pool().free_all_blocks()


def stage_analyze():
    s = json.loads((OUT/'setup.json').read_text()); ref = np.load(OUT/'C2-sm412.npz'); test = np.load(OUT/'C2-z3-sm412.npz')
    rows = R.compare(test, ref); judged = [r for r in rows if r['frequency_hz'] >= 100e3 and not r['in_dip']]; dip = [r for r in rows if r['in_dip']]
    res = dict(material=s['material'], dt_s=s['dt_s'], steps=s['steps'], step2_dt_s=s['step2_dt_s'], step2_dt_kept=s['step2_dt_allowed'], limit_judged_env_pre=LIMIT,
               reference=dict(tag='C2-sm412 (Q5 x Q5 body)', coupled_dt_s=s['configs']['C2-sm412']['coupled_dt_s'],
                              body_dofs=[b['tied']+b['free'] for b in s['configs']['C2-sm412']['bodies']], wall_s=float(ref['wall_s'])),
               test=dict(tag='C2-z3-sm412 (Q5 x Q3 body)', coupled_dt_s=s['configs']['C2-z3-sm412']['coupled_dt_s'],
                         body_dofs=[b['tied']+b['free'] for b in s['configs']['C2-z3-sm412']['bodies']], wall_s=float(test['wall_s'])),
               judged_env_pre=max(r['env_pre'] for r in judged), judged_phase_pre=max(r['phase_pre'] for r in judged),
               judged_peakrel_pre=max(r['peakrel_pre'] for r in judged), judged_env_full=max(r['env_full'] for r in judged),
               dip_env_full=max(r['env_full'] for r in dip), dip_peakrel_full=max(r['peakrel_full'] for r in dip),
               env_50k_full_frame_affected=max(r['env_full'] for r in rows if r['frequency_hz'] == 50e3), rows=rows)
    res['passed'] = bool(res['judged_env_pre'] < LIMIT)
    step2 = ROOT/'docs/research-results/q5-rim-refinement/step2_thickness.json'
    if step2.exists():
        o = json.loads(step2.read_text())['C2-z3']; res['nce51_step2'] = {k: o[k] for k in ('judged_env_pre', 'judged_phase_pre', 'judged_peakrel_pre', 'dip_env_full', 'env_50k_full_frame_affected', 'passed')}
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'sm412_body.json').write_text(json.dumps(res, indent=1))
    print({k: (f'{100*v:.3f}%' if isinstance(v, float) and v < 1 else v) for k, v in res.items() if k not in ('rows', 'material')}, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'run': stage_run(sys.argv[2])
    else: {'setup': stage_setup, 'analyze': stage_analyze}[sys.argv[1]]()
