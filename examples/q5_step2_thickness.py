"""Step 2: C2 setup with Q5-in-plane PZT bodies of order 3 and 2 through the 0.2 mm thickness, vs the
Q5 body (existing C2 run). Same dt, windows, taper and metrics as the plate-refinement check.
python -m examples.q5_step2_thickness <run|analyze> <out>  (out = the q5-rim output folder)"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_rim_refinement as Q

ZORDERS = (3, 2)


def stage_run(out, orders):
    import cupy as cp
    import psutil
    from examples.q5_pzt_refinement import material
    setup = json.loads((out/'setup.json').read_text()); dt, steps = setup['dt_s'], setup['steps']; meta = {}
    for z in orders:
        tag = f'C2-z{z}'; path = out/f'{tag}.npz'
        slab, probes, info = Q.build('C2', material(), z_order=z)
        step = Q.step_time(slab, probes, dt, steps=200); est = steps*step
        info.update(step_s=step, device_bytes=int(cp.get_default_memory_pool().total_bytes()), rss_bytes=psutil.Process().memory_info().rss)
        print(f"ESTIMATE {tag}: {info['vector_dofs']:,} host DOFs, bodies {[b['tied']+b['free'] for b in info['bodies']]}, "
              f"coupled dt {info['coupled_dt_s']*1e9:.2f} ns, {steps} steps at {dt*1e9:.3f} ns, ~{est:.0f} s, "
              f"device {info['device_bytes']/1e9:.2f} GB, RSS {info['rss_bytes']/1e9:.2f} GB", flush=True)
        if est > Q.LIMIT_S or info['device_bytes'] > Q.LIMIT_B or info['rss_bytes'] > Q.LIMIT_B: raise RuntimeError('limit')
        imp = np.zeros(steps); imp[0] = 1.; t0 = time.perf_counter()
        res = slab.run(dt, imp, steps, probes=probes); info['wall_s'] = time.perf_counter()-t0
        np.savez(path, disp=res.disp, volt=res.volt, dt=dt, wall_s=info['wall_s']); print('DONE', tag, f"{info['wall_s']:.0f} s", flush=True)
        (out/f'{tag}.json').write_text(json.dumps(info, indent=1)); del slab, res; gc.collect(); cp.get_default_memory_pool().free_all_blocks()


def stage_analyze(out):
    ref = np.load(out/'C2.npz'); res = {}
    setup = json.loads((out/'setup.json').read_text())
    res['C2 (Q5 body)'] = dict(coupled_dt_s=setup['configs']['C2']['coupled_dt_s'],
                               body_dofs=[b['tied']+b['free'] for b in setup['configs']['C2']['bodies']])
    for z in ZORDERS:
        tag = f'C2-z{z}'; rows = Q.compare(np.load(out/f'{tag}.npz'), ref)
        judged = [r for r in rows if r['frequency_hz'] >= 100e3 and not r['in_dip']]
        dip = [r for r in rows if r['in_dip']]
        info = json.loads((out/f'{tag}.json').read_text())
        res[tag] = dict(coupled_dt_s=info['coupled_dt_s'], body_dofs=[b['tied']+b['free'] for b in info['bodies']], wall_s=info['wall_s'],
                        judged_env_pre=max(r['env_pre'] for r in judged), judged_phase_pre=max(r['phase_pre'] for r in judged),
                        judged_peakrel_pre=max(r['peakrel_pre'] for r in judged), judged_env_full=max(r['env_full'] for r in judged),
                        dip_env_full=max(r['env_full'] for r in dip), dip_peakrel_full=max(r['peakrel_full'] for r in dip),
                        env_50k_full_frame_affected=max(r['env_full'] for r in rows if r['frequency_hz'] == 50e3),
                        passed=max(r['env_pre'] for r in judged) < .01, rows=rows)
        print(tag, {k: (f'{100*v:.2f}%' if isinstance(v, float) and v < 1 and 'dt' not in k and 'wall' not in k else v)
                    for k, v in res[tag].items() if k != 'rows'})
    Q.DOCS.mkdir(parents=True, exist_ok=True); (Q.DOCS/'step2_thickness.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    stage, out = sys.argv[1], Path(sys.argv[2])
    if stage == 'run': stage_run(out, [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else ZORDERS)
    else: stage_analyze(out)
