"""Step 1: plate grid refinement under the Q5 PZT (uniform grid, so the whole slab is refined).
h = 2.5 mm vs 1.667 mm, same slab, frame, PZTs, probes and a common dt. python -m ... <run|analyze> <out>"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_pzt_refinement as R

GRIDS = {'Q5-h2.5': .0025, 'Q5-h1.667': R.SIDE/102}
PASS = .01   # pointwise, outside the ~283 kHz dip


def build(h, pm):
    R.H = h; lay = R.layout(); a, r, sysm = R.coupled(lay, 'Q5', pm)
    return lay, a, r, sysm


def stage_run(out):
    import cupy as cp
    import psutil
    from traxis.pzt_slab import SlabRun
    pm = R.material(); meta = {}
    for tag, h in GRIDS.items():
        R.H = h; lay = R.layout(); nd = lay.screen['vector_dofs']
        print(f'ESTIMATE setup {tag}: host DOFs {nd:,}, free RAM {psutil.virtual_memory().available/1e9:.1f} GB', flush=True)
        lay, a, r, sysm = build(h, pm)
        meta[tag] = dict(h_m=h, host_dofs=nd, stable_dt_s=sysm.stable_dt_s, patch=[len(p.indices) for p in sysm.body_patches])
        print(tag, meta[tag], flush=True); del a, r, sysm; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    dt = .95*min(m['stable_dt_s'] for m in meta.values()); steps = int(round(R.T_REC/dt)); print('COMMON DT', dt, steps, flush=True)
    for tag, h in GRIDS.items():
        path = out/f'{tag}.npz'
        if path.exists() and abs(float(np.load(path)['dt'])-dt) < 1e-18: print('SKIP', tag); continue
        lay, a, r, sysm = build(h, pm); nd = lay.screen['vector_dofs']
        dense = sum(3*len(p.indices)**2*8 for p in sysm.body_patches)
        est = steps*(nd*1.35e-9+dense/350e9); mem = cp.get_default_memory_pool().used_bytes()+12*nd*8
        print(f'ESTIMATE {tag}: DOFs {nd:,}, steps {steps}, ~{est:.0f} s, device ~{mem/1e9:.2f} GB, '
              f'RSS {psutil.Process().memory_info().rss/1e9:.2f} GB', flush=True)
        if est > R.LIMIT_S or mem > R.LIMIT_B: raise RuntimeError(f'{tag} exceeds the small-test limits')
        imp = np.zeros(steps); imp[0] = 1.; t0 = time.perf_counter()
        res = SlabRun(sysm, R.eta_host(lay), dt, actuator=a, receivers=[r], probes=R.probes(lay)).run(imp, steps)
        meta[tag].update(wall_s=time.perf_counter()-t0, dt_s=dt, steps=steps)
        np.savez(path, disp=res.disp, volt=res.volt, dt=dt); print('DONE', tag, f'{meta[tag]["wall_s"]:.0f} s', flush=True)
        del a, r, sysm, res; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    (out/'step1_meta.json').write_text(json.dumps(meta, indent=1))


def stage_analyze(out):
    from examples.q5_pzt_compare import compare, show
    rows = compare(np.load(out/'Q5-h2.5.npz'), np.load(out/'Q5-h1.667.npz')); show(rows, 'h2.5 vs 1.667')
    outside = [r for r in rows if not r['in_dip']]; worst = max(r['envelope_err'] for r in outside)
    verdict = dict(worst_pointwise_envelope_outside_dip=worst, passed=worst < PASS,
                   worst_peak_relative_all=max(r['peak_relative_err'] for r in rows))
    print(verdict)
    R.DOCS.mkdir(parents=True, exist_ok=True)
    (R.DOCS/'step1_plate_refine.json').write_text(json.dumps(dict(rows=rows, verdict=verdict,
        meta=json.loads((out/'step1_meta.json').read_text())), indent=1))


if __name__ == '__main__':
    stage, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    {'run': stage_run, 'analyze': stage_analyze}[stage](out)
