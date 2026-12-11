"""Measurements for the full-plate plan (small local runs only, no full-plate runs).

(a) SM412-fitted v2: coupled stable step on the C2 quarter slab with the nominal 30 um bond (NCE51: 6.816 ns).
(b) Coarse Step 5 layout (defect, 2.63 M DOFs): default vs deterministic host kernel, 1000 steps each, run twice:
    wall time per step, peak RAM / device, bitwise reproducibility. Band-limited 300 kHz burst drive (no raw
    impulse analysis; only reproducibility of the recorded traces is compared).
(c) Same, deterministic host kernel + CPU body backend (the GPU body backend's sparse ops are not bitwise
    reproducible run to run, ~1e-15): 'kernel_cpu_bodies'.
python -m examples.q5_fullplate_prep <sm412|kernel|kernel_cpu_bodies>
"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
DOCS = Path('docs/research-results/q5-fullplate-plan'); STEPS = 1000


def sm412():
    import cupy as cp
    from examples.q5_step4_bond import T30, build
    from traxis.time_step import coupled_step
    out = {}
    for mat in ('nce51', 'sm412-fitted'):
        slab, _, info, bodies = build(dict(cfg='C2', bond=T30, material=mat)); _, rep = coupled_step(slab, None, log=None)
        out[mat] = dict(stable_dt_s=rep['stable_dt_s'], limit_dt_s=rep['limit_dt_s'], modelled_body_capacitance_f=[float(c) for c in slab.group.cap])
        print(mat, f"coupled stable {rep['stable_dt_s']*1e9:.4f} ns", flush=True); del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'sm412_v2_stable_step.json').write_text(json.dumps(out, indent=1))


def kernel():
    import cupy as cp
    import psutil
    from examples import q5_step5_layout as L
    from examples.q5_phase3_strip import burst
    from traxis.peak_monitor import PeakMonitor
    from traxis.sparse_pzt import SparseCoupledSlab
    from traxis import layout_slab
    plan = json.loads((L.OUT/'layout_plan.json').read_text()); dt = plan['_common']['dt_main_s']
    t = np.arange(STEPS)*dt; sig = burst(t, 300e3); res = {}
    orig = layout_slab.host_system
    for det in (False, True):
        layout_slab.host_system = lambda *a, **k: orig(*a, **{**k, 'deterministic': det})
        traces = []
        for rep in range(2):
            with PeakMonitor() as mon:
                slab, probes, info = L.build('C-D')
                print(f"ESTIMATE kernel det={det} rep {rep}: {slab.n:,} DOFs, {STEPS} steps, ~{STEPS*slab.n*5.3e-9*(2 if det else 1):.0f} s, "
                      f"free RAM {psutil.virtual_memory().available/1e9:.1f} GB", flush=True)
                slab.run(dt, sig, 20, probes=probes, receivers=(1, 0), log=lambda s: None)                  # warm-up / compile
                cp.cuda.Device().synchronize(); t0 = time.perf_counter()
                r = slab.run(dt, sig, STEPS, probes=probes, receivers=(1, 0), log=lambda s: None); wall = time.perf_counter()-t0
                traces.append(np.r_[r.disp.ravel(), r.volt.ravel()]); n = slab.n
                del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
            res[f'det={det} rep={rep}'] = dict(wall_s=wall, s_per_step=wall/STEPS, s_per_dof_step=wall/STEPS/n, dofs=n, **mon.peaks())
            print(res[f'det={det} rep={rep}'], flush=True)
        a, b = traces; res[f'det={det} reproducible'] = dict(bitwise=bool(np.array_equal(a, b)), max_rel=float(abs(a-b).max()/abs(a).max()))
        print(f'det={det}', res[f'det={det} reproducible'], flush=True)
        res.setdefault('_traces', {})[str(det)] = a
    layout_slab.host_system = orig
    a, b = res.pop('_traces').values(); res['default_vs_deterministic_max_rel'] = float(abs(a-b).max()/abs(a).max())
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'kernel_timing.json').write_text(json.dumps(res, indent=1)); print(res['default_vs_deterministic_max_rel'])


def kernel_cpu_bodies():
    import cupy as cp
    import psutil
    from examples import q5_step5_layout as L
    from examples.q5_phase3_strip import burst
    from traxis.peak_monitor import PeakMonitor
    from traxis import layout_slab, sparse_pzt
    plan = json.loads((L.OUT/'layout_plan.json').read_text()); dt = plan['_common']['dt_main_s']
    sig = burst(np.arange(STEPS)*dt, 300e3); orig_h, orig_s = layout_slab.host_system, sparse_pzt.SparseCoupledSlab
    layout_slab.host_system = lambda *a, **k: orig_h(*a, **{**k, 'deterministic': True})
    sparse_pzt.SparseCoupledSlab = lambda *a, **k: orig_s(*a, **{**k, 'body_backend': 'cpu'})
    res = json.loads((DOCS/'kernel_timing.json').read_text()); traces = []
    for rep in range(2):
        with PeakMonitor() as mon:
            slab, probes, info = L.build('C-D')
            print(f"ESTIMATE det host + cpu bodies rep {rep}: {slab.n:,} DOFs, {STEPS} steps, ~60 s, free RAM {psutil.virtual_memory().available/1e9:.1f} GB", flush=True)
            slab.run(dt, sig, 20, probes=probes, receivers=(1, 0), log=lambda s: None); cp.cuda.Device().synchronize(); t0 = time.perf_counter()
            r = slab.run(dt, sig, STEPS, probes=probes, receivers=(1, 0), log=lambda s: None); wall = time.perf_counter()-t0
            traces.append(np.r_[r.disp.ravel(), r.volt.ravel()]); n = slab.n; del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        res[f'det=True cpu_bodies rep={rep}'] = dict(wall_s=wall, s_per_step=wall/STEPS, s_per_dof_step=wall/STEPS/n, dofs=n, **mon.peaks())
        print(res[f'det=True cpu_bodies rep={rep}'], flush=True)
    a, b = traces; res['det=True cpu_bodies reproducible'] = dict(bitwise=bool(np.array_equal(a, b)), max_rel=float(abs(a-b).max()/abs(a).max()))
    print(res['det=True cpu_bodies reproducible']); layout_slab.host_system, sparse_pzt.SparseCoupledSlab = orig_h, orig_s
    (DOCS/'kernel_timing.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    {'sm412': sm412, 'kernel': kernel, 'kernel_cpu_bodies': kernel_cpu_bodies}[sys.argv[1]]()
