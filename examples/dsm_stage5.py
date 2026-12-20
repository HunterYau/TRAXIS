"""DSM Stage 5 small test plates (docs/dsm-stage5-protocol.md): direct runs with map output.

Two test plates (same PZTs / bond / mesh rules / dataset profile as the validation plate; 40 x 2 mm recesses):
  'abs'  360 x 360 mm, 100 mm absorbing frame on all four edges (cubic mass-proportional profile), one recess C (180, 180),
         PZTs T (180, 105), R (255, 205), S (130, 245); map groups C and Cs = C + 10 mm in x (negative control). 250 us.
  'free' 380 x 280 mm, free edges, recesses A (115, 140), B (265, 140) (edge gap 110 mm = the Stage 1 safe gap),
         PZTs T (180, 70), R (220, 212.5), S (100, 215); map groups A, B and Bs = B + 10 mm in x. 300 us.
  python -m examples.dsm_stage5 run <abs|free> <healthy|single|two> <T|R|S> [--map]
  python -m examples.dsm_stage5 guarded ...  (resource guards, fresh process)
"""
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from examples.dsm_stage1 import DECIM, DT0, R40, RING_HW, RING_R, jdump, resources
from examples.dsm_stage3 import sha_file

OUT = Path('outputs/dsm/stage5'); RES = Path('docs/research-results/dsm/stage5')
PLATES = {
    'abs': dict(L_mm=(360, 360), frame=.100, recs={'C': (180, 180)}, pzts={'T': (180, 105), 'R': (255, 205), 'S': (130, 245)},
                map_pos={'C': (180, 180), 'Cs': (190, 180)}, single=('C',), record_us=250.),
    'free': dict(L_mm=(380, 280), frame=None, recs={'A': (115, 140), 'B': (265, 140)}, pzts={'T': (180, 70), 'R': (220, 212.5), 'S': (100, 215)},
                 map_pos={'A': (115, 140), 'B': (265, 140), 'Bs': (275, 140)}, single=('B',), record_us=300.),
}
EST_PEAK_GB = 5.0


def plate(edges):
    from traxis import dsm_plate as dp
    P = PLATES[edges]; recs = [dict(id=k, c=(x/1e3, y/1e3), **R40) for k, (x, y) in P['recs'].items()]
    return dp.build_mesh((P['L_mm'][0]/1e3, P['L_mm'][1]/1e3), {k: (x/1e3, y/1e3) for k, (x, y) in P['pzts'].items()}, recs,
                         interface_z=R40['depth'])


def removed(edges, variant):
    P = PLATES[edges]; return {'healthy': (), 'single': P['single'], 'two': tuple(P['recs'])}[variant]


def run(edges, variant, tx, with_map=False):
    import cupy as cp
    from examples.q5_plate8_protocol import dataset_config, stability_v2
    from traxis import dsm_maps as dm, dsm_plate as dp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_plate8 import engine_receivers
    P = PLATES[edges]; rec_us = P['record_us']; steps = int(round(rec_us*1e-6/DT0)); tag = f'{edges}_{variant}_{tx}'+('_map' if with_map else ''); d = OUT/tag; d.mkdir(parents=True, exist_ok=True)
    (d/'result.json').unlink(missing_ok=True); t_all = time.perf_counter()
    try:
        with PeakMonitor(interval_s=.5) as mon:
            mesh = plate(edges); b = dp.build_cpu(mesh, tx, removed(edges, variant), frame=P['frame'])
            rec, rec_ids = engine_receivers(b); act = b.ids.index(tx); ids = list(b.ids); bcfg = b.cfg; spec = None
            if with_map:
                groups = [(k, c, dp.surface_ring_nodes(mesh, (c[0]/1e3, c[1]/1e3), RING_R, RING_HW)) for k, c in P['map_pos'].items()]
                nodes = np.unique(np.concatenate([g[2] for g in groups]))
                np.savez(d/'map_nodes.npz', nodes=nodes, points=mesh.points[nodes], names=np.array([g[0] for g in groups]),
                         centres_mm=np.array([g[1] for g in groups]), **{f'group_{g[0]}': np.searchsorted(nodes, g[2]) for g in groups})
                spec = dict(nodes=nodes, ns=len(mesh.points), decimation=DECIM, path=d/'map.npy')
            solver, info = dp.host_and_solver(b, dataset_config()); cap = [float(c) for c in solver.slab.group.cap]; b = None; mesh = None; gc.collect()
            r = dm.run_coupled(solver, DT0, steps, actuator=act, map_spec=spec, residual_check_every=1000, energy_every=960)
            n = solver.n; del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        pk = mon.peaks(); order = [rec_ids.index(p) for p in ids]; volt = r.volt[:, order]
        st = stability_v2(r.energy, r.energy_steps, r.steps)
        meta = dict(run=tag, edges=edges, variant=variant, transmitter=tx, ids=ids, config=bcfg, dofs=n, host=info, capacitance_f=cap,
                    **r.metadata, stability=st, map=getattr(r, 'map', None), memory=pk, record_us=rec_us)
        np.savez(d/'records.npz', volt=volt, dt=r.dt, energy=r.energy, energy_steps=np.array(r.energy_steps),
                 meta=json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
        res = dict(completed=True, wall_s=r.wall_s, total_s=time.perf_counter()-t_all, steps=r.steps, dofs=n, max_residual=r.max_residual,
                   finite=bool(np.isfinite(volt).all()), stability=None if st is None else st['passed'],
                   peak_rss_gb=pk['peak_rss_bytes']/1e9, peak_device_used_gb=pk['peak_device_used_bytes']/1e9,
                   files={f.name: dict(bytes=f.stat().st_size, sha256=sha_file(f)) for f in sorted(d.iterdir()) if f.suffix in ('.npz', '.npy')})
        (d/'result.json').write_text(json.dumps(res, indent=1)); print('DONE', tag, json.dumps(res), flush=True); return res
    except Exception:
        (d/'result.json').write_text(json.dumps(dict(completed=False, error=traceback.format_exc()), indent=1)); raise


def guarded(*args):
    import subprocess
    r = resources(); why = []
    if r['ram_available_gb'] < EST_PEAK_GB+1.5: why.append(f"RAM {r['ram_available_gb']:.2f} GB")
    if r['swap_used_gb'] >= 4: why.append(f"swap {r['swap_used_gb']:.2f} GB")
    if r['disk_c_free_gb'] < 11: why.append(f"C: {r['disk_c_free_gb']:.1f} GB")
    if r['gpu_used_mib'] > 1500: why.append(f"GPU {r['gpu_used_mib']} MiB")
    print('resources', json.dumps(r), flush=True)
    if why: print('REFUSED', args, why, flush=True); return 1
    return subprocess.run([sys.executable, '-m', 'examples.dsm_stage5', 'run', *args]).returncode


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'run':
        run(a[1], a[2], a[3], '--map' in a)
    elif a[0] == 'guarded': sys.exit(guarded(*a[1:]))
