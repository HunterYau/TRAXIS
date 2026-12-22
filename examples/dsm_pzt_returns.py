"""PZT returns (defect -> PZT -> defect), step 1 measurement on a small absorbing plate (docs/dsm-stage6-ray-walls-protocol.md).
  python -m examples.dsm_pzt_returns run <DP|D|P|none>      (one run in this process)
  python -m examples.dsm_pzt_returns chain                  (all four, each in a fresh guarded process; skips completed runs)
  python -m examples.dsm_pzt_returns analyse
"""
import gc
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from examples.dsm_stage1 import DECIM, DT0, R40, RING_HW, RING_R, resources
from examples.dsm_stage3 import sha_file

OUT = Path('outputs/dsm/pzt_returns'); RES = Path('docs/research-results/dsm/stage6/ray_walls')
PLATE = dict(L_mm=(420, 300), frame=.100, rec=('D', (145, 150)), pzts={'T': (265, 175), 'R': (265, 125), 'P': (265, 150)},
             map_pos={'D': (145, 150)}, record_us=280.)
VARIANTS = {'DP': (True, True), 'D': (True, False), 'P': (False, True), 'none': (False, False)}     # (recess present, P present)
EST_PEAK_GB = 4.0


def mesh():
    from traxis import dsm_plate as dp
    k, (x, y) = PLATE['rec']
    return dp.build_mesh((PLATE['L_mm'][0]/1e3, PLATE['L_mm'][1]/1e3), {i: (a/1e3, b/1e3) for i, (a, b) in PLATE['pzts'].items()},
                         [dict(id=k, c=(x/1e3, y/1e3), **R40)], interface_z=R40['depth'])


def build(m, transmitter, removed, absent):
    """dsm_plate.build_cpu with the PZT bodies in `absent` left out (their mesh patches stay: one mesh for all variants)."""
    from traxis import dsm_plate as dp
    from traxis.conforming_bond import load_bond
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.q5_plate8 import BOND, PZT_MATERIAL, RPZT, TPZT
    from traxis.sparse_pzt import build_body
    dp.select_defect(m, removed); cfg = dp.config(m, transmitter, removed, PZT_MATERIAL, 'lumped')
    cfg['pzts'] = [p for p in cfg['pzts'] if p['id'] not in absent]; cfg['channel_order'] = [p['id'] for p in cfg['pzts']]
    cfg['absent_pzt_bodies'] = list(absent)
    keep = ~m.recess_elements; ns = len(m.points); used = np.zeros(ns, bool); used[m.elements[keep].ravel()] = True; inert = ~used
    fixed = np.zeros(3*ns, bool); fixed[np.tile(inert, 3)] = True
    hm, hlog = plate_material(); pm, plog = pzt_material(PZT_MATERIAL); bond = load_bond(log=None, **BOND)
    out = SimpleNamespace(name=f'{"+".join(removed) or "healthy"}/{transmitter}', cfg=cfg, mesh=m, keep=keep, fixed=fixed, inert=inert, hm=hm,
                          hlog=hlog, pm=pm, plog=plog, bond=bond, bodies=[], ids=[p['id'] for p in cfg['pzts']],
                          eta=dp.frame_eta4(m.points, (m.Lx, m.Ly), PLATE['frame']))
    cfg['plate']['edges'] = f'absorbing frame {PLATE["frame"]*1e3:g} mm (test plate)'
    first = 3*ns; pat = {p['id']: p for p in m.patches}
    for p in cfg['pzts']:
        b = build_body(m, pat[p['id']], DiskGeometry(tuple(p['model_center_m']), RPZT, TPZT, 'top', 1), 'full', pm, z_order=3,
                       electrical=p['electrical'], fixed=fixed, first_dof=first, bond=bond, body_mass='lumped')
        out.bodies.append(b); first = b.next_dof
    return out


def run(variant):
    import cupy as cp
    from examples.q5_plate8_protocol import dataset_config, stability_v2
    from traxis import dsm_maps as dm, dsm_plate as dp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_plate8 import engine_receivers
    rec_present, p_present = VARIANTS[variant]; with_map = variant == 'P'
    steps = int(round(PLATE['record_us']*1e-6/DT0)); d = OUT/variant; d.mkdir(parents=True, exist_ok=True)
    (d/'result.json').unlink(missing_ok=True); t_all = time.perf_counter()
    try:
        with PeakMonitor(interval_s=.5) as mon:
            m = mesh(); b = build(m, 'T', () if rec_present else ('D',), () if p_present else ('P',))
            rec, rec_ids = engine_receivers(b); act = b.ids.index('T'); ids = list(b.ids); bcfg = b.cfg; spec = None
            if with_map:
                groups = [(k, c, dp.surface_ring_nodes(m, (c[0]/1e3, c[1]/1e3), RING_R, RING_HW)) for k, c in PLATE['map_pos'].items()]
                nodes = np.unique(np.concatenate([g[2] for g in groups]))
                np.savez(d/'map_nodes.npz', nodes=nodes, points=m.points[nodes], names=np.array([g[0] for g in groups]),
                         centres_mm=np.array([g[1] for g in groups]), **{f'group_{g[0]}': np.searchsorted(nodes, g[2]) for g in groups})
                spec = dict(nodes=nodes, ns=len(m.points), decimation=DECIM, path=d/'map.npy')
            solver, info = dp.host_and_solver(b, dataset_config()); cap = [float(c) for c in solver.slab.group.cap]; b = None; m = None; gc.collect()
            r = dm.run_coupled(solver, DT0, steps, actuator=act, map_spec=spec, residual_check_every=1000, energy_every=960)
            n = solver.n; del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        pk = mon.peaks(); order = [rec_ids.index(p) for p in ids]; volt = r.volt[:, order]
        st = stability_v2(r.energy, r.energy_steps, r.steps)
        meta = dict(run=f'pzt_returns_{variant}', variant=variant, transmitter='T', ids=ids, config=bcfg, dofs=n, host=info, capacitance_f=cap,
                    **r.metadata, stability=st, map=getattr(r, 'map', None), memory=pk, record_us=PLATE['record_us'])
        np.savez(d/'records.npz', volt=volt, dt=r.dt, energy=r.energy, energy_steps=np.array(r.energy_steps),
                 meta=json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
        res = dict(completed=True, wall_s=r.wall_s, total_s=time.perf_counter()-t_all, steps=r.steps, dofs=n, max_residual=r.max_residual,
                   finite=bool(np.isfinite(volt).all()), stability=None if st is None else st['passed'],
                   peak_rss_gb=pk['peak_rss_bytes']/1e9, peak_device_used_gb=pk['peak_device_used_bytes']/1e9,
                   files={f.name: dict(bytes=f.stat().st_size, sha256=sha_file(f)) for f in sorted(d.iterdir()) if f.suffix in ('.npz', '.npy')})
        (d/'result.json').write_text(json.dumps(res, indent=1)); print('DONE', variant, json.dumps(res), flush=True); return res
    except Exception:
        (d/'result.json').write_text(json.dumps(dict(completed=False, error=traceback.format_exc()), indent=1)); raise


def done(v):
    p = OUT/v/'result.json'
    return p.exists() and json.loads(p.read_text()).get('completed', False)


def chain():
    for v in ('P', 'DP', 'D', 'none'):
        if done(v): print('skip', v, flush=True); continue
        r = resources(); why = []
        if r['ram_available_gb'] < EST_PEAK_GB+1.5: why.append(f"RAM {r['ram_available_gb']:.2f} GB")
        if r['disk_c_free_gb'] < 11: why.append(f"C: {r['disk_c_free_gb']:.1f} GB")
        if r['gpu_free_mib'] < 5000: why.append(f"GPU free {r['gpu_free_mib']} MiB")
        print('resources', v, json.dumps(r), flush=True)
        if why: print('REFUSED', v, why, flush=True); return 1
        rc = subprocess.run([sys.executable, '-m', 'examples.dsm_pzt_returns', 'run', v]).returncode
        if rc: print('FAILED', v, rc, flush=True); return rc
    print('CHAIN DONE', flush=True); return 0


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'run': run(a[1])
    elif a[0] == 'chain': sys.exit(chain())
    elif a[0] == 'analyse':
        from examples.dsm_pzt_returns_analysis import analyse; analyse()
