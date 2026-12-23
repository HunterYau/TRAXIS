"""Part E: four full-plate holdout runs (user approval 2026-12-22, ~3 h GPU): 500 mm plate, 8 SM412 PZTs, sharp-corner
recesses, CD, P1 transmitter, ONE shared mesh with recess patches at S1 (100, 60) [40 x 2], S2 (170, 300) [20 x 2] and
S3 (145, 85) [20 x 2] mm. NEW module (copies of the dsm_stage3 driver with new geometry, outputs and cache names).

  (a) healthy   map rings at S1-S3 and their images for P3 (L-x, y), P5 (L-x, L-y), P7 (x, L-y)
  (b) S1        40 x 2 at S1
  (c) S2        20 x 2 at S2
  (d) S1S3      40 x 2 at S1 + 20 x 2 at S3 (rim gap ~21.5 mm: deliberate stress test)

  python -m examples.dsm_holdout4 smoke20            R20 patch: CD stable step on a 100 mm test plate (small GPU)
  python -m examples.dsm_holdout4 match              shared-mesh match, removed material, counts (CPU)
  python -m examples.dsm_holdout4 guarded <variant>  resource guards (GPU >= 7.5 GB free, RAM), then `run` in a fresh process
  python -m examples.dsm_holdout4 run <variant>
"""
import gc
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from examples.dsm_stage1 import DECIM, DT0, R40, RECORD_STEPS, RING_HW, RING_R, jdump, layout, resources
from examples.dsm_stage3 import ENERGY_EVERY, RESIDUAL_EVERY, hashes, recess_check, sha_file

OUT = Path('outputs/dsm/holdout4'); RES = Path('docs/research-results/dsm/holdout4')
L_MM = 500
R20 = dict(R=.010, depth=.002, P=.0125, n_in=2, n_out=3)          # 20 x 2 mm patch: R / P = 0.8 and ring sizes as R40
SITES = {'S1': ((100, 60), R40), 'S2': ((170, 300), R20), 'S3': ((145, 85), R20)}
REMOVED = {'healthy': (), 'S1': ('S1',), 'S2': ('S2',), 'S1S3': ('S1', 'S3')}
ORDER = ['healthy', 'S1', 'S2', 'S1S3']
TX = 'P1'; EST_PEAK_GB = 6.3; GPU_FREE_MIN_MIB = 6800    # user decision 2026-12-22: GPU >= 6.8 GB free, RAM >= peak 6.3 + 1.0 GB


def plate4():
    from traxis import dsm_plate as dp
    pz, _ = layout(L_MM)
    recs = [dict(id=k, c=(c[0]/1e3, c[1]/1e3), **p) for k, (c, p) in SITES.items()]
    return dp.build_mesh(L_MM/1e3, {k: (x/1e3, y/1e3) for k, (x, y) in pz.items()}, recs, interface_z=.002)


def map_positions4():
    """S1-S3 and their images for the receivers P3, P5, P7 (symmetry maps that take P3 / P5 / P7 to P1)."""
    L = L_MM; out = []
    for k, (c, _) in SITES.items():
        for lab, q in (('', c), ('_P3', (L-c[0], c[1])), ('_P5', (L-c[0], L-c[1])), ('_P7', (c[0], L-c[1]))):
            if all(abs(q[0]-o[1][0]) > 1e-9 or abs(q[1]-o[1][1]) > 1e-9 for o in out): out.append((f'{k}{lab}', q))
    return out


def smoke20(out='outputs/dsm/holdout4/smoke20'):
    """CD stable step of the R20 patch (and the coupled solver) on a 100 mm plate, healthy and with the recess removed."""
    import cupy as cp
    from examples.q5_plate8_protocol import dataset_config
    from traxis import dsm_maps as dm, dsm_plate as dp
    out = Path(out); out.mkdir(parents=True, exist_ok=True); res = {}
    rec = [dict(id='A', c=(.060, .0575), **R20)]
    mesh = dp.build_mesh(.100, {'P1': (.015, .015)}, rec, interface_z=.002)
    for removed in ((), ('A',)):
        b = dp.build_cpu(mesh, 'P1', removed); solver, info = dp.host_and_solver(b, dataset_config())
        r = dm.run_coupled(solver, DT0, 600, actuator=0)
        res['_'.join(removed) or 'healthy'] = dict(host_dt_s=info['host_dt_s'], min_edge_m=info.get('min_edge_m'), stable=solver.stable, dt0=DT0,
                                                    dt0_over_host=DT0/info['host_dt_s'], finite=bool(np.isfinite(r.volt).all()), dofs=solver.n)
        print(removed, res['_'.join(removed) or 'healthy'], flush=True)
        del solver; cp.get_default_memory_pool().free_all_blocks()
    (out/'smoke20.json').write_text(json.dumps(res, indent=1, default=str)); RES.mkdir(parents=True, exist_ok=True)
    (RES/'smoke20.json').write_text(json.dumps(res, indent=1, default=str)); return res


def match():
    from examples.q5_fullplate_runs import _cmp_bodies
    from traxis import dsm_plate as dp
    t0 = time.perf_counter()                       # one variant in memory besides healthy (RAM)
    H = dp.build_cpu(plate4(), TX, ()); res = dict(variants={}, counts={}, sites={k: dict(c_mm=c, **p) for k, (c, p) in SITES.items()})
    for v in ORDER:
        b = H if v == 'healthy' else dp.build_cpu(plate4(), TX, REMOVED[v]); d = []; print(v, 'built', f'{time.perf_counter()-t0:.0f} s', flush=True)
        for nm, a, c in (('points', b.mesh.points, H.mesh.points), ('elements', b.mesh.elements, H.mesh.elements)):
            if a.shape != c.shape or not np.array_equal(a, c): d.append(f'{nm} differ')
        exp = np.zeros(len(b.mesh.elements), bool)
        for k in REMOVED[v]: exp |= b.mesh.recess_flags[k]
        if not np.array_equal(~b.keep, exp): d.append('dropped elements are not exactly the removed recesses')
        cd = np.flatnonzero(b.fixed != H.fixed); ns = len(b.mesh.points)
        if v == 'healthy' and b.inert.any(): d.append('healthy has inert nodes')
        if len(cd) and not np.all(b.inert[cd % ns]): d.append('constraints differ outside inert nodes')
        _cmp_bodies(b.bodies, H.bodies, d, 'PZT')
        ck = sorted(k for k in set(b.cfg) | set(H.cfg) if b.cfg.get(k) != H.cfg.get(k))
        if set(ck)-{'removed', 'defect'}: d.append(f'config differs in {ck}')
        res['variants'][v] = dict(differences=d, constraint_dofs_differing=int(len(cd)), hashes=hashes(b))
        res['counts'][v] = dict(nodes=ns, elements=int(len(b.mesh.elements)), kept=int(b.keep.sum()), inert_nodes=int(b.inert.sum()),
                                body_dofs=int(sum(x.nfree for x in b.bodies)), vector_dofs=3*ns)
        if b is not H: del b; gc.collect()
    res['recess_checks'] = {k: recess_check(H, k) for k in SITES}
    for k, r in res['recess_checks'].items():
        if not (r['equals_geometric_centroid_test'] and r['all_nodes_inside'] and abs(r['volume_rel_error']) < 1e-6):
            res['variants']['healthy']['differences'].append(f'recess {k} element-set check failed: {r}')
    # map groups: node counts per ring group (rings exclude every recess circle)
    mesh = H.mesh; res['map_groups'] = {nm: int(len(dp.surface_ring_nodes(mesh, (q[0]/1e3, q[1]/1e3), RING_R, RING_HW))) for nm, q in map_positions4()}
    res['passed'] = all(not r['differences'] for r in res['variants'].values())
    res['wall_s'] = time.perf_counter()-t0; RES.mkdir(parents=True, exist_ok=True); jdump(RES/'mesh_match.json', res)
    print('MESH MATCH', 'PASS' if res['passed'] else 'FAIL', {v: r['differences'] for v, r in res['variants'].items()},
          res['recess_checks'], res['counts'], res['map_groups'], flush=True)
    return res


def run(variant):
    import cupy as cp
    import psutil
    from examples.q5_plate8_protocol import dataset_config, stability_v2
    from traxis import dsm_maps as dm, dsm_plate as dp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_plate8 import engine_receivers
    halt = OUT/'HALT'
    if halt.exists() and variant in halt.read_text().split():                  # user halt (2026-12-22): do not start these runs
        print(f'HALTED {variant}: listed in {halt}', flush=True); sys.exit(3)
    with_map = variant == 'healthy'; tag = f'{variant}_{TX}'+('_map' if with_map else ''); d = OUT/tag; d.mkdir(parents=True, exist_ok=True)
    for f in ('progress.log', 'result.json'): (d/f).unlink(missing_ok=True)
    logf = open(d/'progress.log', 'a', buffering=1); t_all = time.perf_counter()
    log = lambda s: logf.write(f'{time.strftime("%H:%M:%S")} {s}\n')
    try:
        with PeakMonitor(interval_s=.5) as mon:
            log(f'building {tag}; resources {json.dumps(resources())}')
            mesh = plate4(); b = dp.build_cpu(mesh, TX, REMOVED[variant]); hs = hashes(b); bcfg = b.cfg
            rec, rec_ids = engine_receivers(b); act = b.ids.index(TX); ids = list(b.ids); spec = None
            if with_map:
                groups = []
                for name, q in map_positions4():
                    nd = dp.surface_ring_nodes(mesh, (q[0]/1e3, q[1]/1e3), RING_R, RING_HW); groups.append((name, q, nd))
                nodes = np.unique(np.concatenate([g[2] for g in groups]))
                np.savez(d/'map_nodes.npz', nodes=nodes, points=mesh.points[nodes], names=np.array([g[0] for g in groups]),
                         centres_mm=np.array([g[1] for g in groups]), **{f'group_{g[0]}': np.searchsorted(nodes, g[2]) for g in groups})
                spec = dict(nodes=nodes, ns=len(mesh.points), decimation=DECIM, path=d/'map.npy')
            solver, info = dp.host_and_solver(b, dataset_config()); cap = [float(c) for c in solver.slab.group.cap]
            if DT0 > .95*info['host_dt_s']: raise RuntimeError(f'dt0 {DT0} above 0.95 x host stable {info["host_dt_s"]}')
            b = None; mesh = None; gc.collect()
            log(f'propagating: {solver.n:,} DOFs, {RECORD_STEPS} steps, host dt {info["host_dt_s"]}, stable {solver.stable}')
            marks = []

            def progress(done, total, el):
                marks.append((int(done), float(el)))
                if done % 9600 < 48: log(f'step {done}/{total} {el/60:.1f} min, eta {(total-done)*el/max(done, 1)/60:.1f} min, rss {psutil.Process().memory_info().rss/1e9:.2f} GB')
            r = dm.run_coupled(solver, DT0, RECORD_STEPS, actuator=act, map_spec=spec, residual_check_every=RESIDUAL_EVERY, energy_every=ENERGY_EVERY,
                               progress=progress)
            n = solver.n; stable = solver.stable; del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        pk = mon.peaks()
        order = [rec_ids.index(p) for p in ids]; volt = r.volt[:, order]
        st = stability_v2(r.energy, r.energy_steps, r.steps)
        meta = dict(run=tag, variant=variant, removed=list(REMOVED[variant]), transmitter=TX, ids=ids, engine_receivers=rec_ids, config=bcfg, hashes=hs,
                    dofs=n, host=info, solver_stable=stable, capacitance_f=cap, **{k: v for k, v in r.metadata.items()}, stability=st,
                    map=getattr(r, 'map', None), memory=dict(**pk), resources_end=resources(), progress_marks=marks[::20], sites={k: dict(c_mm=c, **p) for k, (c, p) in SITES.items()},
                    record_convention='slot k = V at t = (k+1) dt; unit impulse 1 V at step 0; all 8 channels; analyse band-limited bursts only')
        np.savez(d/'records.npz', volt=volt, dt=r.dt, energy=r.energy, energy_steps=np.array(r.energy_steps),
                 meta=json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
        ok = bool(np.isfinite(volt).all() and r.max_residual <= 1e-12 and st['passed'])
        res = dict(completed=True, accepted=ok, wall_s=r.wall_s, total_s=time.perf_counter()-t_all, steps=r.steps, dofs=n, max_residual=r.max_residual,
                   stability=st['passed'], peak_rss_gb=pk['peak_rss_bytes']/1e9, peak_device_used_gb=pk['peak_device_used_bytes']/1e9,
                   files={f.name: dict(bytes=f.stat().st_size, sha256=sha_file(f)) for f in sorted(d.iterdir()) if f.suffix in ('.npz', '.npy')})
        (d/'result.json').write_text(json.dumps(res, indent=1)); log(f'done {json.dumps(res)}'); print('DONE', tag, json.dumps(res), flush=True)
        return res
    except Exception:
        (d/'result.json').write_text(json.dumps(dict(completed=False, wall_s=time.perf_counter()-t_all, error=traceback.format_exc()), indent=1))
        log('FAILED '+traceback.format_exc()); raise
    finally:
        logf.close()


def guarded(variant):
    import subprocess
    r = resources(); why = []
    if r['ram_available_gb'] < EST_PEAK_GB+1.0: why.append(f"RAM available {r['ram_available_gb']:.2f} GB < {EST_PEAK_GB}+1.0")
    if r['swap_used_gb'] >= 4: why.append(f"swap {r['swap_used_gb']:.2f} GB")
    need = 11+(3.5 if variant == 'healthy' else 0)
    if r['disk_c_free_gb'] < need: why.append(f"C: free {r['disk_c_free_gb']:.1f} GB < {need}")
    if r['gpu_free_mib'] < GPU_FREE_MIN_MIB: why.append(f"GPU free {r['gpu_free_mib']:.0f} MiB < {GPU_FREE_MIN_MIB:.0f}")
    print('resources', json.dumps(r), flush=True)
    if why: print('REFUSED', variant, why, flush=True); return 1
    return subprocess.run([sys.executable, '-m', 'examples.dsm_holdout4', 'run', variant]).returncode


def sequence(budget_h=3.5, wait_max_h=12., poll_s=120):
    """Runs (a)-(d) in order, each through `guarded` (waits while the guards refuse, never closes other programs); skips accepted
    runs; stops when the projected GPU total (measured mean per run x 4) exceeds budget_h, or a run fails."""
    t_wait0 = time.time(); used = []
    for v in ORDER:
        tag = f'{v}_{TX}'+('_map' if v == 'healthy' else ''); rj = OUT/tag/'result.json'
        if rj.exists() and json.loads(rj.read_text()).get('accepted'): used.append(json.loads(rj.read_text())['total_s']); print('SKIP', tag, flush=True); continue
        while True:
            rc = guarded(v)
            if rc != 1 or (OUT/tag/'result.json').exists(): break
            if time.time()-t_wait0 > wait_max_h*3600: print('GAVE UP waiting for resources', flush=True); return
            time.sleep(poll_s)
        r = json.loads(rj.read_text()) if rj.exists() else dict(completed=False)
        if not r.get('accepted'): print('STOP: run not accepted', tag, r, flush=True); return
        used.append(r['total_s']); proj = np.mean(used)*len(ORDER)/3600
        print(f'{tag}: {r["total_s"]/60:.1f} min; projected total {proj:.2f} h (budget {budget_h} h)', flush=True)
        if proj > budget_h: print('STOP: projected total over budget', flush=True); return
    print('ALL DONE', [round(u/60, 1) for u in used], flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'smoke20': smoke20()
    elif a[0] == 'match': match()
    elif a[0] == 'run': run(a[1])
    elif a[0] == 'guarded': sys.exit(guarded(a[1]))
    elif a[0] == 'sequence': sequence()
