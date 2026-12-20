"""DSM Stage 3 (docs/dsm-stage3-protocol.md) and the Stage 6 healthy runs: shared-mesh match check and direct runs.

  python -m examples.dsm_stage3 match
  python -m examples.dsm_stage3 run <single|two|healthy> <P1|P2> [--map]      # one run, this process
  python -m examples.dsm_stage3 guarded <variant> <tx> [--map]                 # resource guards, then `run` in a fresh process
"""
import gc
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from examples.dsm_stage1 import DECIM, DT0, R40, RECORD_STEPS, RING_HW, RING_R, jdump, layout, map_positions, plate, resources

OUT = Path('outputs/dsm/stage3'); RES = Path('docs/research-results/dsm/stage3')
REMOVED = {'healthy': (), 'single': ('B',), 'two': ('A', 'B')}
ENERGY_EVERY, RESIDUAL_EVERY = 960, 1000
EST_PEAK_GB = 6.1


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray): h.update(str(p.dtype).encode()); h.update(str(p.shape).encode()); h.update(np.ascontiguousarray(p).tobytes())
        else: h.update(json.dumps(p, sort_keys=True, default=str).encode())
    return h.hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 24), b''): h.update(blk)
    return h.hexdigest()


def hashes(b):
    body = []
    for x in b.bodies:
        for A in (x.K, x.M, x.B, x.D, x.C):
            body += ['none'] if A is None else [A.data, A.indices, A.indptr, list(A.shape)]
        body += [np.asarray(x.g), np.array([x.cap]), np.asarray(x.gmap), np.asarray(x.tied), x.electrical]
    pm = b.pm; c = b.cfg
    return dict(mesh_nodes=sha(b.mesh.points), all_elements=sha(b.mesh.elements), elements_kept=sha(b.mesh.elements[b.keep], b.keep),
                recess_flags=sha(*[b.mesh.recess_flags[k] for k in sorted(b.mesh.recess_flags)]), removed_elements=sha(b.mesh.recess_elements),
                constraints=sha(b.fixed), pzt_bodies=sha(*body), bond=sha(vars(b.bond)),
                material=sha(b.hlog['young_pa'], b.hlog['poisson'], b.hlog['density_kg_m3'], pm.compliance_E_m2_n, pm.d_c_n, pm.permittivity_T_f_m,
                             pm.density_kg_m3),
                source_physical=sha(c['transmitter'], [p['electrical'] for p in c['pzts']], c['source'], c['pzt_id_to_position_m'][c['transmitter']]),
                source_discrete=sha(b.bodies[b.ids.index(c['transmitter'])].g), damping=sha(b.eta), config=sha(c))


def recess_check(b, rid):
    from traxis.recess_slab import geometry
    r = next(x for x in b.mesh.recesses if x['id'] == rid); c = np.array(r['c']); R = r['R']; dep = r['depth']
    X = b.mesh.X; cen = X.mean(axis=1); geo = (np.hypot(cen[:, 0]-c[0], cen[:, 1]-c[1]) < R) & (cen[:, 2] < dep)
    fl = b.mesh.recess_flags[rid]; Xr = X[fl]; rn = np.hypot(Xr[:, :, 0]-c[0], Xr[:, :, 1]-c[1])
    _, vol, *_ = geometry(b.mesh, fl); cyl = math.pi*R**2*dep
    return dict(count=int(fl.sum()), equals_geometric_centroid_test=bool(np.array_equal(geo, fl)),
                all_nodes_inside=bool(rn.max() <= R*(1+1e-9) and Xr[:, :, 2].max() <= dep*(1+1e-12)), removed_volume_m3=float(vol.sum()),
                cylinder_volume_m3=cyl, volume_rel_error=float(vol.sum()/cyl-1))


def match():
    from examples.q5_fullplate_runs import _cmp_bodies
    from traxis import dsm_plate as dp
    t0 = time.perf_counter(); B = {}
    for v in ('healthy', 'single', 'two'):
        mesh = plate(500); B[v] = dp.build_cpu(mesh, 'P1', REMOVED[v]); print(v, 'built', f'{time.perf_counter()-t0:.0f} s', flush=True)
    H = B['healthy']; res = dict(variants={}, counts={})
    for v in ('healthy', 'single', 'two'):
        b = B[v]; d = []
        for nm, a, c in (('points', b.mesh.points, H.mesh.points), ('elements', b.mesh.elements, H.mesh.elements)):
            if a.shape != c.shape or not np.array_equal(a, c): d.append(f'{nm} differ')
        for k in H.mesh.recess_flags:
            if not np.array_equal(b.mesh.recess_flags[k], H.mesh.recess_flags[k]): d.append(f'flags {k} differ')
        exp = np.zeros(len(b.mesh.elements), bool)
        for k in REMOVED[v]: exp |= b.mesh.recess_flags[k]
        if not np.array_equal(~b.keep, exp): d.append('dropped elements are not exactly the removed recesses')
        cd = np.flatnonzero(b.fixed != H.fixed); ns = len(b.mesh.points)
        if v == 'healthy' and b.inert.any(): d.append('healthy has inert nodes')
        if len(cd) and not np.all(b.inert[cd % ns]): d.append('constraints differ outside inert nodes')
        _cmp_bodies(b.bodies, H.bodies, d, 'PZT')
        if vars(b.bond) != vars(H.bond): d.append('bond differs')
        ck = sorted(k for k in set(b.cfg) | set(H.cfg) if b.cfg.get(k) != H.cfg.get(k))
        if set(ck)-{'removed', 'defect'}: d.append(f'config differs in {ck}')
        res['variants'][v] = dict(differences=d, constraint_dofs_differing=int(len(cd)), config_keys_differing=ck, hashes=hashes(b))
        res['counts'][v] = dict(nodes=ns, elements=int(len(b.mesh.elements)), kept=int(b.keep.sum()), inert_nodes=int(b.inert.sum()),
                                body_dofs=int(sum(x.nfree for x in b.bodies)), fixed=int(b.fixed.sum()))
    res['recess_checks'] = {k: recess_check(H, k) for k in ('A', 'B')}
    for k, r in res['recess_checks'].items():
        if not (r['equals_geometric_centroid_test'] and r['all_nodes_inside'] and abs(r['volume_rel_error']) < 1e-6):
            res['variants']['healthy']['differences'].append(f'recess {k} element-set check failed: {r}')
    # shared mesh vs the plate without recess patches (symmetric healthy mesh): outside the two patch squares
    from traxis import dsm_plate as dp2
    pz, _ = layout(500); S = dp2.build_mesh(.5, {k: (x/1e3, y/1e3) for k, (x, y) in pz.items()}, [], interface_z=R40['depth'])
    M = H.mesh; tol = 1e-9
    def outside(p):
        o = np.ones(len(p), bool)
        for r in M.recesses:
            lo, hi = np.array(r['c'])-r['P'], np.array(r['c'])+r['P']; o &= ~(np.all(p[:, :2] > lo-tol, axis=1) & np.all(p[:, :2] < hi+tol, axis=1))
        return o
    ps, pm = S.points[outside(S.points)], M.points[outside(M.points)]
    ks = np.rint(ps*1e9).astype(np.int64); km = np.rint(pm*1e9).astype(np.int64)
    os_, om = np.lexsort(ks.T[::-1]), np.lexsort(km.T[::-1])
    same = len(ps) == len(pm) and np.array_equal(ks[os_], km[om]); dev = float(np.abs(ps[os_]-pm[om]).max()) if same else None
    res['shared_vs_symmetric'] = dict(nodes_outside_patch_squares=dict(symmetric=int(len(ps)), shared=int(len(pm))), same_node_set=bool(same),
                                      max_deviation_m=dev, passed=bool(same and dev <= 1e-12))
    res['passed'] = all(not r['differences'] for r in res['variants'].values())
    res['wall_s'] = time.perf_counter()-t0; jdump(RES/'mesh_match.json', res)
    print('MESH MATCH', 'PASS' if res['passed'] else 'FAIL', {v: r['differences'] for v, r in res['variants'].items()}, res['recess_checks'],
          res['shared_vs_symmetric'], flush=True)


def run(variant, tx, with_map=False):
    import cupy as cp
    import psutil
    from examples.q5_plate8_protocol import dataset_config, stability_v2
    from traxis import dsm_maps as dm, dsm_plate as dp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_plate8 import engine_receivers
    tag = f'{variant}_{tx}'+('_map' if with_map else ''); d = OUT/tag; d.mkdir(parents=True, exist_ok=True)
    for f in ('progress.log', 'result.json'): (d/f).unlink(missing_ok=True)
    logf = open(d/'progress.log', 'a', buffering=1); t_all = time.perf_counter()
    log = lambda s: logf.write(f'{time.strftime("%H:%M:%S")} {s}\n')
    try:
        with PeakMonitor(interval_s=.5) as mon:
            log(f'building {tag}; resources {json.dumps(resources())}')
            mesh = plate(500); b = dp.build_cpu(mesh, tx, REMOVED[variant]); hs = hashes(b); bcfg = b.cfg
            rec, rec_ids = engine_receivers(b); act = b.ids.index(tx); ids = list(b.ids)
            spec = None
            if with_map:
                pos = map_positions(500, layout(500)[1]); groups = []
                for name, q in pos:
                    nd = dp.surface_ring_nodes(mesh, (q[0]/1e3, q[1]/1e3), RING_R, RING_HW); groups.append((name, q, nd))
                nodes = np.unique(np.concatenate([g[2] for g in groups]))
                np.savez(d/'map_nodes.npz', nodes=nodes, points=mesh.points[nodes], names=np.array([g[0] for g in groups]),
                         centres_mm=np.array([g[1] for g in groups]), **{f'group_{g[0]}': np.searchsorted(nodes, g[2]) for g in groups})
                spec = dict(nodes=nodes, ns=len(mesh.points), decimation=DECIM, path=d/'map.npy')
            solver, info = dp.host_and_solver(b, dataset_config()); cap = [float(c) for c in solver.slab.group.cap]
            b = None; mesh = None; gc.collect()
            log(f'propagating: {solver.n:,} DOFs, {RECORD_STEPS} steps')
            marks = []

            def progress(done, total, el):
                marks.append((int(done), float(el)))
                if done % 9600 < 48: log(f'step {done}/{total} {el/60:.1f} min, eta {(total-done)*el/max(done, 1)/60:.1f} min, rss {psutil.Process().memory_info().rss/1e9:.2f} GB')
            r = dm.run_coupled(solver, DT0, RECORD_STEPS, actuator=act, map_spec=spec, residual_check_every=RESIDUAL_EVERY, energy_every=ENERGY_EVERY,
                               progress=progress)
            n = solver.n; del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        pk = mon.peaks()
        order = [rec_ids.index(p) for p in ids]; volt = r.volt[:, order]
        st = stability_v2(r.energy, r.energy_steps, r.steps)
        meta = dict(run=tag, variant=variant, removed=list(REMOVED[variant]), transmitter=tx, ids=ids, engine_receivers=rec_ids, config=bcfg, hashes=hs,
                    dofs=n, host=info, capacitance_f=cap, **{k: v for k, v in r.metadata.items()}, stability=st, map=getattr(r, 'map', None),
                    memory=dict(**pk), resources_end=resources(), progress_marks=marks[::20],
                    record_convention='slot k = V at t = (k+1) dt; unit impulse 1 V at step 0; analyse band-limited bursts only')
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


def guarded(variant, tx, with_map=False):
    import subprocess
    r = resources(); why = []
    if r['ram_available_gb'] < EST_PEAK_GB+1.5: why.append(f"RAM available {r['ram_available_gb']:.2f} GB < {EST_PEAK_GB}+1.5")
    if r['swap_used_gb'] >= 4: why.append(f"swap {r['swap_used_gb']:.2f} GB")
    need = 11+(2.2 if with_map else 0)
    if r['disk_c_free_gb'] < need: why.append(f"C: free {r['disk_c_free_gb']:.1f} GB < {need}")
    if r['gpu_used_mib'] > 1500: why.append(f"GPU in use {r['gpu_used_mib']} MiB")
    print('resources', json.dumps(r), flush=True)
    if why: print('REFUSED', variant, tx, why, flush=True); return 1
    return subprocess.run([sys.executable, '-m', 'examples.dsm_stage3', 'run', variant, tx]+(['--map'] if with_map else [])).returncode


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'match': match()
    elif a[0] == 'run': run(a[1], a[2], '--map' in a)
    elif a[0] == 'guarded': sys.exit(guarded(a[1], a[2], '--map' in a))
