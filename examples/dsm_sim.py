"""Direct runs of the dataset preparation with a small RAM peak (dsm_lowmem). Same physics, solver, step and recorder as dsm_holdout4.

  python -m examples.dsm_sim run Z_healthy | Z_defect | thin_P1 | thin_P2
"""
import gc
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from examples import dsm_lowmem as lm, dsm_ram as ram
from examples.dsm_stage1 import DECIM, DT0, RECORD_STEPS, RING_HW, RING_R, layout, resources
from examples.dsm_stage3 import ENERGY_EVERY, RESIDUAL_EVERY, hashes, recess_check, sha_file

OUT = Path('outputs/dsm/sim30'); BIG = Path('E:/TRAXIS Project Outputs/dsm-thin-maps'); L_MM = 500; SETUP_GB = 3.6
Z = (82.5, 182.5); R30 = dict(R=.015, depth=.00075, P=.020, n_in=3, n_out=4)
LINES = (0, 2, 4, 6, 8)                                                          # thin pattern: even line numbers in x and y (period 10 lines = 5 mm)
RUNS = dict(Z_healthy=dict(tx='P1', recess=True, removed=(), map='rings'), Z_defect=dict(tx='P1', recess=True, removed=('Z',), map=None),
            thin_P1=dict(tx='P1', recess=False, removed=(), map='thin'), thin_P2=dict(tx='P2', recess=False, removed=(), map='thin'))
PAUSE = Path('outputs/dsm/PAUSE_CPU')


def plate(recess):
    from traxis import dsm_plate as dp
    pz, _ = layout(L_MM); return dp.build_mesh(L_MM/1e3, {k: (x/1e3, y/1e3) for k, (x, y) in pz.items()}, [dict(id='Z', c=(Z[0]/1e3, Z[1]/1e3), **R30)] if recess else [], interface_z=R30['depth'] if recess else .002)


def images(c): return [(f'Z{lab}', q) for lab, q in (('', c), ('_P3', (L_MM-c[0], c[1])), ('_P5', (L_MM-c[0], L_MM-c[1])), ('_P7', (c[0], L_MM-c[1])))]


def grid_lines():
    """x positions (m) of the 1001 node lines of the plain mesh."""
    from traxis.dsm_plate import H, _gll
    g = np.asarray(_gll())[:-1]; n = int(round(L_MM/1e3/H)); return np.r_[(np.arange(n)[:, None]*H+H*g[None]).ravel(), L_MM/1e3]


def thin_nodes(mesh):
    """Surface nodes on even x and y lines of the plain mesh, and their line numbers (n, 2). Nodes of the finer PZT patches that are on no such crossing are left out."""
    x = grid_lines(); p = np.asarray(mesh.points); T = mesh.thickness; s = np.flatnonzero((np.abs(p[:, 2]-T) < 1e-12) | (np.abs(p[:, 2]) < 1e-12)); q = p[s]; ij = np.zeros((len(s), 2), np.int32); ok = np.ones(len(s), bool)
    for a in (0, 1): i = np.clip(np.searchsorted(x, q[:, a]), 1, len(x)-1); i -= (np.abs(x[i-1]-q[:, a]) < np.abs(x[i]-q[:, a])); ij[:, a] = i; ok &= (np.abs(x[i]-q[:, a]) < 1e-9) & (i % 2 == 0)
    return s[ok], ij[ok]


def tail_on_disk(path):
    """dsm_maps.continue_zero_input with the result (float32, as the recorder writes it) in a file: 1.5 M channels would need about 4 GB of RAM."""
    def go(sos, zs, done, D, tail, blk=2048):
        from scipy.signal import sosfilt
        nch = zs.shape[2]; first = (done//D+1)*D; steps = first-done+(tail-1)*D; out = np.lib.format.open_memmap(path, 'w+', np.float32, (tail, nch))
        for a in range(0, nch, blk):
            m = min(blk, nch-a); y, _ = sosfilt(sos, np.zeros((m, steps)), axis=-1, zi=np.transpose(zs[:, :, a:a+m], (0, 2, 1)).copy()); out[:, a:a+m] = y[:, first-done-1::D][:, :tail].T
        out.flush(); del out; return np.load(path, mmap_mode='r')
    return go


def run(name):
    import cupy as cp
    import psutil
    from examples.q5_plate8_protocol import dataset_config, stability_v2
    from traxis import dsm_maps as dm, dsm_plate as dp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_plate8 import engine_receivers
    c = RUNS[name]; tx = c['tx']; d = (BIG if c['map'] == 'thin' else OUT)/name; tmp = OUT/f'tmp_{name}'; rj = d/'result.json'
    if rj.exists() and json.loads(rj.read_text()).get('accepted'): print('already done', name); return
    d.mkdir(parents=True, exist_ok=True); (d/'progress.log').unlink(missing_ok=True); logf = open(d/'progress.log', 'a', buffering=1); t_all = time.perf_counter(); low = [99.]
    log = lambda s: (logf.write(f'{time.strftime("%H:%M:%S")} {s}\n'), print(f'{time.strftime("%H:%M:%S")} {name}: {s}'[:600], flush=True))
    PAUSE.touch(); ram.wait(SETUP_GB, name); r0 = resources()                     # table build releases its workers during the mesh set-up
    if r0['gpu_free_mib'] < 6800 or r0['disk_c_free_gb'] < 9: PAUSE.unlink(missing_ok=True); raise SystemExit(f'not started: GPU free {r0["gpu_free_mib"]} MiB (6800 needed), C: free {r0["disk_c_free_gb"]:.1f} GB (9 needed)')
    note = lambda k: (low.__setitem__(0, min(low[0], ram.free_gb())), log(f'{k}: free RAM {ram.free_gb():.2f} GB, rss {psutil.Process().memory_info().rss/2**30:.2f} GB'))
    try:
        with PeakMonitor(interval_s=.5) as mon:
            log(f'building; {json.dumps(r0)}'); mesh = lm.spill(plate(c['recess']), tmp); note('mesh'); b = dp.build_cpu(mesh, tx, c['removed']); note('PZT bodies'); checks = {}
            with lm.geometry_on_disk(tmp):
                if c['recess']:
                    checks['recess'] = recess_check(b, 'Z'); k = checks['recess']; ok = k['equals_geometric_centroid_test'] and k['all_nodes_inside'] and abs(k['volume_rel_error']) < 1e-6; ref = OUT/'healthy_mesh.npz'; hs = hashes(b)
                    if not c['removed']: np.savez(ref, fixed=np.packbits(b.fixed), hashes=json.dumps(hs))
                    else:
                        z = np.load(ref); h0 = json.loads(str(z['hashes'])); f0 = np.unpackbits(z['fixed'])[:len(b.fixed)].astype(bool); df = np.flatnonzero(f0 != b.fixed)
                        checks['same_mesh'] = all(hs[x] == h0[x] for x in ('mesh_nodes', 'all_elements', 'recess_flags', 'pzt_bodies', 'bond', 'material', 'source_physical', 'source_discrete', 'damping'))
                        checks['only_recess_dropped'] = bool(np.array_equal(~b.keep, mesh.recess_flags['Z'])); checks['constraints_only_unused'] = bool(b.inert[df % len(mesh.points)].all()); ok &= checks['same_mesh'] and checks['only_recess_dropped'] and checks['constraints_only_unused']
                    log(f'mesh checks {"PASS" if ok else "FAIL"} {json.dumps(checks)}')
                    if not ok: raise RuntimeError('mesh match failed')
                else: hs = hashes(b)
                bcfg = b.cfg; rec, rec_ids = engine_receivers(b); act = b.ids.index(tx); ids = list(b.ids); spec = None
                if c['map'] == 'rings':
                    G = [(nm, q, dp.surface_ring_nodes(mesh, (q[0]/1e3, q[1]/1e3), RING_R, RING_HW)) for nm, q in images(Z)]; nodes = np.unique(np.concatenate([g[2] for g in G]))
                    np.savez(d/'map_nodes.npz', nodes=nodes, points=np.asarray(mesh.points[nodes]), names=np.array([g[0] for g in G]), centres_mm=np.array([g[1] for g in G]), **{f'group_{g[0]}': np.searchsorted(nodes, g[2]) for g in G})
                elif c['map'] == 'thin': nodes, ij = thin_nodes(mesh); np.savez(d/'map_nodes.npz', nodes=nodes, points=np.asarray(mesh.points[nodes]), lines=ij, pattern='1 in 4: even x and y node lines, both faces')
                if c['map']: spec = dict(nodes=nodes, ns=len(mesh.points), decimation=DECIM, path=d/'map.npy', **(dict(ringlen=16) if c['map'] == 'thin' else {})); log(f'map: {len(nodes):,} nodes, {len(nodes)*3*4*RECORD_STEPS/DECIM/1e9:.1f} GB')
                solver, info = dp.host_and_solver(b, dataset_config()); note('solver')
            cap = [float(x) for x in solver.slab.group.cap]; ne = len(mesh.elements)
            if DT0 > .95*info['host_dt_s']: raise RuntimeError(f'dt0 above 0.95 x stable step {info["host_dt_s"]}')
            b = None; mesh = None; lm.clean(tmp); lm.trim(); PAUSE.unlink(missing_ok=True); log(f'propagating: {solver.n:,} DOFs, {ne:,} elements, {RECORD_STEPS} steps, host dt {info["host_dt_s"]*1e9:.3f} ns'); marks = []

            def progress(done, total, el):
                marks.append((int(done), float(el)))
                if done % 9600 < 48: g = resources(); note(f'step {done}/{total} {el/60:.1f} min, eta {(total-done)*el/max(done, 1)/60:.1f} min, GPU used {g["gpu_used_mib"]:.0f} MiB'); lm.trim()
            if c['map'] == 'thin': dm.continue_zero_input = tail_on_disk(d/'tail.tmp.npy')
            r = dm.run_coupled(solver, DT0, RECORD_STEPS, actuator=act, map_spec=spec, residual_check_every=RESIDUAL_EVERY, energy_every=ENERGY_EVERY, progress=progress)
            n = solver.n; stable = solver.stable; del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        (d/'tail.tmp.npy').unlink(missing_ok=True); pk = mon.peaks(); volt = r.volt[:, [rec_ids.index(p) for p in ids]]; st = stability_v2(r.energy, r.energy_steps, r.steps)
        meta = dict(run=name, variant=name, removed=list(c['removed']), transmitter=tx, ids=ids, engine_receivers=rec_ids, config=bcfg, hashes=hs, mesh_checks=checks, dofs=n, host=info, solver_stable=stable, capacitance_f=cap, **dict(r.metadata.items()),
                    stability=st, map=getattr(r, 'map', None), memory=dict(**pk), lowest_free_ram_gb=low[0], progress_marks=marks[::20], record_convention='slot k = V at t = (k+1) dt; unit impulse 1 V at step 0; all 8 channels; analyse band-limited bursts only')
        np.savez(d/'records.npz', volt=volt, dt=r.dt, energy=r.energy, energy_steps=np.array(r.energy_steps), meta=json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
        ok = bool(np.isfinite(volt).all() and r.max_residual <= 1e-12 and st['passed'])
        res = dict(completed=True, accepted=ok, wall_s=r.wall_s, total_s=time.perf_counter()-t_all, steps=r.steps, dofs=n, max_residual=r.max_residual, stability=st['passed'], peak_rss_gb=pk['peak_rss_bytes']/1e9, lowest_free_ram_gb=low[0],
                   peak_device_used_gb=pk['peak_device_used_bytes']/1e9, files={f.name: dict(bytes=f.stat().st_size, sha256=sha_file(f)) for f in sorted(d.iterdir()) if f.suffix in ('.npz', '.npy')})
        rj.write_text(json.dumps(res, indent=1)); log(f'done {json.dumps({k: v for k, v in res.items() if k != "files"})}'); return res
    except BaseException:
        rj.write_text(json.dumps(dict(completed=False, wall_s=time.perf_counter()-t_all, error=traceback.format_exc()), indent=1)); log('FAILED '+traceback.format_exc()); raise
    finally: logf.close(); lm.clean(tmp); PAUSE.unlink(missing_ok=True)


def chain(names, poll_s=20):
    """Runs one after the other, each in a fresh process; waits for a run already going; stops at the first run that is not accepted."""
    import subprocess
    where = lambda n: (BIG if RUNS[n]['map'] == 'thin' else OUT)/n/'result.json'
    for n in names:
        while resources()['gpu_free_mib'] < 6800: time.sleep(poll_s)
        subprocess.run([sys.executable, '-W', 'ignore', '-m', 'examples.dsm_sim', 'run', n]); r = json.loads(where(n).read_text()) if where(n).exists() else {}
        if not r.get('accepted'): print('STOP: not accepted', n, r.get('error', '')[-600:], flush=True); return
    print('CHAIN DONE', names, flush=True)


if __name__ == '__main__': run(sys.argv[2]) if sys.argv[1] == 'run' else chain(sys.argv[2:])
