"""Full-plate runs of the glue test (docs/dsm-glue-protocol.md, step 4), on the mesh of sim30/Z_healthy. Based on dsm_sim.run; new folder, nothing existing is written.

  python -m examples.dsm_glue_full run R30 | G_healthy | G_defect        chain <names>
"""
import gc
import json
import subprocess
import sys
import time
import traceback

import numpy as np

from examples import dsm_glue as g, dsm_lowmem as lm, dsm_ram as ram, dsm_sim as ds
from examples.dsm_stage1 import DECIM, DT0, RECORD_STEPS, resources
from examples.dsm_stage3 import ENERGY_EVERY, RESIDUAL_EVERY, hashes, sha_file

GLUE = dict(P1=15, P2=52, P3=35, P4=22, P5=58, P6=41, P7=12, P8=47); ALL30 = {k: 30 for k in GLUE}; GPU_FREE, DISK_FREE = 6200, 7.
RUNS = dict(R30=dict(um=ALL30, removed=(), rings=True), G_healthy=dict(um=GLUE, removed=(), rings=False), G_defect=dict(um=GLUE, removed=('Z',), rings=False), R30_P2=dict(um=ALL30, removed=(), rings=True, tx='P2'))
SAME = ('mesh_nodes', 'all_elements', 'recess_flags', 'material', 'source_physical', 'source_discrete', 'damping')


def run(name):
    import cupy as cp
    from examples.q5_plate8_protocol import dataset_config, stability_v2
    from traxis import dsm_maps as dm, dsm_plate as dp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_plate8 import engine_receivers
    c = RUNS[name]; tx = c.get('tx', 'P1'); d = g.OUT/name; tmp = g.OUT/f'tmp_{name}'; rj = d/'result.json'
    if rj.exists() and json.loads(rj.read_text()).get('accepted'): print('already done', name); return
    d.mkdir(parents=True, exist_ok=True); low = [99.]; logf = open(d/'progress.log', 'w', buffering=1); t0 = time.perf_counter(); log = lambda s: (logf.write(f'{time.strftime("%H:%M:%S")} {s}\n'), print(f'{time.strftime("%H:%M:%S")} {name}: {s}'[:400], flush=True))
    ram.wait(ds.SETUP_GB, name); r0 = resources()
    if r0['gpu_free_mib'] < GPU_FREE or r0['disk_c_free_gb'] < DISK_FREE: raise SystemExit(f'not started: GPU free {r0["gpu_free_mib"]} MiB, C: free {r0["disk_c_free_gb"]:.1f} GB')
    note = lambda k: (low.__setitem__(0, min(low[0], ram.free_gb())), log(f'{k}: free RAM {ram.free_gb():.2f} GB'))
    try:
        with PeakMonitor(interval_s=.5) as mon:
            log(f'building; {json.dumps(r0)}'); mesh = lm.spill(ds.plate(True), tmp); note('mesh'); b = dp.build_cpu(mesh, tx, c['removed'], bond_m={k: v/1e6 for k, v in c['um'].items()}); note('PZT bodies')
            with lm.geometry_on_disk(tmp):
                h0 = json.loads(str(np.load(ds.OUT/'healthy_mesh.npz')['hashes'])); hs = hashes(b); keys = [k for k in SAME if tx == 'P1' or 'source' not in k]; ok = all(hs[k] == h0[k] for k in keys) and np.array_equal(~b.keep, mesh.recess_flags['Z'] if c['removed'] else np.zeros(len(b.keep), bool))
                same_pzt = hs['pzt_bodies'] == h0['pzt_bodies']; ok &= tx != 'P1' or same_pzt == (c['um'] == ALL30); um = [x.report['bond']['thickness_m']*1e6 for x in b.bodies]; ok &= np.allclose(um, [c['um'][i] for i in b.ids]); log(f'mesh {"PASS" if ok else "FAIL"}; PZT matrices equal to Z_healthy: {same_pzt}; glue {dict(zip(b.ids, np.round(um, 3)))}')
                if not ok: raise RuntimeError('mesh match failed')
                rec, rid = engine_receivers(b); act = b.ids.index(tx); ids = list(b.ids); spec = None
                if c['rings']: nodes, G = g.rings(mesh, mesh.pzt_centers); np.savez(d/'nodes.npz', points=np.asarray(mesh.points[nodes]), **{f'group_{k}': v for k, v in G.items()}); spec = dict(nodes=nodes, ns=len(mesh.points), decimation=DECIM, path=d/'map.npy')
                solver, info = dp.host_and_solver(b, dataset_config()); note('solver')
            cap = [float(x) for x in solver.slab.group.cap]; cfg = b.cfg; b = None; mesh = None; lm.clean(tmp); lm.trim(); log(f'propagating: {solver.n:,} DOFs, {RECORD_STEPS} steps')

            def progress(done, total, el):
                if done % 9600 < 48: note(f'step {done}/{total} {el/60:.1f} min, eta {(total-done)*el/max(done, 1)/60:.1f} min, GPU used {resources()["gpu_used_mib"]:.0f} MiB'); lm.trim()
            r = dm.run_coupled(solver, DT0, RECORD_STEPS, actuator=act, map_spec=spec, residual_check_every=RESIDUAL_EVERY, energy_every=ENERGY_EVERY, progress=progress); stable = solver.stable; del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        pk = mon.peaks(); volt = r.volt[:, [rid.index(p) for p in ids]]; st = stability_v2(r.energy, r.energy_steps, r.steps); ok = bool(np.isfinite(volt).all() and r.max_residual <= 1e-12 and st['passed'])
        np.savez(d/'records.npz', volt=volt, dt=r.dt, energy=r.energy, energy_steps=np.array(r.energy_steps), meta=json.dumps(dict(run=name, removed=list(c['removed']), transmitter=tx, ids=ids, glue_um=c['um'], config=cfg, hashes=hs, stable=stable, capacitance_f=cap, stability=st, map=getattr(r, 'map', None), **dict(r.metadata.items())), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
        res = dict(accepted=ok, wall_s=r.wall_s, total_s=time.perf_counter()-t0, stable_ns=min(stable.values())*1e9, max_residual=r.max_residual, stability=st['passed'], lowest_free_ram_gb=low[0], peak_device_used_gb=pk['peak_device_used_bytes']/1e9, records_sha256=sha_file(d/'records.npz')); rj.write_text(json.dumps(res, indent=1)); log(f'done {json.dumps(res)}')
        if not ok: raise SystemExit('not accepted')
    except BaseException: log('FAILED '+traceback.format_exc()); raise
    finally: logf.close(); lm.clean(tmp)


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(sys.argv[2])
    else:
        for n in sys.argv[2:]:
            if subprocess.run([sys.executable, '-W', 'ignore', '-m', 'examples.dsm_glue_full', 'run', n]).returncode: raise SystemExit(f'STOP at {n}')
