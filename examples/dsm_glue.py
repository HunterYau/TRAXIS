"""Glue thickness table for one PZT (docs/dsm-glue-protocol.md, steps 1-3): small runs.

  python -m examples.dsm_glue run <name> [...]     GPU, one after the other, each in a fresh process; finished runs are skipped
  python -m examples.dsm_glue list
"""
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_ram as ram
from examples.dsm_stage1 import DT0

OUT = Path('outputs/dsm/glue'); RES = Path('docs/research-results/dsm/glue'); RHO = (.012, .016, .020, .024, .028, .032); HW = 1.5e-4; T_SMALL = 150e-6; FRAME = .060
TABLE = (10, 20, 30, 45, 60); TEST = (15, 52); PAIR = {'A': (.090, .100), 'B': (.150, .100)}
RUNS = {f't{t}': dict(um=t) for t in TABLE+TEST}
RUNS.update({'plain30': dict(um=None), **{f'fine{t}': dict(um=t, fine=True) for t in (10, 30, 60)}, **{f'half{t}': dict(um=t, half=2) for t in (10, 30)}, **{f'big{t}': dict(um=t, L=.260) for t in (30, 60)}})
RUNS.update({f'pair{t}': dict(pair=True, um=t, tx='A') for t in (30, 10, 60)}); RUNS['swap10'] = dict(pair=True, um=10, tx='B')


def gpu_busy():
    """Compute programs on the GPU that are not this one (graphics programs of the desktop do not count)."""
    o = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split(','); return float(o[0]), float(o[1])


def rings(mesh, centres):
    from traxis import dsm_plate as dp
    G = {k: dp.surface_ring_nodes(mesh, c, RHO, HW) for k, c in centres.items()}; nodes = np.unique(np.concatenate(list(G.values()))); return nodes, {k: np.searchsorted(nodes, g) for k, g in G.items()}


def build(c):
    from traxis import dsm_plate as dp
    old = dp.PZT_PATCH
    if c.get('fine'): dp.PZT_PATCH = dict(old, n_in=3, n_out=3)
    try:
        if c.get('pair'): mesh = dp.build_mesh((.240, .200), PAIR, [], interface_z=.002); tx = c['tx']; b = {'A': 30e-6, 'B': c['um']*1e-6}
        else: L = c.get('L', .200); mesh = dp.build_mesh(L, {'A': (L/2, L/2)}, [], interface_z=.002); tx = 'A'; b = None if c['um'] is None else {'A': c['um']*1e-6}
        return dp.build_cpu(mesh, tx, frame=FRAME, bond_m=b), tx
    finally: dp.PZT_PATCH = old


def run(name):
    import cupy as cp
    from examples.dsm_stage3 import hashes
    from examples.q5_plate8_protocol import dataset_config
    from traxis import dsm_maps as dm, dsm_plate as dp
    from traxis.q5_plate8 import engine_receivers
    c = RUNS[name]; d = OUT/name
    if (d/'records.npz').exists(): print('already done', name); return
    d.mkdir(parents=True, exist_ok=True); ram.wait(2., name); u, free = gpu_busy()
    if free < 3000: raise SystemExit(f'GPU free {free} MiB')
    t0 = time.perf_counter(); b, tx = build(c); rec, rid = engine_receivers(b); h = hashes(b)['pzt_bodies']; m = b.mesh; nodes, G = rings(m, m.pzt_centers)
    np.savez(d/'nodes.npz', points=np.asarray(m.points[nodes]), **{f'group_{k}': g for k, g in G.items()}); q = c.get('half', 1); steps = int(round(T_SMALL/DT0))*q; solver, info = dp.host_and_solver(b, dataset_config()); low = ram.free_gb()
    r = dm.run_coupled(solver, DT0/q, steps, actuator=b.ids.index(tx), map_spec=dict(nodes=nodes, ns=len(m.points), decimation=54*q, path=d/'map.npy'), residual_check_every=1000)
    volt = r.volt[:, [rid.index(p) for p in b.ids]]; meta = dict(run=name, **c, transmitter=tx, ids=b.ids, dofs=int(solver.n), stable=solver.stable, host=info, capacitance_f=[float(x) for x in solver.slab.group.cap], map=r.map, wall_s=r.wall_s, total_s=time.perf_counter()-t0,
        max_residual=r.max_residual, pzt_bodies=h, bond_um=[x.report['bond']['thickness_m']*1e6 for x in b.bodies], lowest_ram_gb=min(low, ram.free_gb()))
    if not (np.isfinite(volt).all() and r.max_residual <= 1e-12): raise ArithmeticError(f'{name}: residual {r.max_residual}')
    np.savez(d/'records.npz', volt=volt, dt=r.dt, meta=json.dumps(meta, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    print(time.strftime('%H:%M:%S'), name, f'{solver.n:,} DOFs, bond {meta["bond_um"]}, run {r.wall_s:.0f} s, total {meta["total_s"]:.0f} s, stable {min(solver.stable.values())*1e9:.2f} ns, residual {r.max_residual:.1e}, RAM free {meta["lowest_ram_gb"]:.1f} GB', flush=True); del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    if sys.argv[1] == 'list': print(list(RUNS))
    elif sys.argv[1] == 'one': run(sys.argv[2])
    else:
        for n in sys.argv[2:]:
            if subprocess.run([sys.executable, '-W', 'ignore', '-m', 'examples.dsm_glue', 'one', n]).returncode: raise SystemExit(f'STOP at {n}')
