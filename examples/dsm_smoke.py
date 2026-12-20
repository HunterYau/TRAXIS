"""DSM smoke test (tiny plate): builder + map recorder. The map must not change the run (bitwise voltages) and its
reconstructed spectrum must equal the DFT of per-step probe records of the same nodes.
python -m examples.dsm_smoke [outdir]"""
import json, sys, time
from pathlib import Path
import numpy as np


def main(out):
    import cupy as cp
    from examples.q5_plate8_protocol import dataset_config
    from traxis import dsm_plate as dp, dsm_maps as dm
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rec = [dict(id='A', c=(.060, .055), R=.020, depth=.002, P=.025, n_in=4, n_out=6)]
    mesh = dp.build_mesh(.100, {'P1': (.015, .015)}, rec, interface_z=.002)
    res = {}
    for removed in ((), ('A',)):
        b = dp.build_cpu(mesh, 'P1', removed); solver, info = dp.host_and_solver(b, dataset_config())
        nodes = dp.surface_ring_nodes(mesh, (.060, .055), (.030,), .001); ns = len(mesh.points)
        steps = 600; dt0 = 4.61186e-9
        if dt0 > info['host_dt_s']: raise RuntimeError(f'dt0 above host stable {info["host_dt_s"]}')
        r0 = dm.run_coupled(solver, dt0, steps, actuator=0)
        r1 = dm.run_coupled(solver, dt0, steps, actuator=0, probes=nodes,
                            map_spec=dict(nodes=nodes, ns=ns, decimation=54, path=out/f'map_{len(removed)}.npy'))
        same = bool(np.array_equal(r0.volt, r1.volt))
        # spectrum of the map vs the DFT of the per-step probes (slot k = u at (k+1) dt), x = 0 after the record
        f = np.arange(19, 423)/900e-6; t = (np.arange(steps)+1)*dt0
        P = np.einsum('fk,kcp->fcp', np.exp(-2j*np.pi*f[:, None]*t[None, :]), r1.disp).reshape(len(f), -1)   # (f, c*P+p)
        M = dm.spectrum(np.load(out/f'map_{len(removed)}.npy'), r1.map, f)
        rel = float(abs(M-P).max()/abs(P).max())
        res['_'.join(removed) or 'healthy'] = dict(info={k: v for k, v in info.items()}, volt_bitwise_equal=same, map_vs_probe_dft_rel=rel, map=r1.map,
                                                    stable=solver.stable, wall_s=[r0.wall_s, r1.wall_s], dofs=solver.n)
        print(removed, 'volt equal', same, 'map vs probe DFT', rel, 'stable', solver.stable, 'host', info['host_dt_s'], 'min edge', info['min_edge_m'], flush=True)
        del solver; cp.get_default_memory_pool().free_all_blocks()
    (out/'smoke.json').write_text(json.dumps(res, indent=1, default=str))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'outputs/dsm/smoke')
