"""Amendment 4, section 4: MKL PARDISO acceptance vs SuperLU on the S1 cases (fixed limits 1e-10).

python -m examples.dataset_step2_pardiso_accept [workers] [threads]
(a) receiver values, all 602 complex frequencies, orders 0/5/17, healthy + defect, vs the cached SuperLU values;
(b) full solution vectors at 10 frequencies per case vs fresh SuperLU.
"""
import sys
import time

import numpy as np

from examples.dataset_step2_axisym import DOCS
from examples.dataset_step2b_accuracy import ACC, Model, axi_load, spec
from traxis import axisym_fd as fd, axisym_harmonic as ax, pardiso_mkl as pm

LIMIT = 1e-10


def receiver_values(m, G):
    U = np.einsum('qj,mjc->mqc', m.Wr, G.reshape(len(G), len(m.nodes), 3))
    return np.stack([np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], m.th[q], n_cur), axis=-1) for q in range(len(m.names))], axis=1)


def main(workers=6, threads=2):
    global n_cur
    pool = fd.Pool(workers, solver='pardiso', threads=threads); m = Model('A0', None); om = m.syn.omegas; out = dict(limit=LIMIT, workers=workers, threads=threads, cases=[])
    for n in (0, 5, 17):
        n_cur = n; rc = ax.clamp_radius(m.mesh, n, m.dt) if n >= 2 else 0.; load = axi_load(m.mesh, n, m.Pm, m.Fm)
        for which in ('healthy', 'defect'):
            ref = np.load(ACC/'A0'/f'{which}_n{n}.npz'); Gs = ref['G'][:len(om)]
            if not np.isclose(float(ref['clamp_r']), rc, rtol=0, atol=1e-15): raise RuntimeError('clamp mismatch')
            t0 = time.perf_counter(); G, meta = pool.map_omegas(spec('A0'), n, which == 'defect', rc, m.dt, om, load, m.gather); wall = time.perf_counter()-t0
            Gp = receiver_values(m, G)
            rel = np.linalg.norm((Gp-Gs).reshape(len(om), -1), axis=1)/np.maximum(np.linalg.norm(Gs.reshape(len(om), -1), axis=1), 1e-300)
            # (b) full vectors
            sysm = m.mesh.system(n, defect=which == 'defect', clamp_r=rc); f = sysm.reduce_load(load).astype(complex); nf = np.linalg.norm(f)
            P = pm.Pardiso(sysm.K); full = []
            for i in np.linspace(0, len(om)-1, 10).round().astype(int):
                w = om[i]; d = fd.shift(sysm, w, m.dt); P.factor(d); xp = P.solve(f); xs, rs = fd._superlu(sysm, w, m.dt, f, nf)
                full.append(dict(f_hz=float(w.real/2/np.pi), rel=float(np.linalg.norm(xp-xs)/np.linalg.norm(xs)),
                                 res_pardiso=fd._residual(sysm, d, xp, f, nf), res_superlu=rs, perturbed=int(P.perturbed)))
            P.release(); del sysm
            c = dict(order=n, which=which, n_freq=len(om), receiver_max_rel=float(rel.max()), receiver_worst_f_hz=float(om[int(rel.argmax())].real/2/np.pi),
                     full_max_rel=max(x['rel'] for x in full), full=full, wall_s=wall, max_residual=max(x['residual'] for x in meta),
                     cpu_s=sum(x['cpu_s'] for x in meta), mtype13=sum(x['pardiso_mtype13'] for x in meta), superlu_fallback=sum(x['superlu_fallback'] for x in meta),
                     perturbed=sum(x['perturbed_factorisations'] for x in meta), peak_worker_commit=max(x['peak_commit'] for x in meta),
                     peak_worker_rss=max(x['rss'] for x in meta))
            out['cases'].append(c)
            print(f"n={n} {which}: receivers max rel {c['receiver_max_rel']:.1e} (at {c['receiver_worst_f_hz']/1e3:.0f} kHz), full vectors {c['full_max_rel']:.1e}, "
                  f"{wall:.0f} s wall, residual {c['max_residual']:.1e}, mtype13 {c['mtype13']}, SuperLU {c['superlu_fallback']}, perturbed {c['perturbed']}, "
                  f"worker commit {c['peak_worker_commit']/1e9:.2f} GB", flush=True)
    pool.close()
    out['worst_receiver'] = max(c['receiver_max_rel'] for c in out['cases']); out['worst_full'] = max(c['full_max_rel'] for c in out['cases'])
    out['passed'] = bool(out['worst_receiver'] <= LIMIT and out['worst_full'] <= LIMIT); out['swap_peak'] = fd.Pool.peak_swap
    import json; (DOCS/'pardiso_acceptance.json').write_text(json.dumps(out, indent=1))
    print(f"PARDISO acceptance {'PASS' if out['passed'] else 'FAIL'}: receivers {out['worst_receiver']:.1e}, full vectors {out['worst_full']:.1e} (limit {LIMIT:.0e})")
    return out


if __name__ == '__main__':
    a = sys.argv[1:]; main(int(a[0]) if a else 6, int(a[1]) if len(a) > 1 else 2)
