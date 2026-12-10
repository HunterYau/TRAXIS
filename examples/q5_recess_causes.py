"""Step 1 follow-up: confirm the causes behind the redefined checks (small runs only).

python -m examples.q5_recess_causes sym <out>      symmetry case: half / full x (atomic twice, deterministic)
python -m examples.q5_recess_causes dod <out>      domain of dependence (bitwise zero before the hop bound)
python -m examples.q5_recess_causes burst10 <step1_out>   5- vs 10-cycle pre-recess check (existing runs)
python -m examples.q5_recess_causes analyze <out>

Small Step 1 domain, Q5-2.5, flat layer interface at z = 1.5 mm, defect plate, S0 incidence.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import q5_recess_patch as Q

Q.INTERFACE_Z = Q.DEPTH
DT = 7.807314408132652e-09; STEPS = 19213
DOCS = Path('docs/research-results/q5-recess-causes')


def _run(out, tag, *, full, deterministic, plate='defect', steps=STEPS):
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.recess_slab import HostOperator, line_source, run
    path = out/f'{tag}.npz'
    if path.exists(): print('SKIP', tag); return
    with PeakMonitor() as mon:
        mesh = Q.mesh_for('Q5-2.5', full_width=full); eta = Q.eta_for(mesh); pts = Q.points(full); pr = Q.probes(mesh, pts)
        op = HostOperator(mesh, Q.material(), keep_elements=~mesh.recess_elements if plate == 'defect' else None, deterministic=deterministic)
        if DT > op.stable_dt: raise RuntimeError('dt above the stable step')
        f = line_source(mesh, Q.XS, 'S0')
        print(f"ESTIMATE {tag}: {op.info['vector_dofs']:,} DOFs, {steps} steps at {DT*1e9:.3f} ns (limit {op.stable_dt*1e9:.2f}), "
              f"~{steps*(5.2e-3 if full else 2.6e-3)*(1.6 if deterministic else 1):.0f} s", flush=True)
        t0 = time.perf_counter(); rec, u = run(op, f, eta, DT, steps, pr); wall = time.perf_counter()-t0
        uu = cp.asnumpy(u); ns = op.ns; plane = np.flatnonzero(abs(mesh.points[:, 1]) < 1e-12)
        final = dict(uy_plane_max=float(abs(uu[ns+plane]).max()), u_max=float(abs(uu).max()))
    info = dict(tag=tag, dofs=op.info['vector_dofs'], steps=steps, dt_s=DT, wall_s=wall, deterministic=deterministic, full_width=full,
                **final, **mon.peaks())
    np.savez(path, rec=rec, labels=np.array([l for l, _ in pts])); (out/f'{tag}.json').write_text(json.dumps(info, indent=1))
    print('DONE', json.dumps(info), flush=True)


def stage_sym(out):
    out.mkdir(parents=True, exist_ok=True)
    _run(out, 'half_atomic', full=False, deterministic=False)
    _run(out, 'full_atomic_A', full=True, deterministic=False)
    _run(out, 'full_atomic_B', full=True, deterministic=False)
    _run(out, 'full_det_A', full=True, deterministic=True)
    _run(out, 'full_det_B', full=True, deterministic=True, steps=2000)          # bitwise run-to-run check
    _run(out, 'half_det', full=False, deterministic=True)


def stage_dod(out):
    """Hop bound and bitwise check for the pre-recess probes (healthy vs defect, S0, 300 steps)."""
    from scipy import sparse
    from traxis.recess_slab import line_source
    out.mkdir(parents=True, exist_ok=True)
    for det in (True, False):
        for plate in ('healthy', 'defect'):
            _run(out, f'dod_{plate}_{"det" if det else "atomic"}', full=False, deterministic=det, plate=plate, steps=300)
    mesh = Q.mesh_for('Q5-2.5'); ns = len(mesh.points); ne = len(mesh.elements); npe = mesh.elements.shape[1]
    E = sparse.csr_matrix((np.ones(ne*npe, bool), (np.repeat(np.arange(ne), npe), mesh.elements.ravel())), shape=(ne, ns))
    ET = E.T.tocsr()

    def hops(start, target):
        reach = np.zeros(ns, bool); reach[start] = True; k = 0
        while not reach[target].any():
            el = (E@reach.astype(np.int8)) > 0; reach = (ET@el.astype(np.int8)) > 0; k += 1
        return k
    f = line_source(mesh, Q.XS, 'S0'); src = np.flatnonzero(f[:ns] != 0)
    rec_nodes = np.unique(mesh.elements[mesh.recess_elements]); hs = hops(src, rec_nodes)
    pts = Q.points(); pr = Q.probes(mesh, pts); res = dict(source_to_recess_hops=hs, probes=[])
    z = {k: np.load(out/f'dod_{k}.npz')['rec'] for k in ('healthy_det', 'defect_det', 'healthy_atomic', 'defect_atomic')}
    lab = [l for l, _ in pts]
    for x in Q.PRE_X:
        for s in ('top', 'bot'):
            l = f'pre{x*1e3:.0f}-{s}'; i = lab.index(l); ids, w = pr[i]; nodes = ids[w != 0]
            hp = hops(rec_nodes, nodes); bound = hs+hp
            row = dict(probe=l, recess_to_probe_hops=hp, bound_record_index=bound)
            for kind in ('det', 'atomic'):
                D = z[f'defect_{kind}'][:, :, i]-z[f'healthy_{kind}'][:, :, i]; nz = np.flatnonzero(abs(D).max(axis=1) != 0)
                H = z[f'healthy_{kind}'][:, :, i]; hz = np.flatnonzero(abs(H).max(axis=1) != 0)
                row[kind] = dict(exactly_zero_before_bound=bool(np.all(D[:bound] == 0)), first_nonzero_index=int(nz[0]) if len(nz) else None,
                                 first_nonzero_healthy_index=int(hz[0]) if len(hz) else None,
                                 max_rel_before_bound=float(abs(D[:bound]).max()/max(abs(H).max(), 1e-300)) if bound else 0.)
            res['probes'].append(row); print(json.dumps(row), flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'domain_of_dependence.json').write_text(json.dumps(res, indent=1))


def stage_burst10(step1_out):
    """Pre-recess check of Step 1 (t_first from analytical c_g at fc) with 5- and 10-cycle bursts, measured from the
    existing impulse responses, against a dispersion prediction (exact Lamb k(f); incident mode over 25 mm, fastest
    scattered mode back to the probe; flat transfer; spectrum truncated at the fundamental-mode limit ~478 kHz)."""
    from scipy.signal import fftconvolve
    from traxis.dispersion import wavenumber_rad_m
    Q.INTERFACE_Z = None                                          # Step 1 runs used the warped interface
    res = []; fmax = .49*Q.bulk_speeds()[1]/Q.T*.999
    for name in ('Q5-2.5', 'Q5-2.0', 'Q4-2.0'):
        R_ = {(p, m): Q.load(step1_out, f'{name}_{p}_{m}') for p in ('healthy', 'defect') for m in ('S0', 'A0')}
        rec, dt, lab = R_['healthy', 'S0']; n = len(rec); t = np.arange(n)*dt
        for inc in ('S0', 'A0'):
            for x in (Q.PRE_X[0], Q.PRE_X[-1]):
                ids = [lab.index(f'pre{x*1e3:.0f}-top'), lab.index(f'pre{x*1e3:.0f}-bot')]
                Dh = (R_['defect', inc][0]-R_['healthy', inc][0])[:, :, ids].reshape(n, -1)
                for fc in Q.FREQS:
                    t1 = (Q.C[0]-Q.R-Q.XS)/Q.cg(fc, inc)+(Q.C[0]-Q.R-x)/Q.cmax(fc); row = dict(mesh=name, incident=inc, x_m=x, frequency_hz=fc, t_first_s=t1)
                    for cyc in (5, 10):
                        nb = int(np.ceil(cyc/fc/dt))+1; b = Q.burst(np.arange(nb)*dt, fc, cyc)
                        Db = fftconvolve(Dh, b[:, None], axes=0)[:n]
                        row[f'measured_{cyc}'] = float(abs(Db[t < t1]).max()/abs(Db).max())
                        if name == 'Q5-2.0':
                            N = 1 << 16; tt = np.arange(N)*dt; B = np.fft.rfft(Q.burst(tt, fc, cyc)); f = np.fft.rfftfreq(N, dt)
                            ok = (f > 2e3) & (f < fmax); ph = np.zeros(len(f))
                            k1 = np.array([wavenumber_rad_m(v, Q.T, inc) for v in f[ok]]); k2 = np.array([wavenumber_rad_m(v, Q.T, 'S0') for v in f[ok]])
                            ph[ok] = k1*(Q.C[0]-Q.R-Q.XS)+k2*(Q.C[0]-Q.R-x)
                            y = np.fft.irfft(np.where(ok, B*np.exp(-1j*ph), 0), N)
                            row[f'predicted_{cyc}'] = float(abs(y[tt < t1]).max()/abs(y).max())
                    res.append(row)
                    if name == 'Q5-2.0': print(json.dumps(row), flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'burst10.json').write_text(json.dumps(res, indent=1))


def stage_analyze(out):
    z = {k: np.load(out/f'{k}.npz') for k in ('half_atomic', 'full_atomic_A', 'full_atomic_B', 'full_det_A', 'full_det_B', 'half_det')}
    info = {k: json.loads((out/f'{k}.json').read_text()) for k in z}
    lab_h = list(z['half_atomic']['labels']); lab_f = list(z['full_atomic_A']['labels']); res = dict(runs=info)

    def asym(F):
        """running max of the asymmetry (mirror pairs, u_y on the plane) / global max, per step."""
        a = np.zeros(len(F))
        for ang in Q.ANGLES[1:-1]:
            for s in ('top', 'bot'):
                u, v = F[:, :, lab_f.index(f'ring{ang}-{s}')], F[:, :, lab_f.index(f'mring{ang}-{s}')]
                a = np.maximum(a, np.maximum.reduce([abs(u[:, 0]-v[:, 0]), abs(u[:, 1]+v[:, 1]), abs(u[:, 2]-v[:, 2])]))
        pl = [i for i, l in enumerate(lab_f) if l.startswith(('plane', 'pre', 'ring0-', 'ring180-'))]
        a = np.maximum(a, abs(F[:, 1, pl]).max(axis=1))
        return np.maximum.accumulate(a)/abs(F).max()
    for k in ('full_atomic_A', 'full_atomic_B', 'full_det_A'):
        a = asym(z[k]['rec']); ks = np.arange(1, len(a)+1); sel = ks >= 1000
        slope = float(np.polyfit(np.log(ks[sel]), np.log(np.maximum(a[sel], 1e-300)), 1)[0])
        res[k] = dict(asymmetry_final=float(a[-1]), checkpoints={int(c): float(a[c-1]) for c in (1000, 2000, 5000, 10000, len(a))},
                      loglog_slope_after_1000=slope, uy_plane_all_nodes_final_rel=info[k]['uy_plane_max']/info[k]['u_max'])
        hv = z['half_atomic' if 'atomic' in k else 'half_det']['rec']; F = z[k]['rec']
        res[k]['full_vs_half_rel'] = float(max(abs(F[:, :, lab_f.index(l)]-hv[:, :, lab_h.index(l)]).max() for l in lab_h)/abs(F).max())
    A, B = z['full_atomic_A']['rec'], z['full_atomic_B']['rec']; dA, dB = z['full_det_A']['rec'][:2000], z['full_det_B']['rec']
    res['run_to_run'] = dict(atomic_rel=float(abs(A-B).max()/abs(A).max()), deterministic_max_abs=float(abs(dA-dB).max()),
                             deterministic_bitwise_identical=bool(np.array_equal(dA, dB)),
                             atomic_rel_checkpoints={int(c): float(abs(A[:c]-B[:c]).max()/abs(A).max()) for c in (1000, 5000, 10000, len(A))})
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'symmetry_rounding.json').write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != 'runs'}, indent=1))


if __name__ == '__main__':
    stage, out = sys.argv[1], Path(sys.argv[2])
    {'sym': stage_sym, 'dod': stage_dod, 'burst10': stage_burst10, 'analyze': stage_analyze}[stage](out)
