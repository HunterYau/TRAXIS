"""Diagnostic after the S1 FAIL (amendment 1; the verdict stands): n = 17 synthesis error vs the synthesis cut-off
(800 kHz fixed; 1200 kHz here), and its size relative to the n = 0 field of the same channel set.
python -m examples.dataset_step2b_s1_diag [workers]  -> docs/research-results/dataset-step2/s1_failure_diag.json"""
import sys
import numpy as np
from examples.dataset_step2_axisym import DOCS, OUT, band, bursts, jdump
from examples.dataset_step2b_accuracy import ACC, Model, axi_load, spec
from examples.dataset_step2_crosscheck import FREQS, WIN_END
from examples.q5_phase3_strip import burst
from traxis import axisym_fd as fd, axisym_harmonic as ax
from traxis.mesh_pass_metrics import compare

if __name__ == '__main__':
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 8; pool = fd.Pool(W); m = Model('A0', pool); n = 17; out = dict(order=n, rows=[])
    t = np.arange(m.nt)*m.dt+m.dt; keep = t <= WIN_END; td = np.load(OUT/f'b_axi_n{n}.npz'); rc = float(td['clamp_r'])
    ref0 = {}
    for fmax in (800e3, 1200e3):
        syn = fd.Synthesis(m.dt, m.nt, fmax=fmax)
        for which in ('healthy', 'defect'):
            path = ACC/'s1diag'/f'{which}_n{n}_f{int(fmax/1e3)}.npz'; path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists(): G = np.load(path)['G']
            else:
                G0 = np.load(ACC/'A0'/f'{which}_n{n}.npz')['G']; extra = syn.omegas[len(G0):]
                if len(extra):
                    Ge, _ = pool.map_omegas(spec('A0'), n, which == 'defect', rc, m.dt, extra, axi_load(m.mesh, n, m.Pm, m.Fm), m.gather)
                    U = np.einsum('qj,mjc->mqc', m.Wr, Ge.reshape(len(Ge), len(m.nodes), 3))
                    Ge = np.stack([np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], m.th[q], n), axis=-1) for q in range(4)], axis=1)
                    G = np.concatenate([G0, Ge])
                else: G = G0
                np.savez(path, G=G)
            def cart(rec):
                U = np.einsum('qj,tjc->tqc', m.Wr, rec)
                return np.stack([np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], m.th[q], n_), axis=1) for q in range(4)], axis=1)
            n_ = n; x = cart(td[which])[1:m.nt+1].reshape(m.nt, -1)
            if which not in ref0:
                n_ = 0; z0 = np.load(OUT/'b_axi_n0.npz')[which]; x0 = cart(z0)[1:m.nt+1].reshape(m.nt, -1); del z0; n_ = n
                ref0[which] = {fc: float(np.abs(band(np.stack([bursts(x0[:, j], m.dt, [fc])[fc] for j in range(12)], axis=1), m.dt)[keep]).max()) for fc in FREQS}; del x0
            worst = dict(env=0., ph=0., abs_vs_total=0.)
            for fc in FREQS:
                a = band(np.stack([bursts(x[:, j], m.dt, [fc])[fc] for j in range(12)], axis=1), m.dt)
                B = syn.burst_spectrum(burst(np.arange(int(5/fc/m.dt)+2)*m.dt, fc)); b = band(syn.records(G.reshape(len(G), -1), B), m.dt)
                en = np.linalg.norm(a[keep], axis=0).reshape(-1, 3)
                for j in range(12):
                    q, c = divmod(j, 3)
                    if en[q, c] == 0 or en[q, c] < .01*en[q].max(): continue
                    r = compare(t, b[:, j], a[:, j], fc, WIN_END, arrival=False)
                    worst['env'] = max(worst['env'], r['envelope_relative']); worst['ph'] = max(worst['ph'], r['phase_periods'])
                # size of the n = 17 synthesis error relative to the TOTAL field of that channel (time-stepped sum of orders 0..20)
                worst['abs_vs_total'] = max(worst['abs_vs_total'], float(np.max(np.abs(a[keep]-b[keep])))/ref0[which][fc])
            out['rows'].append(dict(fmax_hz=fmax, which=which, n_freq=syn.M+1, worst_envelope=worst['env'], worst_phase=worst['ph'], max_diff_over_n0_peak=worst['abs_vs_total']))
            print(out['rows'][-1], flush=True)
    pool.close(); jdump(DOCS/'s1_failure_diag.json', out)
