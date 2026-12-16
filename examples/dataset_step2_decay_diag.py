"""Dataset step 2c, diagnostics of the record-decay failure (recorded after the failure; no limit is changed here).

Inputs (outputs/dataset-step2, gitignored): tables/D20_d1.5/n0.npz + X_n0.npz (the 500 us test run of the protocol pipeline)
and diag_tail_D20_d1.5_n0.npz (healthy n = 0, 1500 us record, two channels, six sources).
python -m examples.dataset_step2_decay_diag   -> docs/research-results/dataset-step2/decay_failure.json
"""
import math

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from examples.dataset_step2_axisym import DOCS, OUT, band, jdump
from examples.dataset_step2_tables import FREQS, Shape
from traxis import axisym_waves as aw


def main():
    out = dict(shape='D20_d1.5', order=0)
    d = np.load(OUT/'diag_tail_D20_d1.5_n0.npz'); rec, dt = d['rec'], float(d['dt']); t = np.arange(len(rec))*dt; tails = []
    for c, name in ((0, 'U_r mid-plane, inner fit radius'), (1, 'U_z top, inner fit radius')):
        for src in range(6):
            yb = band(rec[:, c, src], dt); pk = abs(yb).max()
            if pk == 0: continue
            seg = yb[(t >= 350e-6) & (t < 500e-6)]; F = abs(np.fft.rfft(seg*np.hanning(len(seg)), 8*len(seg))); fr = np.fft.rfftfreq(8*len(seg), dt)
            tails.append(dict(channel=name, source=src, tail_peak_frequency_hz=float(fr[np.argmax(F)]),
                              **{f'band_tail_{int(a*1e6)}_{int(b*1e6)}us_rel': float(abs(yb[(t >= a) & (t < b)]).max()/pk)
                                 for a, b in ((400e-6, 450e-6), (600e-6, 700e-6), (900e-6, 1000e-6), (1300e-6, 1400e-6))}))
    out['tail_1500us_run'] = tails
    sh = Shape(20, 1.5); r = np.load(sh.dir/'n0.npz'); X = np.load(sh.dir/'X_n0.npz'); out['pipeline_500us_decay'] = sh.state['orders']['0']['decay']
    from examples.dataset_step2_tables import gaussian3
    steps = int(r['steps']); g = gaussian3(steps, dt); tt = np.arange(steps)*dt; rows = []
    for f in (50e3, 200e3, 400e3):
        i = int(np.argmin(abs(FREQS-f))); om = 2*math.pi*FREQS[i]; z = np.exp(1j*om*dt); w2 = ((2-z-1/z)/dt**2).real; U = {}
        for which in ('healthy', 'defect'):
            s = sh.mesh.system(0, defect=(which == 'defect'))
            A = (s.K-w2*sparse.diags(s.mass)+1j*math.sin(om*dt)/dt*sparse.diags(s.eta*s.mass)).tocsc()
            Uf = s.expand(splu(A).solve(s.reduce_load(sh.F).astype(complex)))
            U[which] = np.array([[Uf[3*j+c] for c in range(3)] for j in sh.nodes]).reshape(-1, 6)
        S = np.sum(g*np.exp(-1j*om*tt)); Xh = X['healthy'][i].reshape(-1, 6).astype(complex)
        mis = np.linalg.norm(Xh-U['healthy']*S, axis=0)/np.linalg.norm(Xh, axis=0)
        q = aw.split(sh.modes(i, dt), 0, sh.fit1, np.arange(sh.nz), U['healthy'][:sh.n1*3], (U['defect']-U['healthy'])[:sh.n1*3])
        rows.append(dict(f_hz=float(FREQS[i]), time_domain_dft_vs_exact_steady_state_rel_per_source=mis.tolist(),
                         split_residual_exact_healthy=q['residual_healthy'], split_residual_exact_scattered=q['residual_scattered'],
                         split_residual_time_domain_healthy=float(r['res_h'][i, 0]), split_residual_time_domain_scattered=float(r['res_s'][i, 0])))
        print(rows[-1], flush=True)
    out['frequency_domain_comparison'] = rows
    out['note'] = ('sources 0..5 = F_r(+,-), F_theta(+,-), F_z(+,-) (top+bottom, top-bottom); source 3 at n = 0 is the antisymmetric '
                   'torsion, which drives only SH1 (cut-off 488 kHz), so below 488 kHz its fit-annulus field is evanescent and tiny')
    jdump(DOCS/'decay_failure.json', out)



def record_length():
    """DFT of the 1500 us record truncated at 250/500/1000/1500 us vs the exact CD steady state (U_r mid-plane, inner fit
    radius, healthy n = 0): the truncation error falls only slowly with the record length."""
    import json
    from examples.dataset_step2_tables import gaussian3
    sh = Shape(20, 1.5); d = np.load(OUT/'diag_tail_D20_d1.5_n0.npz'); rec, dt = d['rec'], float(d['dt']); t = np.arange(len(rec))*dt
    g = gaussian3(len(rec)-1, dt); s = sh.mesh.system(0, defect=False); j = sh.nodes[sh.nz//2]; rows = []
    for f in (200e3, 400e3):
        om = 2*math.pi*f; z = np.exp(1j*om*dt); w2 = ((2-z-1/z)/dt**2).real
        A = (s.K-w2*sparse.diags(s.mass)+1j*math.sin(om*dt)/dt*sparse.diags(s.eta*s.mass)).tocsc(); Uf = s.expand(splu(A).solve(s.reduce_load(sh.F).astype(complex)))
        ref = Uf[3*j]*np.sum(g*np.exp(-1j*om*t[:-1]))
        for T in (250e-6, 500e-6, 1000e-6, 1500e-6):
            k = t <= T; X = np.exp(-1j*om*t[k])@rec[k, 0]; e = abs(X-ref)/np.maximum(abs(ref), 1e-300)
            rows.append(dict(f_hz=f, record_s=T, rel_err_per_source={str(i): float(v) for i, v in enumerate(e) if abs(ref[i]) > 0}))
    p = DOCS/'decay_failure.json'; out = json.loads(p.read_text()); out['record_length_convergence'] = rows; jdump(p, out)


if __name__ == '__main__':
    main(); record_length()
