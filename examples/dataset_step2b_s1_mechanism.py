"""Analysis only (no solves): why S1 needed a rebuild above the 500 kHz band edge. Order 17, healthy, A0, cached
transforms on the 1200 kHz grid and the time-stepped record. -> docs/research-results/dataset-step2/s1_mechanism.json"""
import numpy as np
from examples.dataset_step2_axisym import DOCS, OUT, band, bursts, jdump
from examples.dataset_2d_proof_v2 import band_weight
from examples.dataset_step2b_accuracy import ACC, Model
from examples.dataset_step2_crosscheck import WIN_END
from examples.q5_phase3_strip import burst
from traxis import axisym_fd as fd, axisym_harmonic as ax

if __name__ == '__main__':
    m = Model('A0'); n = 17; dt, nt = m.dt, m.nt; t = np.arange(nt)*dt+dt; keep = t <= WIN_END; q, c = 0, 2; fc = 150e3; out = {}
    G = np.load(ACC/'A0'/'healthy_n17.npz')['G'][:, q, c]                                   # (602,) P1 u_z
    td = np.load(OUT/'b_axi_n17.npz')['healthy']; U = np.einsum('qj,tjc->tqc', m.Wr, td)
    x = np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], m.th[q], n), axis=1)[1:nt+1, c]
    a = band(bursts(x, dt, [fc])[fc], dt); ref = np.abs(a[keep]).max()
    def syn(fmax, ns=nt, prefilter=False, taper=0.):
        s = fd.Synthesis(dt, nt, fmax=fmax); s.nsteps = ns; Gs = G[:s.M+1].copy()
        B = s.burst_spectrum(burst(np.arange(int(5/fc/dt)+2)*dt, fc))
        if prefilter: Gs = Gs*band_weight(s.omegas.real/2/np.pi)
        y = s.records(Gs, B)
        if taper:
            k = int(taper/dt); y[-k:] *= .5*(1+np.cos(np.pi*np.arange(k)/k))
        return band(y, dt)[:nt]
    def err(b): return float(np.abs(b[keep]-a[keep]).max()/ref)
    def d(b1, b2): return float(np.abs(b1[keep]-b2[keep]).max()/ref)
    out['baseline_vs_TD'] = {f'{int(f/1e3)}k': err(syn(f)) for f in (500e3, 800e3, 1200e3)}
    out['prefilter_W_before_unwind_vs_TD'] = {f'{int(f/1e3)}k': err(syn(f, prefilter=True)) for f in (500e3, 800e3, 1200e3)}
    long = int(450e-6/dt)
    out['record_450us_syn_f_vs_syn1200'] = {f'{int(f/1e3)}k': d(syn(f, ns=long), syn(1200e3, ns=long)) for f in (500e3, 800e3)}
    out['record_250us_syn_f_vs_syn1200'] = {f'{int(f/1e3)}k': d(syn(f), syn(1200e3)) for f in (500e3, 800e3)}
    out['taper25us_syn_f_vs_syn1200'] = {f'{int(f/1e3)}k': d(syn(f, taper=25e-6), syn(1200e3, taper=25e-6)) for f in (500e3, 800e3)}
    # raw (unfiltered) rebuild error vs time, and the order-17 spectrum
    s8, s12 = fd.Synthesis(dt, nt, fmax=800e3), fd.Synthesis(dt, nt, fmax=1200e3); B12 = s12.burst_spectrum(burst(np.arange(int(5/fc/dt)+2)*dt, fc))
    r8, r12 = s8.records(G[:s8.M+1], B12[:s8.M+1]), s12.records(G, B12); e = r8-r12
    out['raw_error_vs_time'] = {f'{int(T*1e6)}us': float(np.abs(e[(t > T-10e-6) & (t <= T)]).max()/ref) for T in (50e-6, 100e-6, 150e-6, 200e-6, 250e-6)}
    out['raw_error_growth_vs_exp_sigma_t'] = {f'{int(T*1e6)}us': float(np.exp(s12.sigma*T)) for T in (50e-6, 100e-6, 150e-6, 200e-6, 250e-6)}
    f = s12.omegas.real/2/np.pi; Y = np.abs(G*B12)
    out['spectrum_P1uz_150k'] = dict(peak_inband=float(Y[f <= 500e3].max()), max_500_800k=float(Y[(f > 500e3) & (f <= 800e3)].max()),
                                     max_800_1200k=float(Y[f > 800e3].max()), f_of_max_above_500k=float(f[f > 500e3][np.argmax(Y[f > 500e3])]))
    G0 = np.load(ACC/'A0'/'healthy_n0.npz')['G'][:, q, c]; Y0 = np.abs(G0*B12)
    out['spectrum_P1uz_150k_order0'] = dict(peak_inband=float(Y0[f <= 500e3].max()), max_800_1200k=float(Y0[f > 800e3].max()))
    for k, v in out.items(): print(k, {a_: (f'{b_:.2e}' if isinstance(b_, float) else b_) for a_, b_ in v.items()})
    jdump(DOCS/'s1_mechanism.json', out)
