"""Step 2: 2-D free-edge reflection test (plane strain, intact strip, Q4/Q5, pure S0 / pure A0, 50-300 kHz).

The Phase 3 strip (500 mm plate, source at 150 mm, probes 200/300/350/450 mm, 360 mm left absorbing layer) with the far
absorbing end replaced by a traction-free edge at x = 500 mm. The reflected wave is separated exactly as
    reflected = free-edge run - reference run (right layer 1.08 m),
the two strips being identical node for node on x <= 500 mm (traxis.strip_ends). The reference-layer residual is bounded
by a 2.16 m layer run (Q5-2.5-f2).

Checks
  energy      sum(reflected^2) / sum(incident^2) per mode channel, 5-cycle Hann bursts (Parseval: band-weighted mean of
              |R(f)|^2, = 1 for a lossless free edge below the first cutoff); pass |ratio - 1| < 1 %.
  meshes      Phase 2 compare() of the reflected packet: arrival < 0.05 T, windowed envelope and phase < 2 % (Hann).
  causality   reflected signal before the bulk-P time (path 150->500->x mm at c_L) below 1e-6 of its peak and smaller on
              the finer mesh; sin^4-windowed reference burst (decided before these results).
  backward    from the existing Phase 3 notch runs (no new runs): notch - intact at x = 200 mm (only backward waves exist
              there), S0 and A0 channels, compared between meshes (Hann) + causality (sin^4).

Same-mesh fix for the backward wave: Phase 3 built its intact strips WITHOUT the notch breakpoints (235/265 mm), so at
h = 2.0 mm the intact and notch meshes differ on 200-300 mm. Stage 'intact' reruns those intact strips on the notch mesh
(Q5-2.0-f2, Q4-2.0-f2, Q5-2.0-f1; 250 us, Phase 3 dt); the analysis reports both versions.

python -m examples.q5_step2_free_edge run|intact|analyze
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from traxis.mesh_pass_metrics import analytical_group_velocity, band_limit, compare, padded_analytic
from traxis.plane_strain_sem import LAM, MU, RHO, memory_estimate_bytes, run, stable_dt
from traxis.strip_ends import build_strip_ends

OUT = Path('outputs/q5-step2-free-edge'); DOCS = Path('docs/research-results/q5-step2-free-edge'); PH3 = Path('outputs/q5-phase3')
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 300e3); OBS = (.20, .30, .35, .45); TOP = 3.175e-3; XS = .15; L = .5
MESHES = {'Q5-2.5-f2': (5, 2.5e-3, [0, 1.5e-3, 2.3375e-3, TOP]), 'Q5-2.0-f2': (5, 2.0e-3, [0, 1.5e-3, 2.3375e-3, TOP]),
          'Q4-2.0-f2': (4, 2.0e-3, [0, 1.5e-3, 2.3375e-3, TOP]), 'Q5-2.0-f1': (5, 2.0e-3, [0, 1.5e-3, TOP]),
          'Q5-2.5-f1': (5, 2.5e-3, [0, 1.5e-3, TOP])}
PAIRS = [('Q5-2.5-f2', 'Q5-2.0-f2', 'h: Q5 2.5 vs 2.0 (f2)', True), ('Q5-2.5-f1', 'Q5-2.0-f1', 'h: Q5 2.5 vs 2.0 (f1, production layering)', True),
         ('Q4-2.0-f2', 'Q5-2.0-f2', 'p: Q4 vs Q5 at 2.0 (f2)', False), ('Q5-2.0-f1', 'Q5-2.0-f2', 'layers: f1 vs f2 (Q5 2.0)', False)]
RIGHT_REF, RIGHT_CHECK = 1.08, 2.16
T_REC = 600e-6; ENERGY_PASS = .01; CAUSAL_LIMIT = 1e-6
LIMIT_S, LIMIT_B = 600., 6e9; RATE = 1.6e-3/8.99e6      # Phase 3: s per stored nonzero per step (RTX 3060 Ti)
C_L = float(np.sqrt((LAM+2*MU)/RHO))


def strip(name, right):
    p, h, z = MESHES[name]; return build_strip_ends(p, h, z, breakpoints_x=[XS, *OBS], right_layer_m=right)


def channels(s):
    keys = [(x, surf, c) for x in OBS for surf in ('top', 'bottom') for c in (0, 1)]
    return keys, [2*s.node(x, TOP if surf == 'top' else 0.)+c for x, surf, c in keys]


def load_for(s, mode):
    f = np.zeros(s.dofs); f[2*s.node(XS, TOP)] = 1.; f[2*s.node(XS, 0.)] = 1. if mode == 'S0' else -1.; return f


def stage_run():
    from traxis.peak_monitor import PeakMonitor
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, r) for m in MESHES for r in (0., RIGHT_REF)]+[('Q5-2.5-f2', RIGHT_CHECK)]
    built = {j: strip(*j) for j in jobs}
    limits = {f'{m}|{r}': stable_dt(s)[0] for (m, r), s in built.items()}
    dt = float(np.floor(.9*min(limits.values())*2e9)/2e9); n = int(round(T_REC/dt))
    setup = dict(dt_s=dt, steps=n, stable_dt_s=limits, c_L=C_L); (OUT/'setup.json').write_text(json.dumps(setup, indent=1))
    print('COMMON DT', dt, 'steps', n, flush=True)
    sig = np.zeros(n); sig[0] = 1.
    for (m, r), s in built.items():
        for mode in ('S0', 'A0'):
            tag = f'{m}-R{r:g}-{mode}'; path = OUT/f'{tag}.npz'
            if path.exists(): print('SKIP', tag); continue
            keys, dofs = channels(s); mem = memory_estimate_bytes(s, n, len(dofs)); est = n*s.info['nnz']*RATE
            print(f'ESTIMATE {tag}: dofs={s.dofs} nnz={s.info["nnz"]} steps={n} dt={dt*1e9:.2f} ns host/device ~{mem/1e6:.0f} MB, ~{est:.0f} s', flush=True)
            if est > LIMIT_S or mem > LIMIT_B: raise RuntimeError('over the small-test limits')
            with PeakMonitor() as mon:
                rec, info = run(s, load_for(s, mode), sig, dt, dofs)
            info.update(tag=tag, mesh_info=s.info, **mon.peaks())
            np.savez(path, rec=rec, keys=np.array([f'{x}|{a}|{c}' for x, a, c in keys]), dt=dt)
            (OUT/f'{tag}.json').write_text(json.dumps(info, indent=1, default=str)); print('DONE', json.dumps({k: info[k] for k in (
                'tag', 'dofs', 'wall_s', 'peak_rss_bytes', 'process_lifetime_peak_bytes', 'peak_cupy_pool_bytes', 'peak_device_used_bytes')}), flush=True)


def stage_intact():
    """Intact strips on the Phase 3 notch mesh (notch breakpoints kept, no elements removed), Phase 3 dt / length."""
    from examples.q5_phase3_strip import MESHES as M3, NOTCH, strip_for
    from traxis.peak_monitor import PeakMonitor
    ph3 = json.loads((PH3/'runs.json').read_text()); dt3 = ph3['dt_s']; n3 = len(np.load(PH3/'impulse-Q5-2.0-f2-intact-S0.npz')['rec'])-1
    sig = np.zeros(n3); sig[0] = 1.
    for m in ('Q5-2.0-f2', 'Q4-2.0-f2', 'Q5-2.0-f1'):
        p_, h, z = M3[m]; s = build_strip_ends(p_, h, z, breakpoints_x=[XS, *OBS, NOTCH[0], NOTCH[1]])
        notch = strip_for(m, 'notch'); xs, xn = np.unique(np.round(s.points[:, 0], 12)), np.unique(np.round(notch.points[:, 0], 12))
        if not np.array_equal(xs, xn): raise RuntimeError('intact strip does not share the notch mesh')
        for mode in ('S0', 'A0'):
            tag = f'intact-on-notch-mesh-{m}-{mode}'; path = OUT/f'{tag}.npz'
            if path.exists(): print('SKIP', tag); continue
            keys, dofs = channels(s); est = n3*s.info['nnz']*RATE; mem = memory_estimate_bytes(s, n3, len(dofs))
            print(f'ESTIMATE {tag}: dofs={s.dofs} steps={n3} dt={dt3*1e9:.2f} ns ~{mem/1e6:.0f} MB ~{est:.0f} s', flush=True)
            if est > LIMIT_S or mem > LIMIT_B: raise RuntimeError('over the small-test limits')
            with PeakMonitor() as mon: rec, info = run(s, load_for(s, mode), sig, dt3, dofs)
            info.update(tag=tag, mesh_info=s.info, **mon.peaks())
            np.savez(path, rec=rec, keys=np.array([f'{x}|{a}|{c}' for x, a, c in keys]), dt=dt3)
            (OUT/f'{tag}.json').write_text(json.dumps(info, indent=1, default=str)); print('DONE', json.dumps({k: info[k] for k in (
                'tag', 'dofs', 'wall_s', 'peak_rss_bytes', 'process_lifetime_peak_bytes', 'peak_cupy_pool_bytes', 'peak_device_used_bytes')}), flush=True)


def load(path):
    z = np.load(path); keys = [k.split('|') for k in z['keys']]
    return z['rec'], [(float(x), s, int(c)) for x, s, c in keys], float(z['dt'])


def channel(rec, keys, x, mode):
    top = rec[:, keys.index((x, 'top', 0))]; bot = rec[:, keys.index((x, 'bottom', 0))]
    return (top+bot)/2 if mode == 'S0' else (top-bot)/2


def hann(t, fc, cycles=5):
    T = cycles/fc; ins = (t >= 0) & (t <= T); return np.where(ins, np.sin(np.pi*t/T)**2*np.sin(2*np.pi*fc*t), 0.)


def sin4(t, fc, cycles=5):
    T = cycles/fc; ins = (t >= 0) & (t <= T); return np.where(ins, np.sin(np.pi*t/T)**4*np.sin(2*np.pi*fc*t), 0.)


def conv(h, dt, fc, window=hann):
    nb = int(np.ceil(5/fc/dt))+1; return fftconvolve(h, window(np.arange(nb)*dt, fc))[:len(h)]


def env_peak(y): return float(abs(padded_analytic(y)).max())


def stage_analyze():
    setup = json.loads((OUT/'setup.json').read_text()); dt = setup['dt_s']; n = setup['steps']+1; t = np.arange(n)*dt
    R = {(m, mode): {} for m in MESHES for mode in ('S0', 'A0')}; res = dict(setup=setup, runs={})
    for p in sorted(OUT.glob('*.json')):
        if p.name != 'setup.json':
            d = json.loads(p.read_text()); res['runs'][d['tag']] = {k: d[k] for k in ('dofs', 'steps', 'dt_s', 'wall_s', 'peak_rss_bytes',
                                                                                    'process_lifetime_peak_bytes', 'peak_cupy_pool_bytes', 'peak_device_used_bytes')}
    sig = {}
    for m in MESHES:
        for mode in ('S0', 'A0'):
            rf, kf, _ = load(OUT/f'{m}-R0-{mode}.npz'); rr, kr, _ = load(OUT/f'{m}-R{RIGHT_REF:g}-{mode}.npz')
            for x in OBS:
                for ch in ('S0', 'A0'):
                    sig[m, mode, x, ch] = (channel(rr, kr, x, ch), channel(rf, kf, x, ch)-channel(rr, kr, x, ch))   # (incident, reflected)
    # (1) energy balance
    rows = []; trunc = t < 500e-6
    for m in MESHES:
        for mode in ('S0', 'A0'):
            other = 'A0' if mode == 'S0' else 'S0'
            for x in OBS:
                inc, ref = sig[m, mode, x, mode]
                for fc in FREQS:
                    ib, rb = conv(inc, dt, fc), conv(ref, dt, fc); ob = conv(sig[m, mode, x, other][1], dt, fc)
                    e = float(np.sum(rb**2)/np.sum(ib**2)); e5 = float(np.sum(rb[trunc]**2)/np.sum(ib[trunc]**2))
                    eb = float(np.sum(band_limit(t, rb, fc)**2)/np.sum(band_limit(t, ib, fc)**2))
                    F = np.fft.rfft(np.r_[rb, np.zeros(n)]); G = np.fft.rfft(np.r_[ib, np.zeros(n)]); k = int(round(fc*2*n*dt))
                    rows.append(dict(mesh=m, mode=mode, x_mm=x*1e3, frequency_hz=fc, energy_ratio=e, energy_ratio_500us=e5, energy_ratio_band_limited_diagnostic=eb,
                                     abs_R_at_fc=float(abs(F[k])/abs(G[k])), other_mode_over_reflected=float(np.sqrt(np.sum(ob**2)/np.sum(rb**2))),
                                     passed=abs(e-1) < ENERGY_PASS))
    res['energy'] = rows
    # reference-layer residual: (R1.08 - R2.16) / incident, Q5-2.5-f2
    lay = []
    for mode in ('S0', 'A0'):
        r1, k1, _ = load(OUT/f'Q5-2.5-f2-R{RIGHT_REF:g}-{mode}.npz'); r2, k2, _ = load(OUT/f'Q5-2.5-f2-R{RIGHT_CHECK:g}-{mode}.npz')
        for x in (.35, .45):
            for fc in FREQS:
                a, b = conv(channel(r1, k1, x, mode), dt, fc), conv(channel(r2, k2, x, mode), dt, fc)
                fr, _, _ = load(OUT/f'Q5-2.5-f2-R0-{mode}.npz'); refl = conv(channel(fr, k1, x, mode), dt, fc)-a
                lay.append(dict(mode=mode, x_mm=x*1e3, frequency_hz=fc, layer_residual_over_incident=env_peak(a-b)/env_peak(b),
                                band_limited_residual_over_incident=float(abs(band_limit(t, a-b, fc)).max()/abs(band_limit(t, b, fc)).max()),
                                energy_ratio_error_bound=float(2*np.linalg.norm(a-b)/np.linalg.norm(refl))))
    res['reference_layer'] = lay
    # (2) reflected packet, mesh comparisons (Phase 2, Hann)
    cmp_rows = []
    for c, f, label, _ in PAIRS:
        for mode in ('S0', 'A0'):
            for x in OBS:
                for fc in FREQS:
                    end = ((L-XS)+(L-x))/analytical_group_velocity(int(fc), mode)+7/fc
                    r = compare(t, conv(sig[c, mode, x, mode][1], dt, fc), conv(sig[f, mode, x, mode][1], dt, fc), fc, end)
                    cmp_rows.append(dict(comparison=label, mode=mode, x_mm=x*1e3, **r))
    res['reflected_mesh_comparison'] = cmp_rows
    # (3) causality of the reflected signal (sin^4 reference burst)
    caus = []
    for c, f, label, href in PAIRS:
        if not href: continue
        for mode in ('S0', 'A0'):
            for x in OBS:
                tP = ((L-XS)+(L-x))/C_L
                for fc in FREQS:
                    v = {}
                    for m in (c, f):
                        y = conv(sig[m, mode, x, mode][1], dt, fc, sin4); v[m] = float(abs(y[t < tP]).max()/abs(y).max())
                    caus.append(dict(comparison=label, mode=mode, x_mm=x*1e3, frequency_hz=fc, t_bulkP_s=tP, coarse=v[c], fine=v[f],
                                     below_limit=max(v.values()) < CAUSAL_LIMIT, finer_smaller=v[f] < v[c]))
    res['reflected_causality_sin4'] = caus
    # (4) backward wave at x = 200 mm: notch - intact, Phase 3 runs ('phase3') and same-mesh intact ('same_mesh')
    ph3 = json.loads((PH3/'runs.json').read_text()); dt3 = ph3['dt_s']
    for version in ('phase3', 'same_mesh'):
        B = {}
        for m in ('Q5-2.5-f2', 'Q5-2.0-f2', 'Q4-2.0-f2', 'Q5-2.0-f1'):
            for mode in ('S0', 'A0'):
                rn, kn, _ = load(PH3/f'impulse-{m}-notch-{mode}.npz')
                ip = OUT/f'intact-on-notch-mesh-{m}-{mode}.npz'
                ri, ki, _ = load(ip if version == 'same_mesh' and ip.exists() else PH3/f'impulse-{m}-intact-{mode}.npz')
                for ch in ('S0', 'A0'): B[m, mode, ch] = (channel(ri, ki, .2, mode), channel(rn, kn, .2, ch)-channel(ri, ki, .2, ch))
        n3 = len(B['Q5-2.0-f2', 'S0', 'S0'][0]); t3 = np.arange(n3)*dt3; bw = []; bc = []; conv_rows = []
        for c, f, label, href in [p for p in PAIRS if 'f1, production' not in p[2]]:
            for mode in ('S0', 'A0'):
                for ch in ('S0', 'A0'):
                    for fc in FREQS:
                        end = (.265-XS)/analytical_group_velocity(int(fc), mode)+(.265-.2)/min(analytical_group_velocity(int(fc), 'S0'), analytical_group_velocity(int(fc), 'A0'))+7/fc
                        r = compare(t3, conv(B[c, mode, ch][1], dt3, fc), conv(B[f, mode, ch][1], dt3, fc), fc, end)
                        bw.append(dict(comparison=label, incident=mode, channel=ch, **r))
                        if href:
                            tP = ((.235-XS)+(.235-.2))/C_L; v = {}
                            for m in (c, f):
                                y = conv(B[m, mode, ch][1], dt3, fc, sin4); v[m] = float(abs(y[t3 < tP]).max()/abs(y).max())
                            bc.append(dict(comparison=label, incident=mode, channel=ch, frequency_hz=fc, t_bulkP_s=tP, coarse=v[c], fine=v[f],
                                           below_limit=max(v.values()) < CAUSAL_LIMIT, finer_smaller=v[f] < v[c]))
        for m in ('Q5-2.0-f2', 'Q5-2.5-f2'):
            for mode in ('S0', 'A0'):
                for fc in FREQS:
                    inc = env_peak(conv(B[m, mode, mode][0], dt3, fc))
                    conv_rows.append(dict(mesh=m, incident=mode, frequency_hz=fc, **{f'{ch}_backward_over_incident': env_peak(conv(B[m, mode, ch][1], dt3, fc))/inc for ch in ('S0', 'A0')}))
        res[f'backward_mesh_comparison_{version}'] = bw; res[f'backward_causality_sin4_{version}'] = bc; res[f'backward_amplitudes_{version}'] = conv_rows
    # size of the Phase 3 intact/notch mesh mismatch: (Phase 3 intact - same-mesh intact) relative to the defect-induced signal
    mm = []
    for m in ('Q5-2.0-f2', 'Q4-2.0-f2', 'Q5-2.0-f1'):
        for mode in ('S0', 'A0'):
            ip = OUT/f'intact-on-notch-mesh-{m}-{mode}.npz'
            if not ip.exists(): continue
            ri, ki, _ = load(ip); ro, ko, _ = load(PH3/f'impulse-{m}-intact-{mode}.npz'); rn, kn, _ = load(PH3/f'impulse-{m}-notch-{mode}.npz')
            for x in (.2, .3, .35):
                for fc in FREQS:
                    dif = conv(channel(ro, ko, x, mode)-channel(ri, ki, x, mode), dt3, fc); dsig = conv(channel(rn, kn, x, mode)-channel(ri, ki, x, mode), dt3, fc)
                    mm.append(dict(mesh=m, mode=mode, x_mm=x*1e3, frequency_hz=fc, mismatch_over_defect_signal=env_peak(dif)/env_peak(dsig)))
    res['phase3_intact_mesh_mismatch'] = mm
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'results.json').write_text(json.dumps(res, indent=1, default=float)); print('WRITTEN')


if __name__ == '__main__':
    {'run': stage_run, 'intact': stage_intact, 'analyze': stage_analyze}[sys.argv[1]]()
