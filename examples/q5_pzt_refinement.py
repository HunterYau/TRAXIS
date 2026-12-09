"""Validation step (a): PZT refinement on a small 3-D Q5 slab with an absorbing frame.

Stages (python -m examples.q5_pzt_refinement <stage> <out_dir>):
  frame    2-D plane-strain proxy for the frame's reflection (same width and eta profile as the
           3-D frame, vs a 0.72 m reference layer), S0/A0, 50-300 kHz.
  run      one discrete-impulse (1 V at step 0) run per PZT model; actuator voltage-driven,
           receiver open circuit; common dt for all models; global central difference.
  analyze  five-cycle Hann bursts by exact discrete convolution; launched S0/A0 on a ring and
           receiver voltage vs the Q5 PZT reference.
"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT/'docs/research-results/q5-pzt-refinement'
LIMIT_S, LIMIT_B = 600., 6e9
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3)

# Slab: 170 x 170 mm, Q5, h = 2.5 mm, 2 elements through 3.175 mm. Interior |x-xc|,|y-yc| <= 35 mm,
# absorbing frame 50 mm wide (eta = eta_max s^3, eta_max = 9*5400*4/W as in Phase 3).
SIDE, H, W_FRAME, INTERIOR = .17, .0025, .05, .035
XC = YC = .085; RX = (.105, .085)                  # actuator centre, receiver centre (20 mm)
RING_R, RING_DEG = .012, (90, 135, 180, 225, 270)  # launched-wave ring, away from the receiver
T_REC = 90e-6
MODELS = {  # name: (kind, kwargs)
    'P1-coarse': ('p1', dict(sectors=24, rings=2, layers=2)),
    'P1-fine': ('p1', dict(sectors=48, rings=4, layers=4)),
    'Q5': ('q5', dict(order=5, side_cells=1, radial_cells=1, layers=1)),
}


def material():
    from traxis.piezoelectric import PiezoMaterial, read_profile
    return PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))


def layout():
    from traxis.config import Plate
    from traxis.gpu_tensor import make_layout
    n = int(round(SIDE/H))
    return make_layout(Plate(SIDE, SIDE, .003175), (n, n, 2), 5, max_device_mib=6000, max_host_mib=3000)


def eta_host(lay):
    p = np.asarray(lay.points()); emax = 9*5400*4/W_FRAME
    d = np.maximum(abs(p[:, 0]-XC), abs(p[:, 1]-YC)); s = np.clip((d-INTERIOR)/W_FRAME, 0, 1)
    return np.tile(emax*s**3, 3)


def bodies(lay, name, pm):
    from traxis.pzt_body import attach_disk
    from traxis.pzt_receiver import DiskGeometry
    from traxis.pzt_slab import attach_spectral_disk
    kind, kw = MODELS[name]
    ga = DiskGeometry((XC, YC), .0035, .0002, 'top', 1); gr = DiskGeometry(RX, .0035, .0002, 'top', 1)
    f = attach_disk if kind == 'p1' else attach_spectral_disk
    kw = {**kw, 'max_workspace_mib': 2048 if kind == 'p1' else 3072}
    a = f(lay, pm, ga, electrical='voltage', **kw)
    r = f(lay, pm, gr, electrical='open', first_dof=a.next_dof, **kw)
    return a, r


def coupled(lay, name, pm):
    from traxis.config import Material
    from traxis.gpu_pzt_body import couple_gpu_bodies
    from traxis.gpu_tensor import build_gpu_tensor
    a, r = bodies(lay, name, pm)
    return a, r, couple_gpu_bodies(build_gpu_tensor(lay, Material()), [a, r], max_workspace_mib=4000)


def probes(lay):
    from traxis.pzt_slab import probe_weights
    pts = [(XC+RING_R*np.cos(np.radians(d)), YC+RING_R*np.sin(np.radians(d)), z)
           for z in (.003175, 0.) for d in RING_DEG]
    return probe_weights(lay, pts)


def stage_frame(out):
    """2-D proxy: absorbing layer of width W_FRAME vs 0.72 m reference, Q5 2.5 mm strip."""
    from examples import q5_phase3_strip as s3
    from examples.q5_phase3_analyze import channel
    from scipy.signal import fftconvolve
    from traxis.mesh_pass_metrics import band_limit
    from traxis.mesh_pass_metrics import padded_analytic
    from traxis.plane_strain_sem import run
    dt = 11.5e-9; n = int(round(400e-6/dt)); imp = np.zeros(n); imp[0] = 1.; rec = {}
    for layer in (W_FRAME, .72):
        s = s3.strip_for('Q5-2.5-f2', 'intact', layer); keys, dofs = s3.channels(s)
        for mode in ('S0', 'A0'):
            print(f'ESTIMATE frame proxy layer={layer} {mode}: dofs={s.dofs}, steps={n}, ~{n*s.info["nnz"]*1.8e-10:.0f} s', flush=True)
            r, _ = run(s, s3.load_for(s, mode), imp, dt, dofs); rec[layer, mode] = (r, keys)
    t = np.arange(n)*dt; rows = []
    for mode in ('S0', 'A0'):
        for x in (.45, .35):
            hs = channel(*rec[W_FRAME, mode], x, mode); hr = channel(*rec[.72, mode], x, mode)
            for fc in FREQS:
                b = s3.burst(t, fc); ys = fftconvolve(hs, b)[:n]; yr = fftconvolve(hr, b)[:n]
                inc = abs(padded_analytic(band_limit(t, yr, fc))).max(); dif = abs(padded_analytic(band_limit(t, ys-yr, fc))).max()
                rows.append(dict(mode=mode, x_mm=x*1e3, frequency_hz=fc, reflection_relative=float(dif/inc)))
    (out/'frame_proxy.json').write_text(json.dumps(rows, indent=1))
    for r in rows: print(r)


def stage_run(out):
    import cupy as cp
    import psutil
    from traxis.pzt_slab import SlabRun
    pm = material(); lay = layout(); eta = eta_host(lay); pr = probes(lay); meta = dict(models={})
    nd = lay.screen['vector_dofs']; print(f'host vector DOFs {nd:,}', flush=True)
    # Stable steps first (Q5 is the binding one); common dt = 0.95 x the smallest.
    limits = {}
    for name in MODELS:
        a, r, sysm = coupled(lay, name, pm); limits[name] = sysm.stable_dt_s
        meta['models'][name] = dict(actuator=a.report, receiver=r.report, stable_dt_s=sysm.stable_dt_s,
                                    patch_sizes=[len(p.indices) for p in sysm.body_patches])
        print(name, 'stable dt', sysm.stable_dt_s, 'patches', meta['models'][name]['patch_sizes'], flush=True)
        del a, r, sysm; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    dt = .95*min(limits.values()); steps = int(round(T_REC/dt)); meta.update(dt_s=dt, steps=steps, host_vector_dofs=nd)
    print('COMMON DT', dt, 'steps', steps, flush=True)
    for name in MODELS:
        path = out/f'{name}.npz'
        if path.exists(): print('SKIP', name); continue
        a, r, sysm = coupled(lay, name, pm)
        dense = sum(3*len(p.indices)**2*8 for p in sysm.body_patches)
        est = steps*(nd*1.25e-9+dense/350e9+2.5e-4)
        mem = cp.get_default_memory_pool().used_bytes()+12*nd*8+steps*40*8
        print(f'ESTIMATE {name}: steps={steps}, ~{est:.0f} s, device ~{mem/1e9:.2f} GB, host RSS '
              f'{psutil.Process().memory_info().rss/1e9:.2f} GB', flush=True)
        if est > LIMIT_S or mem > LIMIT_B: raise RuntimeError(f'{name} exceeds the small-test limits')
        imp = np.zeros(steps); imp[0] = 1.
        t0 = time.perf_counter(); res = SlabRun(sysm, eta, dt, actuator=a, receivers=[r], probes=pr).run(imp, steps)
        wall = time.perf_counter()-t0
        np.savez(path, disp=res.disp, volt=res.volt, dt=dt)
        meta['models'][name].update(wall_s=wall, device_peak_bytes=int(cp.get_default_memory_pool().total_bytes()))
        print('DONE', name, f'{wall:.0f} s', flush=True)
        del a, r, sysm, res; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        (out/'run_meta.json').write_text(json.dumps(meta, indent=1, default=str))


def channels(rec):
    """Ring average: S0 = (u_r top + u_r bot)/2, A0 = (u_z top + u_z bot)/2; plus per-angle values."""
    d = rec['disp']; k = len(RING_DEG); th = np.radians(RING_DEG)
    ur = d[:, 0]*np.tile(np.cos(th), 2)+d[:, 1]*np.tile(np.sin(th), 2)
    s0 = (ur[:, :k]+ur[:, k:])/2; a0 = (d[:, 2, :k]+d[:, 2, k:])/2
    return {'S0 launched (u_r)': s0, 'A0 launched (u_z)': a0, 'receiver voltage': rec['volt'][:, :1]}


def stage_analyze(out):
    from scipy.signal import fftconvolve
    from examples.q5_phase3_strip import burst
    from traxis.mesh_pass_metrics import band_limit, padded_analytic, windowed_errors
    recs = {m: np.load(out/f'{m}.npz') for m in MODELS}; dt = float(recs['Q5']['dt'])
    ch = {m: channels(r) for m, r in recs.items()}; n = len(recs['Q5']['volt']); rows = []; checks = {}
    t0 = np.arange(n)*dt; fr = np.fft.rfftfreq(16*n, dt); band = (fr > 200e3) & (fr < 400e3)
    for m in MODELS:
        for q, y in ch[m].items():
            # Diagnostics on the 30-450 kHz content (the raw impulse response also holds undamped MHz body modes).
            yb = np.column_stack([band_limit(t0, y[:, j], 240e3, band=(30/240, 450/240)) for j in range(y.shape[1])])
            h = yb.mean(axis=1); tail = np.sum(h[int(.9*n):]**2)/np.sum(h**2)
            spread = float(abs(yb-h[:, None]).max()/abs(h).max())
            H = abs(np.fft.rfft(y.mean(axis=1), 16*n))
            checks[f'{m} | {q}'] = dict(band_tail_energy_last_10pct=float(tail), band_ring_axisymmetry_spread=spread,
                                        peak_200_400kHz_hz=float(fr[band][np.argmax(H[band])]))
    for fc in FREQS:
        N = n+int(np.ceil(5/fc/dt)); t = np.arange(N)*dt; b = burst(t, fc)
        for q in ch['Q5']:
            ref = fftconvolve(ch['Q5'][q].mean(axis=1), b)[:N]; aref = padded_analytic(band_limit(t, ref, fc)); ip = np.argmax(abs(aref))
            Href = np.sum(ch['Q5'][q].mean(axis=1)*np.exp(-2j*np.pi*fc*np.arange(n)*dt))
            for m in MODELS:
                h = ch[m][q].mean(axis=1); y = fftconvolve(h, b)[:N]; a = padded_analytic(band_limit(t, y, fc))
                Hm = np.sum(h*np.exp(-2j*np.pi*fc*np.arange(n)*dt))
                w = windowed_errors(t, y, ref, t[-1], fc)
                rows.append(dict(frequency_hz=fc, quantity=q, model=m,
                                 transfer_amplitude_rel=float(abs(Hm)/abs(Href)-1), transfer_phase_deg=float(np.degrees(np.angle(Hm/Href))),
                                 burst_peak_amplitude_rel=float(abs(a).max()/abs(aref).max()-1),
                                 burst_phase_at_ref_peak_deg=float(np.degrees(np.angle(a[ip]/aref[ip]))),
                                 burst_envelope_err=w['envelope_relative'], burst_phase_err_periods=w['phase_periods'],
                                 abs_transfer=float(abs(Hm))))
    DOCS.mkdir(parents=True, exist_ok=True)
    meta = json.loads((out/'run_meta.json').read_text())
    frame = json.loads((out/'frame_proxy.json').read_text()) if (out/'frame_proxy.json').exists() else None
    (DOCS/'results.json').write_text(json.dumps(dict(rows=rows, checks=checks, run_meta=meta, frame_proxy=frame), indent=1, default=str))
    for r in rows:
        if r['model'] != 'Q5':
            print(f"{r['frequency_hz']/1e3:5.0f} {r['quantity']:20s} {r['model']:10s} |H| {100*r['transfer_amplitude_rel']:+7.2f}% "
                  f"ph {r['transfer_phase_deg']:+7.2f} deg | burst amp {100*r['burst_peak_amplitude_rel']:+7.2f}% "
                  f"ph {r['burst_phase_at_ref_peak_deg']:+7.2f} deg env {100*r['burst_envelope_err']:6.2f}% phase {100*r['burst_phase_err_periods']:5.2f}%")
    for k, v in checks.items(): print(k, v)
    figure(ch, dt)


def figure(ch, dt):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    n = len(ch['Q5']['receiver voltage']); f = np.fft.rfftfreq(8*n, dt); sel = (f > 30e3) & (f < 450e3)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    colors = {'P1-coarse': '#c2410c', 'P1-fine': '#2563eb', 'Q5': '#111827'}
    for i, q in enumerate(ch['Q5']):
        for m in ch:
            H = np.fft.rfft(ch[m][q].mean(axis=1), 8*n)
            ax[i].plot(f[sel]/1e3, abs(H[sel]), color=colors[m], lw=1.5, label=m)
        ax[i].set_title(q, fontsize=10); ax[i].set_xlabel('frequency (kHz)'); ax[i].set_yscale('log')
        ax[i].grid(alpha=.25, lw=.5)
    ax[0].set_ylabel('|transfer| per 1 V-step impulse'); ax[0].legend(frameon=False, fontsize=8)
    fig.savefig(DOCS/'pzt_refinement_transfer.png', dpi=130)


if __name__ == '__main__':
    stage, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    {'frame': stage_frame, 'run': stage_run, 'analyze': stage_analyze}[stage](out)
