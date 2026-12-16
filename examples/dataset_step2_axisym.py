"""Dataset method step 2b: round-recess harmonic model -- check (a) (healthy dispersion) and the shared helpers.
Protocol: docs/dataset-step2-protocol.md (committed before any run).

python -m examples.dataset_step2_axisym dispersion        # run + analyse check (a)
"""
import json
import math
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import fftconvolve
from scipy.special import h2vp, hankel2

from examples.dataset_2d_proof_v2 import band_weight
from examples.q5_phase3_strip import burst
from traxis import axisym_harmonic as ax
from traxis.mesh_pass_metrics import ARRIVAL_PASS_PERIODS, band_limit, e1_arrival
from traxis.modal_arrival import padded_analytic
from traxis.packet_arrival import arrival_row

T_PLATE = 3.175e-3
OUT = Path('outputs/dataset-step2'); DOCS = Path('docs/research-results/dataset-step2')
GUARD_S = 50e-6


def band(y, dt):
    """v3 rule: the dataset band W on the FULL record (zero-phase, zero-padded to next_fast_len(4 n)), along axis 0."""
    y = np.asarray(y, float); n = y.shape[0]; N = next_fast_len(4*n)
    Wf = band_weight(np.arange(N//2+1)/(N*dt)).reshape((-1,)+(1,)*(y.ndim-1))
    return irfft(Wf*rfft(y, n=N, axis=0), n=N, axis=0)[:n]


V4 = (20e3, 30e3, 440e3, 470e3)     # amendment 4: dataset band v4


def band_weight_v4(f):
    """Dataset band v4 (amendment 4): 0 below 20 kHz, cosine 20-30 kHz, 1 on 30-440 kHz, cosine to 0 at 470 kHz."""
    lo0, lo1, hi0, hi1 = V4; f = np.abs(np.asarray(f, float)); w = np.zeros_like(f)
    w[(f >= lo1) & (f <= hi0)] = 1.
    m = (f > lo0) & (f < lo1); w[m] = .5*(1-np.cos(np.pi*(f[m]-lo0)/(lo1-lo0)))
    m = (f > hi0) & (f < hi1); w[m] = .5*(1+np.cos(np.pi*(f[m]-hi0)/(hi1-hi0)))
    return w


def band_v4(y, dt):
    """v3 rule with the v4 band: W4 on the FULL record (zero-phase, zero-padded to next_fast_len(4 n)), along axis 0."""
    y = np.asarray(y, float); n = y.shape[0]; N = next_fast_len(4*n)
    Wf = band_weight_v4(np.arange(N//2+1)/(N*dt)).reshape((-1,)+(1,)*(y.ndim-1))
    return irfft(Wf*rfft(y, n=N, axis=0), n=N, axis=0)[:n]


def bursts(h, dt, freqs):
    t = np.arange(len(h))*dt; return {fc: fftconvolve(h, burst(t, fc))[:len(h)] for fc in freqs}


def ram_guard(need_bytes):
    import psutil
    free = psutil.virtual_memory().available
    if free-1.5e9 < need_bytes: raise MemoryError(f'RAM guard: need {need_bytes/1e9:.2f} GB + 1.5 GB, have {free/1e9:.2f} GB')
    return free


def jdump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o) if isinstance(o, np.floating) else str(o)))


# ---------------------------------------------------------------------------------------------------- check (a)
A_ORDERS = (0, 1, 5, 20); A_FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 300e3)
A_RS, A_R1, A_R2, A_LAYER = .36, .40, .55, .60; A_REC = 400e-6; A_W = .002


@lru_cache(maxsize=None)
def k_lamb(f, mode):
    from traxis.dispersion import wavenumber_rad_m
    return wavenumber_rad_m(float(f), T_PLATE, mode)


def c_T():
    lam, mu = ax.lame(); return math.sqrt(mu/ax.RHO)


def k_mode(f, mode):
    return 2*math.pi*f/c_T() if mode == 'SH0' else k_lamb(round(float(f), 6), mode)


def a_mesh():
    re = ax.segment_edges([0, A_RS, A_R1, A_R2, A_LAYER, A_LAYER+.54], 1.5e-3)
    return ax.build(re, [0, T_PLATE/2, T_PLATE], layer_start=A_LAYER)


def ring_loads(mesh, system, n, rs, width):
    """(reduced dofs, 3) loads: S0 gradient, A0 vertical, SH0 curl ring forces on the top and bottom surface nodes."""
    P = mesh.points; r = P[:, 0]; surf = (abs(P[:, 1]) < 1e-12) | (abs(P[:, 1]-T_PLATE) < 1e-12)
    phi = np.exp(-((r-rs)/width)**2)*surf; dphi = -2*(r-rs)/width**2*phi; w = ax.nodal_weights(mesh); inv_r = np.where(r > 0, 1/np.maximum(r, 1e-30), 0)
    F = np.zeros((3*mesh.nodes, 3))
    F[0::3, 0] = w*dphi; F[1::3, 0] = -n*w*phi*inv_r                                    # S0: grad(phi cos n th)
    F[2::3, 1] = w*phi                                                                  # A0
    F[0::3, 2] = -n*w*phi*inv_r; F[1::3, 2] = w*dphi                                    # SH0: z x grad(phi sin n th)
    return system.reduce_load(F)


def receivers_dofs(mesh, system, radii):
    out = {}
    for rr in radii:
        for side, z in (('top', T_PLATE), ('bottom', 0.)):
            j = int(np.flatnonzero((abs(mesh.points[:, 0]-rr) < 1e-12) & (abs(mesh.points[:, 1]-z) < 1e-12))[0])
            for c, name in enumerate('rtz'): out[(rr, side, name)] = int(system.red[3*j+c])
    return out


def run_dispersion():
    OUT.mkdir(parents=True, exist_ok=True); mesh = a_mesh(); res = dict(mesh=mesh.info, runs={})
    s01 = [ax.stable_dt(mesh.system(n, defect=False))[0] for n in (0, 1)]; dt = .9*min(s01); res['dt_s'] = dt; res['stable_dt_n0_n1_s'] = s01
    steps = math.ceil(A_REC/dt); print(f'check (a): {mesh.info["dofs_full"]:,} DOFs, dt {dt*1e9:.3f} ns, {steps} steps', flush=True)
    for n in A_ORDERS:
        path = OUT/f'a_n{n}.npz'
        if path.exists(): print('skip', path); continue
        t0 = time.perf_counter(); rc = ax.clamp_radius(mesh, n, dt); s = mesh.system(n, defect=False, clamp_r=rc)
        F = ring_loads(mesh, s, n, A_RS, A_W); rd = receivers_dofs(mesh, s, (A_R1, A_R2)); keys = list(rd)
        idx = [max(v, 0) for v in rd.values()]
        ram_guard(s.K.nnz*30+s.dofs*200)
        imp = np.zeros(steps); imp[0] = 1.; rec, meta = ax.run(s, F, imp, dt, idx)
        for q, v in enumerate(rd.values()):
            if v < 0: rec[:, q] = 0.
        meta.update(clamp_r_m=rc, total_s=time.perf_counter()-t0); res['runs'][n] = meta
        np.savez(path, rec=rec, dt=dt, keys=np.array([f'{a}|{b}|{c}' for a, b, c in keys]))
        print(f'  n={n}: clamp {rc*1e3:.3f} mm, {meta["wall_s"]:.1f} s ({meta["s_per_step"]*1e3:.3f} ms/step), total {meta["total_s"]:.1f} s', flush=True)
    jdump(DOCS/'check_a_runs.json', res)


def propagate(y1, dt, f_c, mode, n, r1, r2):
    """Advance the (band-limited) r1 record to r2 with the exact outgoing-wave ratio Z(k r2)/Z(k r1) per frequency,
    Z = H_n^(2)' (S0, SH0 channels) or H_n^(2) (A0 channel); zero-padded, W band."""
    N = next_fast_len(4*len(y1)); f = rfftfreq(N, dt); Y = rfft(y1, N); Wf = band_weight(f); out = np.zeros_like(Y)
    for i in np.flatnonzero((Wf > 0) & (f >= .55*f_c) & (f <= min(1.45*f_c, 475e3))):           # Phase 3 propagation band
        k = k_mode(f[i], mode); Z = (lambda x: h2vp(n, x)) if mode in ('S0', 'SH0') else (lambda x: hankel2(n, x))
        out[i] = Y[i]*Z(k*r2)/Z(k*r1)
    return irfft(out, N)[:len(y1)]


def analyse_dispersion():
    import csv
    res = json.loads((DOCS/'check_a_runs.json').read_text()); dt = res['dt_s']; rows = []
    chan = dict(S0=('r', 0), A0=('z', 1), SH0=('t', 2))
    for n in A_ORDERS:
        d = np.load(OUT/f'a_n{n}.npz'); rec = d['rec']; keys = [tuple(k.split('|')) for k in d['keys']]
        def sig(r, comp, src): return .5*(rec[:, keys.index((str(r), 'top', comp)), src]+rec[:, keys.index((str(r), 'bottom', comp)), src])
        nt = rec.shape[0]; t = np.arange(nt)*dt; cut = t <= t[-1]-GUARD_S
        for mode, (comp, src) in chan.items():
            h1, h2 = sig(A_R1, comp, src), sig(A_R2, comp, src)
            leak_comp = 'z' if mode in ('S0', 'SH0') else 'r'          # the other Lamb family's symmetric-average channel
            for fc in A_FREQS:
                y1 = band(bursts(h1, dt, [fc])[fc], dt); y2 = band(bursts(h2, dt, [fc])[fc], dt)
                yp = propagate(y1, dt, fc, mode, n, A_R1, A_R2); tc = t[cut]
                ar = arrival_row(tc, y2[cut], yp[cut], fc)                                       # packet-matched (rule 1 + 2)
                a, b = band_limit(tc, y2[cut], fc), band_limit(tc, yp[cut], fc)
                AP = e1_arrival(tc, b, fc, prefiltered=True); ph = None
                if AP is not None:
                    i = int(np.argmin(abs(tc-AP['time_s']))); ph = float(np.angle(padded_analytic(a)[i]*np.conj(padded_analytic(b)[i]))/(2*np.pi))
                # transfer r1 -> r2 at fc: phase error -> phase-velocity error; group-delay error -> group-velocity error
                # velocity errors from the time-domain metrics over the r1 -> r2 path (informational): the direct (first) matched
                # packet's arrival difference -> group velocity, the phase delay -> phase velocity
                cg_ref = c_T() if mode == 'SH0' else ref_csv(fc, mode, 'group_speed_m_s'); k = k_mode(fc, mode)
                first = ar['packet_pairs'][0]['difference_periods'] if ar['packet_pairs'] else float('nan')
                cg_err = -first/fc*cg_ref/(A_R2-A_R1); dphi = -2*np.pi*(ph or 0.)
                leak = float(np.linalg.norm(band(bursts(sig(A_R2, leak_comp, src), dt, [fc])[fc], dt))/np.linalg.norm(y2))
                arr = ar['packet_arrival_max_periods']
                rows.append(dict(order=n, mode=mode, frequency_hz=fc, arrival_error_periods=arr, packet_pairs=len(ar['packet_pairs']),
                                 packet_unmatched=len(ar['packet_unmatched']), tallest_peak_difference_periods=ar['tallest_peak_difference_periods'],
                                 phase_delay_periods=ph,
                                 pass_=bool(ar['packet_arrival_pass'] and ph is not None and abs(ph) < ARRIVAL_PASS_PERIODS),
                                 group_velocity_error_rel=cg_err, group_velocity_ref_m_s=cg_ref,
                                 phase_velocity_error_rel=dphi/(k*(A_R2-A_R1)), other_lamb_family_leakage_rel=leak))
    # the exact solver reproduces the reference CSV (k, c_g) at its 50-300 kHz rows
    csvrows = []
    with open('docs/research-results/defect-spatial-accuracy/analytical-reference.csv', newline='') as f:
        for r in csv.DictReader(f):
            fq = float(r['frequency_hz'])
            if 50e3 <= fq <= 300e3:
                csvrows.append(dict(f=fq, mode=r['mode'], k_rel_diff=k_lamb(fq, r['mode'])/float(r['wavenumber_rad_m'])-1))
    out = dict(rows=rows, all_pass=all(r['pass_'] for r in rows), limit_periods=ARRIVAL_PASS_PERIODS,
               worst_arrival_periods=max(abs(r['arrival_error_periods']) for r in rows if r['arrival_error_periods'] is not None),
               arrival_metric='traxis.packet_arrival.arrival_row (packet-matched, rules 1 + 2; tallest-peak reported alongside)',
               worst_phase_periods=max(abs(r['phase_delay_periods']) for r in rows if r['phase_delay_periods'] is not None),
               reference_csv_reproduced=csvrows, max_csv_k_rel_diff=max(abs(r['k_rel_diff']) for r in csvrows), runs=res)
    jdump(DOCS/'check_a.json', out)
    print(f"check (a): all pass {out['all_pass']}, worst arrival {out['worst_arrival_periods']:.4f} T, worst phase {out['worst_phase_periods']:.4f} T, "
          f"CSV k reproduced to {out['max_csv_k_rel_diff']:.1e}")
    for r in rows:
        print(f"  n={r['order']:2d} {r['mode']:3s} {r['frequency_hz']/1e3:3.0f} kHz: arr {r['arrival_error_periods']:+.4f} ph {r['phase_delay_periods']:+.4f} "
              f"[{r['packet_pairs']} pairs, {r['packet_unmatched']} unmatched; tallest {r['tallest_peak_difference_periods']:+.3f}] "
              f"cg {100*r['group_velocity_error_rel']:+.3f}% cp {100*r['phase_velocity_error_rel']:+.4f}% leak {r['other_lamb_family_leakage_rel']:.1e} {'PASS' if r['pass_'] else 'FAIL'}")
    return out


@lru_cache(maxsize=None)
def ref_csv(fc, mode, col):
    import csv
    with open('docs/research-results/defect-spatial-accuracy/analytical-reference.csv', newline='') as f:
        for r in csv.DictReader(f):
            if int(float(r['frequency_hz'])) == int(fc) and r['mode'] == mode: return float(r[col])
    raise KeyError((fc, mode))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'dispersion': run_dispersion(); analyse_dispersion()
    elif cmd == 'dispersion-analyse': analyse_dispersion()
