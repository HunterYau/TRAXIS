"""Diagnosis of the check (b) FAIL of the amendment 6 run (report only; the verdict stays FAIL). New file; nothing existing modified.

python -m examples.dataset_step2b_diag6 exact            # exact Lamb theory on the comparison's real-frequency grid (CD-consistent and true omega)
python -m examples.dataset_step2b_diag6 t1               # each model's incident field vs exact theory, per channel
python -m examples.dataset_step2b_diag6 kr               # k r per failing channel (A0, S0, SH0) and the orders used
python -m examples.dataset_step2b_diag6 orders healthy|defect N [W T]   # extend the A0 round model's orders to N-1 (cached per order)
python -m examples.dataset_step2b_diag6 t2 N             # incident / scattered comparison with orders 0..N-1
python -m examples.dataset_step2b_diag6 t4               # 3D record processing: truncation of the 250 us record (cut at 225 / 237.5 us)
python -m examples.dataset_step2b_diag6 t1b              # test 1 with exact theory at complex frequency (exact_b.npz; the valid reference)
python -m examples.dataset_step2b_diag6 orders_v A1|A2|A3 healthy|defect N [W T]   # orders of a refined round variant (copied cache)
python -m examples.dataset_step2b_diag6 t3 | t3run healthy|defect SCALE | t3cmp SCALE   # frame: diff timing; frame eta x SCALE
python -m examples.dataset_step2b_diag6 t3wide healthy|defect | t3widecmp           # frame: slab widened 39 mm (same frame)
python -m examples.dataset_step2b_diag6 t3thick healthy|defect | t3thickcmp         # frame: 151 mm frame (same interior)
python -m examples.dataset_step2b_diag6 t5               # source projection: per-order Fourier moments of the 3D forces
python -m examples.dataset_step2b_diag6 t6 N | t6conv N | a3cmp                     # scattering ratio; round refinement A0..A3
python -m examples.dataset_step2b_diag6 a4orders healthy|defect n [W T] | a4cmp K   # third level A4 (orders 0..K-1): rate beta
Report: docs/dataset-step2-checkb-diagnosis.md

Comparison metric, processing, windows and judged channels exactly as examples.dataset_step2b_rf.rerun (check (b)).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from examples.dataset_step2_axisym import DOCS, OUT, jdump
from examples.dataset_step2_crosscheck import FREQS, RECEIVERS, WIN_END, XC, XS
from examples.dataset_step2b_accuracy import ACC, base_meta, point_loads
from examples.dataset_step2b_rf import ModelRF, accepted_period, proc_time

DD = ACC/'diag6'; RES = DOCS/'check_b_diag6'
FAIL_SC = [(100e3, 'P2', 'x'), (100e3, 'P4', 'z'), (250e3, 'P1', 'x'), (250e3, 'P1', 'z'), (400e3, 'P1', 'x'), (400e3, 'P1', 'z'), (400e3, 'P4', 'x')]
NAMES = list(RECEIVERS)


def model(pool=None, variant='A0'):
    """Round model (real-frequency, 900 us) on a COPY of the check (b) order cache (outputs/.../acc/diag6/A0_rf900_ext), so
    extra orders never modify the original cache files."""
    import shutil
    m = ModelRF(variant, pool, accepted_period()); src = m.dir; m.dir = DD/f'{variant}_rf900_ext'; m.dir.mkdir(parents=True, exist_ok=True)
    for f in list(src.glob('healthy_n*.npz'))+list(src.glob('defect_n*.npz')):
        if not (m.dir/f.name).exists(): shutil.copy2(f, m.dir/f.name)
    return m


def _exact_one(args):
    w, src, F, rec, centre = args
    from traxis.lamb_exact import Plate
    from examples.dataset_step2_axisym import T_PLATE
    u, d = Plate(68.9e9, .33, 2700., T_PLATE).response(w, src, F, rec, centre)
    return u, dict(orders=d['orders'], n_modes=d['n_modes'], worst_I_radius=d['worst_I_radius'], worst_cross=d['worst_cross'])


def exact(workers=6):
    """Exact theory at the comparison's 405 real bins. 'cd': omega_eff = (2/dt) sin(omega dt / 2) (the CD scheme's own
    dispersion relation in time: both models solve (2 - 2 cos w dt)/dt^2 M in place of w^2 M); 'true': omega itself."""
    from concurrent.futures import ProcessPoolExecutor
    DD.mkdir(parents=True, exist_ok=True); m = ModelRF('A0', None, accepted_period()); dt = m.dt; Pm, Fm = point_loads()
    _, _, probes = base_meta(); rec = np.array([probes[k][1] for k in NAMES]); out = {}
    for kind in ('cd', 'true'):
        path = DD/f'exact_rf_{kind}.npz'
        if path.exists(): out[kind] = np.load(path)['G']; continue
        om = m.syn.omegas if kind == 'true' else 2/dt*np.sin(m.syn.omegas*dt/2); t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_exact_one, [(w, Pm, Fm, rec, (XS, 0.)) for w in om], chunksize=4))
        G = np.array([r[0] for r in res]); d = [r[1] for r in res]
        diag = dict(kind=kind, wall_s=time.perf_counter()-t0, worst_I_radius=max(x['worst_I_radius'] for x in d), max_orders=max(x['orders'] for x in d),
                    max_modes=max(x['n_modes'] for x in d), cross_per_freq=[x['worst_cross'] for x in d], freqs_hz=m.syn.freqs.tolist())
        diag['cross_fail_above_1e8_khz'] = [round(f/1e3, 2) for f, c in zip(m.syn.freqs, diag['cross_per_freq']) if c > 1e-8]
        np.savez(path, G=G); jdump(DD/f'exact_rf_{kind}.json', diag); out[kind] = G
        print(f"exact ({kind}): {diag['wall_s']:.0f} s, max orders {diag['max_orders']}, radius check {diag['worst_I_radius']:.1e}, "
              f"cross > 1e-8 at {len(diag['cross_fail_above_1e8_khz'])} bins (<= {max(diag['cross_fail_above_1e8_khz'], default=0)} kHz)", flush=True)
    return out


def _3d(which):
    dt, nt, _ = base_meta(); z = np.load(OUT/f'b3d_{which}.npz')
    return np.transpose(z['disp'], (0, 2, 1)).reshape(len(z['disp']), -1)[:nt]


def compare_sets(test, ref, judge_on, dt, nt, label, only=None):
    """rows per (fc, receiver, comp) judged on `judge_on` energy (>= 1 % of the receiver's largest), as rerun()."""
    from traxis.mesh_pass_metrics import compare
    t = np.arange(nt)*dt+dt; keep = t <= WIN_END; rows = []
    for fc in FREQS:
        en = np.linalg.norm(judge_on[fc][keep], axis=0).reshape(4, 3)
        for q, name in enumerate(NAMES):
            for c, comp in enumerate('xyz'):
                j = 3*q+c
                if en[q, c] == 0 or en[q, c] < .01*en[q].max(): continue
                if only and (fc, name, comp) not in only: continue
                r = compare(t, test[fc][:, j], ref[fc][:, j], fc, WIN_END, arrival=False)
                # relative max |difference| in the window (signed-shape check) and best time shift (in dt) minimising it
                a, b = test[fc][keep, j], ref[fc][keep, j]
                rows.append(dict(frequency_hz=fc, receiver=name, component=comp, envelope_relative=r['envelope_relative'], phase_periods=r['phase_periods'],
                                 maxdiff_rel=float(abs(a-b).max()/abs(b).max()), amp_ratio=float(abs(a).max()/abs(b).max())))
    out = dict(label=label, rows=rows, worst_envelope=max((r['envelope_relative'] for r in rows), default=None),
               worst_phase=max((r['phase_periods'] for r in rows), default=None))
    print(f"  {label}: worst envelope {100*out['worst_envelope']:.4f} %, phase {out['worst_phase']:.5f} ({len(rows)} channels)", flush=True); return out


def t1():
    """Each model's incident field vs exact theory (CD-consistent), judged on the exact field; plus the 21-order round sum
    the check (b) comparison used and the full incident-rule sum (32 orders)."""
    dt, nt, _ = base_meta(); E = exact(); m = model()
    ex = {k: {fc: m.processed(E[k], fc) for fc in FREQS} for k in E}
    x3 = _3d('healthy'); P3 = {fc: proc_time(x3, dt, fc) for fc in FREQS}
    R21 = {fc: m.processed(sum(m.order(n, 'healthy') for n in range(21)), fc) for fc in FREQS}
    R32 = {fc: m.processed(sum(m.order(n, 'healthy') for n in range(32)), fc) for fc in FREQS}
    res = {}
    for lab, a in (('3D healthy vs exact(cd)', P3), ('round A0, 21 orders (used in check b) vs exact(cd)', R21), ('round A0, 32 orders vs exact(cd)', R32),
                   ('exact(true) vs exact(cd)', ex['true']), ('3D healthy vs round A0 32 orders', None)):
        ref = ex['cd'] if a is not None else R32; a = a if a is not None else P3
        res[lab] = compare_sets(a, ref, ex['cd'], dt, nt, lab)
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'t1_incident_vs_exact.json', res); return res


def kr():
    """k r for the failing channels: r = the larger of the source's outer radius and the receiver's distance from the round
    model's axis (recess centre); k at the channel frequency and at the band top (470 kHz)."""
    from traxis.config import Material
    from traxis.dispersion import wavenumber_rad_m
    from examples.dataset_step2_axisym import T_PLATE
    _, _, probes = base_meta(); mat = Material(); ct = mat.bulk_speeds_m_s[1]; rs = abs(XS-XC)+.004; rows = []
    used = json.loads((ACC/'A0_rf900'/'rule_scattered.json').read_text())['orders_run']; inc = json.loads((ACC/'A0_rf900'/'rule_healthy.json').read_text())
    for fc, name, comp in FAIL_SC:
        rr = math.hypot(probes[name][1][0]-XC, probes[name][1][1]); r = max(rs, rr); row = dict(frequency_hz=fc, receiver=name, component=comp, r_source_m=rs, r_receiver_m=rr, r_m=r)
        for f, tag in ((fc, 'fc'), (min(fc*1.4, 470e3), 'band_top')):
            row[f'k_r_{tag}'] = dict(A0=wavenumber_rad_m(f, T_PLATE, 'A0', mat)*r, S0=wavenumber_rad_m(f, T_PLATE, 'S0', mat)*r, SH0=2*math.pi*f/ct*r, f_hz=f)
        rows.append(row)
    out = dict(rows=rows, orders_used_in_check_b=used, incident_rule=dict(N=inc['N'], orders_run=inc['orders_run']))
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'kr.json', out)
    for r in rows: print(f"{r['frequency_hz']/1e3:.0f} kHz {r['receiver']}{r['component']}: r {r['r_m']*1e3:.1f} mm, k r at fc A0 {r['k_r_fc']['A0']:.1f} S0 {r['k_r_fc']['S0']:.1f} SH0 {r['k_r_fc']['SH0']:.1f}; at {r['k_r_band_top']['f_hz']/1e3:.0f} kHz A0 {r['k_r_band_top']['A0']:.1f}")
    print('orders used in check (b):', used, '; incident rule:', out['incident_rule']); return out


def orders(which, N, argv, variant='A0'):
    from examples.dataset_step2b_rf import pool_from
    pool = pool_from(argv, 10, 1); m = model(pool, variant)
    for n in range(N): m.order(n, which)
    pool.close()


def t2(N):
    """Incident and scattered comparisons (3D vs round A0) with orders 0..N-1, same judging as rerun(); also 21 orders."""
    dt, nt, _ = base_meta(); m = model(); h3, d3 = _3d('healthy'), _3d('defect'); res = {}
    x = dict(incident=h3, scattered=d3-h3, total=d3); P3 = {f: {fc: proc_time(v, dt, fc) for fc in FREQS} for f, v in x.items()}
    for K in (21, N):
        Gh = sum(m.order(n, 'healthy') for n in range(K)); Gd = sum(m.order(n, 'defect') for n in range(K))
        G = dict(incident=Gh, scattered=Gd-Gh, total=Gd)
        for f in ('incident', 'scattered', 'total'):
            R = {fc: m.processed(G[f], fc) for fc in FREQS}
            res[f'{f}, {K} orders'] = compare_sets(R, P3[f], P3[f], dt, nt, f'{f}: round A0 {K} orders vs 3D')
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/f't2_orders_{N}.json', res); return res


def t4():
    """3D record processing: the 250 us record truncated at 225 / 237.5 us (zeros after) vs the full record, processed as in
    check (b); the difference inside the window bounds the record-end (truncation / wrap) effect at each channel."""
    dt, nt, _ = base_meta(); res = {}
    for which in ('healthy', 'scattered'):
        x = _3d('healthy') if which == 'healthy' else _3d('defect')-_3d('healthy'); full = {fc: proc_time(x, dt, fc) for fc in FREQS}
        for cut in (225e-6, 237.5e-6):
            y = x.copy(); y[int(round(cut/dt)):] = 0.; P = {fc: proc_time(y, dt, fc) for fc in FREQS}
            res[f'{which}, cut {cut*1e6:.1f} us'] = compare_sets(P, full, full, dt, nt, f'3D {which}: record cut at {cut*1e6:.1f} us vs 250 us')
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'t4_record_truncation.json', res); return res


def t1b():
    """Test 1 with the exact theory at COMPLEX frequency (its design point; amendment 1 synthesis grid, 602 bins to 1.2 MHz,
    exact_b.npz, true omega): synthesised transient record, then the same burst + W4 processing as the 3D record.
    Bins whose cross-mode self-check failed (0-94 kHz, amendment 2) are reported, not removed."""
    from examples.dataset_step2_axisym import band_v4
    from examples.q5_phase3_strip import burst
    from traxis import axisym_fd as fd
    dt, nt, _ = base_meta(); syn = fd.Synthesis(dt, nt); E = np.load(ACC/'exact_b.npz')['G']
    if len(E) != len(syn.omegas): raise RuntimeError('exact_b grid differs from fd.Synthesis(dt, nt)')
    ex = {}
    for fc in FREQS:
        B = syn.burst_spectrum(burst(np.arange(int(5/fc/dt)+2)*dt, fc)); ex[fc] = band_v4(syn.records(E.reshape(len(E), -1), B), dt)
    m = model(); x3 = _3d('healthy'); P3 = {fc: proc_time(x3, dt, fc) for fc in FREQS}; res = {}
    for K in (21, 32):
        R = {fc: m.processed(sum(m.order(n, 'healthy') for n in range(K)), fc) for fc in FREQS}
        res[f'round A0 {K} orders vs exact'] = compare_sets(R, ex, ex, dt, nt, f'round A0 {K} orders vs exact (complex w)')
    res['3D healthy vs exact'] = compare_sets(P3, ex, ex, dt, nt, '3D healthy vs exact (complex w)')
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'t1b_incident_vs_exact_complex.json', res); return res


def t3():
    """Frame (incident): 3D healthy minus exact theory (complex w) per channel; its envelope-peak time vs the direct arrival
    and vs the earliest frame-reflection path (frame start x = 0.1 / Lx - 0.1, y = Ly - 0.1; mirror images)."""
    from examples.dataset_step2_axisym import band_v4
    from examples.dataset_step2_crosscheck import FRAME, LX, LY
    from examples.q5_phase3_strip import burst
    from traxis import axisym_fd as fd
    from traxis.modal_adaptive import analytic_envelope
    dt, nt, probes = base_meta(); syn = fd.Synthesis(dt, nt); E = np.load(ACC/'exact_b.npz')['G']; x3 = _3d('healthy')
    t = np.arange(nt)*dt+dt; keep = t <= WIN_END; rows = []; src = np.array([XS, 0.])
    for fc in FREQS:
        B = syn.burst_spectrum(burst(np.arange(int(5/fc/dt)+2)*dt, fc)); ex = band_v4(syn.records(E.reshape(len(E), -1), B), dt); p3 = proc_time(x3, dt, fc)
        for q, name in enumerate(NAMES):
            rx = np.array(probes[name][1][:2]); d0 = np.linalg.norm(rx-src)
            img = [np.linalg.norm(rx-np.array([2*FRAME-src[0], src[1]])), np.linalg.norm(rx-np.array([2*(LX-FRAME)-src[0], src[1]])),
                   np.linalg.norm(rx-np.array([src[0], 2*(LY-FRAME)-src[1]]))]
            for c, comp in enumerate('xyz'):
                j = 3*q+c; e_ex = analytic_envelope(ex[:, j]); e_d = analytic_envelope(p3[:, j]-ex[:, j])
                if e_ex[keep].max() == 0: continue
                k = int(np.argmax(np.where(keep, e_d, 0))); k0 = int(np.argmax(np.where(keep, e_ex, 0)))
                rows.append(dict(frequency_hz=fc, receiver=name, component=comp, diff_peak_rel=float(e_d[keep].max()/e_ex[keep].max()),
                                 diff_peak_time_us=t[k]*1e6, field_peak_time_us=t[k0]*1e6, direct_path_mm=d0*1e3, frame_image_paths_mm=[v*1e3 for v in img]))
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'t3_frame_incident.json', rows); return rows


def t3run(which, scale):
    """3D check (b) slab (same mesh, source, dt, steps, probes as b3d) with the frame eta scaled; new files only."""
    import gc
    import cupy as cp
    from examples.dataset_step2_crosscheck import FRAME, LX, LY, material, mesh3d, probes3d
    from examples.q5_plate8_protocol import dataset_config
    from examples.dataset_step2_axisym import ram_guard
    from traxis.layout_slab import frame_eta, host_system
    from traxis.q5_force_source import PlateForceSolver
    DD.mkdir(parents=True, exist_ok=True); path = DD/f'b3d_{which}_eta{scale:g}.npz'
    if path.exists(): print('skip', path); return
    dt, steps, pr0 = base_meta(); ram_guard(16e6*260+.3e9); m = material(); t0 = time.perf_counter()
    mesh = mesh3d(); base, fixed, info = host_system(mesh, m, defect=(which == 'defect'), deterministic=True)
    eta = scale*frame_eta(mesh.points, LX, LY, FRAME); pr = probes3d(mesh.points)
    from examples.dataset_step2_crosscheck import SRC_R
    from traxis.q5_force_source import radial_disc_force
    src = np.load(OUT/'b3d_source.npz'); ns = len(mesh.points); idx, w = radial_disc_force(mesh, base.mass_diagonal, fixed, (XS, 0.), SRC_R)
    if not (np.array_equal(idx//ns, src['comp']) and np.allclose(mesh.points[idx % ns], src['xyz'], atol=1e-12) and np.array_equal(w, src['w'])):
        raise RuntimeError('source differs from b3d_source.npz')
    if [v[0] for v in pr.values()] != [v[0] for v in pr0.values()]: raise RuntimeError('probe nodes differ')
    solver = PlateForceSolver(dataset_config(), mesh, m, base, fixed, eta, defect=(which == 'defect')); print(f'3D {which} eta x{scale:g}: setup {time.perf_counter()-t0:.0f} s, {steps} steps', flush=True); probes = np.array([v[0] for v in pr.values()]); del mesh; gc.collect()
    imp = np.zeros(steps); imp[0] = 1.; r = solver.run(dt, idx, w, imp, steps, probes=probes)
    del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    np.savez(path, disp=r.disp, dt=dt); jdump(path.with_suffix('.json'), {**r.metadata, 'which': which, 'eta_scale': scale, 'total_s': time.perf_counter()-t0})
    print(f'3D {which} eta x{scale:g}: {r.wall_s:.0f} s', flush=True)


def t5():
    """Source: (a) the 3D run's force vector is b3d_source.npz (saved from the same idx, w); (b) per order n, the round loads
    reproduce the point forces' angular Fourier moments exactly: sum_j f_nj = 2/c_n sum_p F_p(component) trig(n th_p), and the
    first radial / axial moments (Q5 reproduces polynomials), for n = 0..61; (c) end-to-end: round (32 orders) vs exact (t1b)."""
    from examples.dataset_step2b_accuracy import axi_load
    m = ModelRF('A0', None, accepted_period()); mesh = m.mesh; Pm, Fm = point_loads(); dx, dy = Pm[:, 0]-XC, Pm[:, 1]; r = np.hypot(dx, dy); th = np.arctan2(dy, dx)
    Fr = Fm[:, 0]*np.cos(th)+Fm[:, 1]*np.sin(th); Ft = -Fm[:, 0]*np.sin(th)+Fm[:, 1]*np.cos(th); Fz = Fm[:, 2]
    X = mesh.points if hasattr(mesh, 'points') else None; worst = 0.; rows = []
    for n in range(62):
        L = axi_load(mesh, n, Pm, Fm).reshape(-1, 3); cn = 2*math.pi if n == 0 else math.pi; c, s_ = np.cos(n*th), np.sin(n*th)
        tgt = np.array([np.sum(Fr*c), 0. if n == 0 else np.sum(Ft*s_), np.sum(Fz*c)])*2/cn; got = L.sum(axis=0)
        row = dict(n=n, sum_target=tgt.tolist(), sum_round=got.tolist())
        if X is not None:
            tr = np.array([np.sum(Fr*c*r), 0. if n == 0 else np.sum(Ft*s_*r), np.sum(Fz*c*r)])*2/cn; gr = (L*X[:, :1]).sum(axis=0); row.update(r_moment_target=tr.tolist(), r_moment_round=gr.tolist())
            e = float(max(abs(gr-tr).max(), abs(got-tgt).max())/max(abs(tgt).max(), abs(tr).max()/0.04, 1e-300))
        else: e = float(abs(got-tgt).max()/max(abs(tgt).max(), 1e-300))
        row['rel_err'] = e; worst = max(worst, e); rows.append(row)
    src = np.load(OUT/'b3d_source.npz'); out = dict(orders=rows, worst_rel_err=worst, n_point_forces=len(Pm), source_dofs=int(len(src['w'])),
                                                   force_sum_xyz=Fm.sum(axis=0).tolist())
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'t5_source.json', out); print(f'source projection: worst relative moment error over n = 0..61: {worst:.2e}'); return out


def _spec3d(x, syn):
    """DTFT of a 3D record (slot k = u^(k+1)) at the synthesis bins, in the convention of RealSynthesis.records (z U)."""
    k = np.arange(len(x)); out = np.zeros((len(syn.omegas), x.shape[1]), complex)
    for i0 in range(0, len(syn.omegas), 64):
        w = syn.omegas[i0:i0+64]; out[i0:i0+64] = np.exp(-1j*np.outer(w, (k+1)*syn.dt))@x
    return out


def t6(N):
    """Scattering ratio: the round model's scattered field re-scaled by the 3D incident field per channel and bin,
    S_round x I_3D / I_round, vs the 3D scattered field (same metric, judging and limits as check (b)). Removes the
    incident-field differences (order truncation, frame on the incident wave) from the scattered comparison.
    Closure: the 3D record re-synthesised from its DTFT vs proc_time."""
    dt, nt, _ = base_meta(); m = model(); syn = m.syn; h3, d3 = _3d('healthy'), _3d('defect')
    U3h, U3s = _spec3d(h3, syn), _spec3d(d3-h3, syn)
    Gh = sum(m.order(n, 'healthy') for n in range(N)).reshape(len(syn.omegas), -1); Gs = (sum(m.order(n, 'defect') for n in range(N))-sum(m.order(n, 'healthy') for n in range(N))).reshape(len(syn.omegas), -1)
    P3 = {fc: proc_time(d3-h3, dt, fc) for fc in FREQS}; C3 = {fc: m.processed(U3s, fc) for fc in FREQS}
    with np.errstate(divide='ignore', invalid='ignore'): Gr = np.where(abs(Gh) > 0, Gs*U3h/Gh, 0.)
    res = dict(closure=compare_sets(C3, P3, P3, dt, nt, 'closure: 3D scattered re-synthesised from its DTFT vs time processing'))
    res['plain'] = compare_sets({fc: m.processed(Gs, fc) for fc in FREQS}, P3, P3, dt, nt, f'scattered: round A0 {N} orders vs 3D')
    res['ratio'] = compare_sets({fc: m.processed(Gr, fc) for fc in FREQS}, P3, P3, dt, nt, f'scattering ratio: round S x I_3D / I_round ({N} orders) vs 3D')
    sc = [r for r in res['ratio']['rows']]; res['ratio_pass'] = all(r['envelope_relative'] <= .003 and r['phase_periods'] <= .002 for r in sc)
    res['ratio_fails'] = [r for r in sc if not (r['envelope_relative'] <= .003 and r['phase_periods'] <= .002)]
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/f't6_ratio_{N}.json', res); return res


def t6conv(N):
    """Round model's SCATTERED field under refinement (A0 vs A1 r-refined, A2 z-refined), orders 0..N-1 (never tested
    before: the decision used the incident field only)."""
    dt, nt, _ = base_meta(); S = {}
    for v in ('A0', 'A1', 'A2'):
        try:
            m = model(None, v); G = sum(m.order(n, 'defect')-m.order(n, 'healthy') for n in range(N)); S[v] = {fc: m.processed(G, fc) for fc in FREQS}
        except Exception as e: print(f'  {v}: not available ({e})', flush=True)
    res = {}
    for b in ('A1', 'A2'):
        if b in S: res[f'scattered A0 vs {b}'] = compare_sets(S['A0'], S[b], S[b], dt, nt, f'scattered: round A0 vs {b} ({N} orders)')
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/f't6_round_scattered_refinement_{N}.json', res); return res


def _3d_eta(which, scale):
    dt, nt, _ = base_meta(); z = np.load(DD/f'b3d_{which}_eta{scale:g}.npz')
    return np.transpose(z['disp'], (0, 2, 1)).reshape(len(z['disp']), -1)[:nt]


def t3cmp(scale=2.):
    """Frame sensitivity: 3D records with frame eta x scale vs the original (incident, scattered), and each vs the
    reference (exact theory for the incident; round A1 21 orders for the scattered); judged as in check (b)."""
    from examples.dataset_step2_axisym import band_v4
    from examples.q5_phase3_strip import burst
    from traxis import axisym_fd as fd
    dt, nt, _ = base_meta(); syn = fd.Synthesis(dt, nt); E = np.load(ACC/'exact_b.npz')['G']
    ex = {fc: band_v4(syn.records(E.reshape(len(E), -1), syn.burst_spectrum(burst(np.arange(int(5/fc/dt)+2)*dt, fc))), dt) for fc in FREQS}
    h0 = _3d('healthy'); h2 = _3d_eta('healthy', scale); H0 = {fc: proc_time(h0, dt, fc) for fc in FREQS}; H2 = {fc: proc_time(h2, dt, fc) for fc in FREQS}
    res = {'incident: eta x%g vs original' % scale: compare_sets(H2, H0, H0, dt, nt, f'incident 3D: frame eta x{scale:g} vs original'),
           'incident: eta x%g vs exact' % scale: compare_sets(H2, ex, ex, dt, nt, f'incident 3D frame eta x{scale:g} vs exact'),
           'incident: original vs exact': compare_sets(H0, ex, ex, dt, nt, 'incident 3D original vs exact')}
    p = DD/f'b3d_defect_eta{scale:g}.npz'
    if p.exists():
        d0 = _3d('defect'); d2 = _3d_eta('defect', scale); S0 = {fc: proc_time(d0-h0, dt, fc) for fc in FREQS}; S2 = {fc: proc_time(d2-h2, dt, fc) for fc in FREQS}
        res['scattered: eta x%g vs original' % scale] = compare_sets(S2, S0, S0, dt, nt, f'scattered 3D: frame eta x{scale:g} vs original')
        for v in ('A0', 'A1'):
            m = model(None, v); G = sum(m.order(n, 'defect')-m.order(n, 'healthy') for n in range(21)); R = {fc: m.processed(G, fc) for fc in FREQS}
            res[f'scattered: round {v} vs 3D eta x{scale:g}'] = compare_sets(R, S2, S2, dt, nt, f'scattered: round {v} (21 orders) vs 3D frame eta x{scale:g}')
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/f't3_frame_eta{scale:g}.json', res); return res


EXT = .039   # wider slab: +26 cells (39 mm) on x = 0, x = Lx and y = Ly; same frame, recess, source and receivers relative to each other


def t3wide(which, ext=None, thick=False):
    """3D check (b) slab widened by EXT on every absorbing side (same H, frame width/eta, recess patch, source disc,
    receivers relative to the recess, dt and steps). New files only (acc/diag6/b3d_{which}_wide.npz)."""
    import gc
    import cupy as cp
    from examples.dataset_step2_crosscheck import FRAME, H, LX, LY, PATCH, R_REC, DEPTH, RECEIVERS, SRC_R, material
    from examples.dataset_step2_axisym import T_PLATE, ram_guard
    from examples.q5_plate8_protocol import dataset_config
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_force_source import PlateForceSolver, radial_disc_force
    ext = EXT if ext is None else ext; tag = 'thick' if thick else 'wide'; frame = FRAME+ext if thick else FRAME
    DD.mkdir(parents=True, exist_ok=True); path = DD/f'b3d_{which}_{tag}.npz'
    if path.exists(): print('skip', path); return
    lx, ly, xc = LX+2*ext, LY+ext, XC+ext; xs = xc-(XC-XS); nx, ny = round(lx/H), round(ly/H)
    EXT_ = ext
    if abs(nx*H-lx) > 1e-12 or abs(round(xc/H)*H-xc) > 1e-12: raise RuntimeError('wide slab off the H grid')
    dofs = 33*(5*nx+1)*(5*ny+1); need = dofs*260+.3e9; free = ram_guard(need)
    dt, steps, _ = base_meta(); t0 = time.perf_counter(); m = material()
    print(f'RAM GUARD wide-{which}: ~{dofs/1e6:.1f} M DOFs, need {(need+1.5e9)/1e9:.1f} GB, have {free/1e9:.1f} GB', flush=True)
    with PeakMonitor() as mon:
        mesh = build_mesh(lx, ly, H, T_PLATE, recess=dict(c=(xc, 0.), R=R_REC, depth=DEPTH, **PATCH))
        base, fixed, info = host_system(mesh, m, defect=(which == 'defect'), deterministic=True)
        if base.stable_dt_s < dt: raise RuntimeError(f'host stable dt {base.stable_dt_s} < dt {dt}')
        eta = frame_eta(mesh.points, lx, ly, frame); pr = {}
        for name, (x, y) in RECEIVERS.items():
            d = np.linalg.norm(mesh.points-np.array([xc+x, y, T_PLATE]), axis=1); k = int(np.argmin(d)); pr[name] = (k, mesh.points[k].tolist(), float(d[k]))
        idx, w = radial_disc_force(mesh, base.mass_diagonal, fixed, (xs, 0.), SRC_R); ns = len(mesh.points)
        src = np.load(OUT/'b3d_source.npz')
        same = len(w) == len(src['w']) and np.allclose(mesh.points[idx % ns]-[EXT_, 0, 0], src['xyz'], atol=1e-9) and np.allclose(w, src['w'], rtol=1e-9)
        print(f'wide-{which}: {3*ns:,} DOFs, host stable dt {base.stable_dt_s*1e9:.4f} ns, dt {dt*1e9:.4f} ns, source identical to original (shifted): {same}', flush=True)
        if not same: raise RuntimeError('source differs from the original slab (shifted)')
        solver = PlateForceSolver(dataset_config(), mesh, m, base, fixed, eta, defect=(which == 'defect'))
        probes = np.array([v[0] for v in pr.values()]); del mesh; gc.collect()
        imp = np.zeros(steps); imp[0] = 1.
        r = solver.run(dt, idx, w, imp, steps, probes=probes, progress=lambda d, t, e: print(f'  step {d}/{t}, {e:.0f} s', flush=True))
        del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    np.savez(path, disp=r.disp, dt=dt)
    jdump(path.with_suffix('.json'), {**r.metadata, **mon.peaks(), 'which': which, 'ext_m': ext, 'frame_m': frame, 'lx': lx, 'ly': ly, 'xc': xc, 'xs': xs,
                                      'probes': pr, 'info': info, 'host_stable_dt_s': base.stable_dt_s, 'total_s': time.perf_counter()-t0})
    print(f'DONE {tag}-{which}: {r.wall_s:.0f} s', flush=True)


def t3widecmp():
    """Frame reflection measured with the wider slab: original vs wide (incident, scattered), each vs exact (incident)
    and vs the round model A0/A1 (scattered, 21 orders); judged as in check (b)."""
    from examples.dataset_step2_axisym import band_v4
    from examples.q5_phase3_strip import burst
    from traxis import axisym_fd as fd
    dt, nt, _ = base_meta(); syn = fd.Synthesis(dt, nt); E = np.load(ACC/'exact_b.npz')['G']
    ex = {fc: band_v4(syn.records(E.reshape(len(E), -1), syn.burst_spectrum(burst(np.arange(int(5/fc/dt)+2)*dt, fc))), dt) for fc in FREQS}
    ld = lambda w: (lambda z: np.transpose(z['disp'], (0, 2, 1)).reshape(len(z['disp']), -1)[:nt])(np.load(DD/f'b3d_{w}_wide.npz'))
    h0, hw = _3d('healthy'), ld('healthy'); H0 = {fc: proc_time(h0, dt, fc) for fc in FREQS}; HW = {fc: proc_time(hw, dt, fc) for fc in FREQS}
    res = {'incident: wide vs original': compare_sets(HW, H0, H0, dt, nt, 'incident 3D: wide vs original slab'),
           'incident: wide vs exact': compare_sets(HW, ex, ex, dt, nt, 'incident 3D wide vs exact'),
           'incident: original vs exact': compare_sets(H0, ex, ex, dt, nt, 'incident 3D original vs exact')}
    if (DD/'b3d_defect_wide.npz').exists():
        S0 = {fc: proc_time(_3d('defect')-h0, dt, fc) for fc in FREQS}; SW = {fc: proc_time(ld('defect')-hw, dt, fc) for fc in FREQS}
        res['scattered: wide vs original'] = compare_sets(SW, S0, S0, dt, nt, 'scattered 3D: wide vs original slab')
        for v in ('A0', 'A1'):
            m = model(None, v); G = sum(m.order(n, 'defect')-m.order(n, 'healthy') for n in range(21)); R = {fc: m.processed(G, fc) for fc in FREQS}
            res[f'scattered: round {v} vs 3D wide'] = compare_sets(R, SW, SW, dt, nt, f'scattered: round {v} (21 orders) vs 3D wide')
            res[f'scattered: round {v} vs 3D wide']['fails'] = [(r['frequency_hz']/1e3, r['receiver']+r['component'], round(100*r['envelope_relative'], 3), round(r['phase_periods'], 5))
                                                               for r in res[f'scattered: round {v} vs 3D wide']['rows'] if r['envelope_relative'] > .003 or r['phase_periods'] > .002]
            print('   fails:', res[f'scattered: round {v} vs 3D wide']['fails'], flush=True)
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'t3_frame_wide.json', res); return res


def t3thickcmp():
    """Frame reflection with a thicker frame (151 mm instead of 100 mm, same interior, same eta integral): incident 3D
    thick vs exact (and vs original / wide); scattered thick vs original and vs round A0/A1, if the defect run exists."""
    from examples.dataset_step2_axisym import band_v4
    from examples.q5_phase3_strip import burst
    from traxis import axisym_fd as fd
    dt, nt, _ = base_meta(); syn = fd.Synthesis(dt, nt); E = np.load(ACC/'exact_b.npz')['G']
    ex = {fc: band_v4(syn.records(E.reshape(len(E), -1), syn.burst_spectrum(burst(np.arange(int(5/fc/dt)+2)*dt, fc))), dt) for fc in FREQS}
    ld = lambda w, t: (lambda z: np.transpose(z['disp'], (0, 2, 1)).reshape(len(z['disp']), -1)[:nt])(np.load(DD/f'b3d_{w}_{t}.npz'))
    h0, ht = _3d('healthy'), ld('healthy', 'thick'); H0 = {fc: proc_time(h0, dt, fc) for fc in FREQS}; HT = {fc: proc_time(ht, dt, fc) for fc in FREQS}
    res = {'incident: thick vs exact': compare_sets(HT, ex, ex, dt, nt, 'incident 3D thick frame vs exact'),
           'incident: thick vs original': compare_sets(HT, H0, H0, dt, nt, 'incident 3D thick frame vs original')}
    if (DD/'b3d_defect_thick.npz').exists():
        S0 = {fc: proc_time(_3d('defect')-h0, dt, fc) for fc in FREQS}; ST = {fc: proc_time(ld('defect', 'thick')-ht, dt, fc) for fc in FREQS}
        res['scattered: thick vs original'] = compare_sets(ST, S0, S0, dt, nt, 'scattered 3D: thick frame vs original')
        for v in ('A0', 'A1'):
            m = model(None, v); G = sum(m.order(n, 'defect')-m.order(n, 'healthy') for n in range(21)); R = {fc: m.processed(G, fc) for fc in FREQS}
            k = f'scattered: round {v} vs 3D thick'; res[k] = compare_sets(R, ST, ST, dt, nt, f'scattered: round {v} (21 orders) vs 3D thick frame')
            res[k]['fails'] = [(r['frequency_hz']/1e3, r['receiver']+r['component'], round(100*r['envelope_relative'], 3), round(r['phase_periods'], 5))
                               for r in res[k]['rows'] if r['envelope_relative'] > .003 or r['phase_periods'] > .002]
            print('   fails:', res[k]['fails'], flush=True)
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'t3_frame_thick.json', res); return res


def a3cmp(N=21):
    """Round scattered field, A3 (r H/2 and z split) vs A0/A1/A2, and every variant vs the 3D slab (original and
    151 mm frame); judged as in check (b)."""
    dt, nt, _ = base_meta(); S = {}
    for v in ('A0', 'A1', 'A2', 'A3'):
        m = model(None, v); G = sum(m.order(n, 'defect')-m.order(n, 'healthy') for n in range(N)); S[v] = {fc: m.processed(G, fc) for fc in FREQS}
    ld = lambda w, t: (lambda z: np.transpose(z['disp'], (0, 2, 1)).reshape(len(z['disp']), -1)[:nt])(np.load(DD/f'b3d_{w}_{t}.npz'))
    h0, d0 = _3d('healthy'), _3d('defect'); ref = {'3D original': {fc: proc_time(d0-h0, dt, fc) for fc in FREQS},
                                                    '3D 151 mm frame': {fc: proc_time(ld('defect', 'thick')-ld('healthy', 'thick'), dt, fc) for fc in FREQS}}
    res = {}
    for b in ('A0', 'A1', 'A2'): res[f'round {b} vs A3'] = compare_sets(S[b], S['A3'], S['A3'], dt, nt, f'scattered: round {b} vs A3 ({N} orders)')
    for rn, R in ref.items():
        for v in ('A0', 'A1', 'A2', 'A3'):
            k = f'round {v} vs {rn}'; res[k] = compare_sets(S[v], R, R, dt, nt, f'scattered: round {v} ({N} orders) vs {rn}')
            res[k]['fails'] = [(r['frequency_hz']/1e3, r['receiver']+r['component'], round(100*r['envelope_relative'], 3), round(r['phase_periods'], 5))
                               for r in res[k]['rows'] if r['envelope_relative'] > .003 or r['phase_periods'] > .002]
            print(f'   fails: {len(res[k]["fails"])}', flush=True)
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/f't6_A3_refinement_{N}.json', res); return res


def axi_mesh_a4():
    """Third level of the recess-region refinement (A0 -> A3 -> A4): r spacing H/4 on [0, 44 mm] (recess and receivers),
    H/2 on [44 mm, layer start] (as A3), H in the layer; 8 element layers through the thickness (A3: 4, A0: 2)."""
    from examples.dataset_step2b_accuracy import AXI_LAYER_START, H, R_REC, DEPTH, T_PLATE, ax
    re = np.r_[ax.segment_edges([0., R_REC, .036, .044], H/4), ax.segment_edges([.044, AXI_LAYER_START], H/2)[1:], ax.segment_edges([AXI_LAYER_START, AXI_LAYER_START+.54], H)[1:]]
    ze = list(np.linspace(0., DEPTH, 5))+list(np.linspace(DEPTH, T_PLATE, 5))[1:]
    return ax.build(re, ze, recess=(R_REC, DEPTH), layer_start=AXI_LAYER_START)


class ModelA4(ModelRF):
    """ModelRF on axi_mesh_a4 (workers rebuild the mesh from this module); cache acc/diag6/A4_rf900_ext."""

    def __init__(self, pool=None):
        import examples.dataset_step2b_accuracy as acc
        super().__init__('A0', pool, accepted_period()); self.variant = 'A4'; self.mesh = axi_mesh_a4()
        self.nodes, self.Wr = acc.ax.receiver_operator(self.mesh, self.rz); self.gather = np.array([3*j+c for j in self.nodes for c in range(3)])
        self.dir = DD/'A4_rf900_ext'; self.dir.mkdir(parents=True, exist_ok=True)

    def order(self, n, which):
        import examples.dataset_step2b_accuracy as acc
        keep = acc.spec
        acc.spec = lambda v: ('examples.dataset_step2b_diag6:axi_mesh_a4', ())
        try: return super().order(n, which)
        finally: acc.spec = keep


def a4orders(which, n, argv):
    from examples.dataset_step2b_rf import pool_from
    pool = pool_from(argv, 2, 6); m = ModelA4(pool); print(f'A4 mesh: {m.mesh.nodes} nodes', flush=True)
    try: m.order(n, which)
    finally: pool.close()


def a4cmp(K=2):
    """Convergence rate near the recess corner from orders 0..K-1 (scattered): A0 -> A3 -> A4 (each a uniform halving of
    the recess region in r and z). Ratio |A0 - A3| / |A3 - A4| = 2^beta per channel (judged as in check (b))."""
    dt, nt, _ = base_meta(); S = {}
    for v in ('A0', 'A3', 'A4'):
        m = ModelA4() if v == 'A4' else model(None, v)
        G = sum(m.order(n, 'defect')-m.order(n, 'healthy') for n in range(K)); S[v] = {fc: m.processed(G, fc) for fc in FREQS}
    res = {f'{a} vs {b}': compare_sets(S[a], S[b], S[b], dt, nt, f'scattered orders 0..{K-1}: {a} vs {b}') for a, b in (('A0', 'A4'), ('A3', 'A4'), ('A0', 'A3'))}
    key = lambda r: (r['frequency_hz'], r['receiver'], r['component']); r03 = {key(r): r for r in res['A0 vs A3']['rows']}; r34 = {key(r): r for r in res['A3 vs A4']['rows']}
    rate = []
    for k in r03:
        if k in r34 and r34[k]['envelope_relative'] > 0:
            q = r03[k]['envelope_relative']/r34[k]['envelope_relative']; rate.append(dict(channel=k, ratio=q, beta=float(np.log2(q)), e03=r03[k]['envelope_relative'], e34=r34[k]['envelope_relative']))
    res['rates'] = rate; b = np.array([r['beta'] for r in rate])
    res['beta_median'] = float(np.median(b)); res['beta_range'] = [float(b.min()), float(b.max())]
    print(f'  convergence exponent beta (A0->A3->A4, envelope metric): median {np.median(b):.2f}, range {b.min():.2f} .. {b.max():.2f}', flush=True)
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/f't6_A4_rate_orders{K}.json', res); return res


if __name__ == '__main__':
    cmd = sys.argv[1]; a = sys.argv[2:]
    if cmd == 'exact': exact()
    elif cmd == 't1': t1()
    elif cmd == 'kr': kr()
    elif cmd == 'orders': orders(a[0], int(a[1]), a[2:])
    elif cmd == 'orders_v': orders(a[1], int(a[2]), a[3:], a[0])
    elif cmd == 't3': t3()
    elif cmd == 't3wide': t3wide(a[0])
    elif cmd == 't3thick': t3wide(a[0], .051, True)
    elif cmd == 't3thickcmp': t3thickcmp()
    elif cmd == 't3widecmp': t3widecmp()
    elif cmd == 't3cmp': t3cmp(float(a[0]) if a else 2.)
    elif cmd == 't3run': t3run(a[0], float(a[1]))
    elif cmd == 't5': t5()
    elif cmd == 't6': t6(int(a[0]))
    elif cmd == 't6conv': t6conv(int(a[0]))
    elif cmd == 'a3cmp': a3cmp()
    elif cmd == 'a4orders': a4orders(a[0], int(a[1]), a[2:])
    elif cmd == 'a4cmp': a4cmp(int(a[0]) if a else 2)
    elif cmd == 't2': t2(int(a[0]))
    elif cmd == 't4': t4()
    elif cmd == 't1b': t1b()
