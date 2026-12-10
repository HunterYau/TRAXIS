"""Step 1: 3-D recess patch test on a half-symmetry slab with pure S0 / A0 plane-wave incidence.

python -m examples.q5_recess_patch setup <out>
python -m examples.q5_recess_patch run <out> <mesh>          (mesh in MESHES, or 'lin', 'sym')
python -m examples.q5_recess_patch analyze <out>

Geometry (m): slab x in [0, 0.18], y in [0, 0.09] (half symmetry about y = 0), T = 3.175 mm.
Absorbing frame W = 50 mm on x = 0, x = 0.18 and y = 0.09 sides (interior x in [.05, .13], y < .04,
i.e. an 80 x 80 mm interior about the symmetry plane). Recess: bottom, centre (0.1, 0), R = 15 mm,
depth 1.5 mm; floor = one element. Source: line traction along y at x = 0.06 (top/bottom, equal = S0,
opposite = A0), unit impulse at step 0; bursts by exact convolution.
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, hilbert

warnings.filterwarnings('ignore')

T = .003175; LX, LY, W = .18, .09, .05; X_IN = (.05, .13); Y_IN = .04
C = np.array([.1, 0.]); R = .015; DEPTH = .0015; XS = .06; RING_R = .025; ANGLES = np.arange(0, 181, 15)
PRE_X = (.065, .07, .075, .08); T_REC = 150e-6; FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 300e3)
LIMIT_S, LIMIT_B = 600., 6e9; ROUNDOFF = 1e-12
MESHES = {  # name: (order, h, patch half-width P, n_in, n_out) ; None = plain grid (no patch)
    'Q5-2.5': (5, .0025, .0175, 3, 4), 'Q5-2.0': (5, .002, .018, 4, 5), 'Q4-2.0': (4, .002, .018, 4, 5),
    'Q5-2.5-plain': (5, .0025, None, 0, 0)}
DOCS = Path('docs/research-results/q5-recess-patch')
C_L = None
INTERFACE_Z = None      # Step 1 used the warped interface (None); later studies set the flat value
DETERMINISTIC = False


def material():
    from traxis.config import Material
    return Material()


def bulk_speeds():
    m = material(); E, nu, rho = m.young_pa, m.poisson, m.density_kg_m3
    return float(np.sqrt(E*(1-nu)/(rho*(1+nu)*(1-2*nu)))), float(np.sqrt(E/(2*rho*(1+nu))))


def mesh_for(name, full_width=False):
    from traxis.recess_slab import build_mesh
    p, h, P, ni, no = MESHES[name]
    rec = None if P is None else dict(c=tuple(C), R=R, depth=DEPTH, P=P, n_in=ni, n_out=no)
    return build_mesh(LX, LY, h, T, p, recess=rec, full_width=full_width, interface_z=INTERFACE_Z)


def eta_for(mesh):
    p = mesh.points; s = np.maximum.reduce([(X_IN[0]-p[:, 0])/W, (p[:, 0]-X_IN[1])/W, (abs(p[:, 1])-Y_IN)/W])
    return np.tile(9*5400*4/W*np.clip(s, 0, 1)**3, 3)


def points(full_width=False):
    """(label, xyz) list: ring (top, bottom) then pre-recess probes (top, bottom); mirrored ring if full width."""
    out = []
    for a in ANGLES:
        th = np.radians(a); x, y = C+RING_R*np.array([np.cos(th), np.sin(th)])
        for z, s in ((T, 'top'), (0., 'bot')): out.append((f'ring{a}-{s}', (x, y, z)))
    for x in PRE_X:
        for z, s in ((T, 'top'), (0., 'bot')): out.append((f'pre{x*1e3:.0f}-{s}', (x, 0., z)))
    if full_width:
        for a in ANGLES[1:-1]:
            th = np.radians(a); x, y = C+RING_R*np.array([np.cos(th), -np.sin(th)])
            for z, s in ((T, 'top'), (0., 'bot')): out.append((f'mring{a}-{s}', (x, y, z)))
        for x in (.065, .08, .09, .11, .12):
            for z, s in ((T, 'top'), (0., 'bot'), (.0016, 'mid')): out.append((f'plane{x*1e3:.0f}-{s}', (x, 0., z)))
    return out


def probes(mesh, pts, keep=None):
    from traxis.recess_slab import PointLocator
    loc = PointLocator(mesh, keep); return [loc.weights(xyz) for _, xyz in pts]


def step_time(op, f, eta, dt, pr, steps=60):
    from traxis.recess_slab import run
    run(op, f, eta, dt, 5, pr); t0 = time.perf_counter(); run(op, f, eta, dt, steps, pr); return (time.perf_counter()-t0)/steps


def stage_setup(out):
    import cupy as cp
    from traxis.recess_slab import HostOperator, line_source
    out.mkdir(parents=True, exist_ok=True); meta = {}; pts = points()
    for name in MESHES:
        mesh = mesh_for(name); eta = eta_for(mesh); f = line_source(mesh, XS, 'S0')
        for plate in (('healthy', 'defect') if MESHES[name][2] else ('healthy',)):
            keep = ~mesh.recess_elements if plate == 'defect' else None
            op = HostOperator(mesh, material(), keep_elements=keep); pr = probes(mesh, pts)
            st = step_time(op, f, eta, .9*op.stable_dt, pr)
            meta[f'{name}|{plate}'] = dict(**op.info, step_s=st, device_pool_bytes=int(cp.get_default_memory_pool().total_bytes()))
            print(name, plate, json.dumps(meta[f'{name}|{plate}']), flush=True)
            del op; cp.get_default_memory_pool().free_all_blocks()
    dt = .95*min(m['stable_dt_s'] for m in meta.values()); steps = int(round(T_REC/dt))
    for k, m in meta.items():
        print(f"ESTIMATE {k}: {m['vector_dofs']:,} DOFs, {steps} steps at {dt*1e9:.3f} ns, ~{steps*m['step_s']:.0f} s per run", flush=True)
    (out/'setup.json').write_text(json.dumps(dict(dt_s=dt, steps=steps, configs=meta), indent=1))


def stage_run(out, which):
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    from traxis.recess_slab import HostOperator, line_source, run
    setup = json.loads((out/'setup.json').read_text()); dt, steps = setup['dt_s'], setup['steps']
    full = which == 'sym'; name = 'Q5-2.5' if which in ('lin', 'sym') else which
    mesh = mesh_for(name, full_width=full); eta = eta_for(mesh); pts = points(full); pr = probes(mesh, pts)
    jobs = ([(p, m) for p in (('healthy', 'defect') if MESHES[name][2] else ('healthy',)) for m in ('S0', 'A0')]
            if which not in ('lin', 'sym') else [('defect', 'top2' if which == 'lin' else 'S0')])
    n = steps if which not in ('lin', 'sym') else 8000
    for plate, mode in jobs:
        tag = f'{which}|{plate}|{mode}'; path = out/f'{tag.replace("|", "_")}.npz'
        if path.exists(): print('SKIP', tag); continue
        with PeakMonitor() as mon:
            keep = ~mesh.recess_elements if plate == 'defect' else None
            op = HostOperator(mesh, material(), keep_elements=keep, deterministic=DETERMINISTIC)
            f = 2*line_source(mesh, XS, 'top') if mode == 'top2' else line_source(mesh, XS, mode)
            key = f'{name}|{plate}'; est = n*setup['configs'][key]['step_s']*(2.05 if full else 1.)
            print(f"ESTIMATE {tag}: {op.info['vector_dofs']:,} DOFs, dt {dt*1e9:.3f} ns (limit {op.stable_dt*1e9:.3f}), {n} steps, "
                  f"~{est:.0f} s, RSS now {psutil.Process().memory_info().rss/1e9:.2f} GB", flush=True)
            if est > LIMIT_S: raise RuntimeError('over the time limit')
            if dt > op.stable_dt: raise RuntimeError('common dt above this operator\'s stable step')
            t0 = time.perf_counter(); rec, u = run(op, f, eta, dt, n, pr); wall = time.perf_counter()-t0
            uy_plane = None
            if full:   # u_y at every node of the y = 0 plane at the final step
                ns = op.ns; ids = np.flatnonzero(abs(mesh.points[:, 1]) < 1e-12); uu = cp.asnumpy(u)
                uy_plane = [float(abs(uu[ns+ids]).max()), float(abs(uu).max())]
        pk = mon.peaks()
        if pk['peak_rss_bytes'] > LIMIT_B or pk['peak_cupy_pool_bytes'] > LIMIT_B: print('WARNING: memory limit exceeded', pk)
        np.savez(path, rec=rec, dt=dt, labels=np.array([l for l, _ in pts]))
        info = dict(tag=tag, dofs=op.info['vector_dofs'], dt_s=dt, steps=n, wall_s=wall, stable_dt_s=op.stable_dt, **pk)
        if uy_plane: info['final_uy_on_plane_max_m'], info['final_u_max_m'] = uy_plane
        (out/f'{path.stem}.json').write_text(json.dumps(info, indent=1)); print('DONE', json.dumps(info), flush=True)
        del op; cp.get_default_memory_pool().free_all_blocks()


# ------------------------------------------------------------------ analysis
def burst(t, fc, cycles=5):
    Tb = cycles/fc; ins = (t >= 0) & (t <= Tb); return np.where(ins, np.sin(np.pi*t/Tb)**2*np.sin(2*np.pi*fc*t), 0.)


def conv(h, dt, fc):
    nb = int(np.ceil(5/fc/dt))+1; b = burst(np.arange(nb)*dt, fc)
    if np.ndim(h) == 2: b = b[:, None]
    return fftconvolve(h, b, axes=0)[:len(h)]


def cg(fc, mode):
    from traxis.mesh_pass_metrics import analytical_group_velocity
    if mode == 'SH0': return bulk_speeds()[1]
    return analytical_group_velocity(fc, mode)


def cmax(fc):
    return max(cg(fc, 'S0'), cg(fc, 'A0'), cg(fc, 'SH0'))


def load(out, tag):
    z = np.load(out/f'{tag}.npz'); lab = list(z['labels']); return z['rec'], float(z['dt']), lab


def ring_channels(rec, lab):
    """dict[(angle, 'S0'|'A0'|'SH0')] -> (steps,) ; S0 = sym radial, SH0 = sym tangential, A0 = sym normal."""
    out = {}
    for a in ANGLES:
        th = np.radians(a); top, bot = rec[:, :, lab.index(f'ring{a}-top')], rec[:, :, lab.index(f'ring{a}-bot')]
        s = (top+bot)/2
        out[a, 'S0'] = s[:, 0]*np.cos(th)+s[:, 1]*np.sin(th); out[a, 'SH0'] = -s[:, 0]*np.sin(th)+s[:, 1]*np.cos(th)
        out[a, 'A0'] = s[:, 2]
    return out


def window_end(fc, inc, angle):
    """Earliest frame-affected time for the scattered field at a ring point (from the setup only)."""
    th = np.radians(angle); p = C+RING_R*np.array([np.cos(th), np.sin(th)]); t_rec = (C[0]-R-XS)/cg(fc, inc)
    imgs = [(2*X_IN[0]-p[0], p[1]), (2*X_IN[1]-p[0], p[1]), (p[0], 2*Y_IN-p[1])]
    t_edges = t_rec+min(np.linalg.norm(C-np.array(i))-R for i in imgs)/cmax(fc)
    t_back = (2*X_IN[1]-XS-(C[0]+R))/cg(fc, inc)+(np.linalg.norm(p-C)-R)/cmax(fc)   # incident reflected at x = .13, re-scattered
    return min(t_edges, t_back)


def env(y):
    return np.abs(hilbert(y))


def stage_analyze(out):
    from traxis.mesh_pass_metrics import defect_induced
    setup = json.loads((out/'setup.json').read_text()); res = dict(setup=setup, runs={})
    for p in sorted(out.glob('*.json')):
        if p.name != 'setup.json': res['runs'][p.stem] = json.loads(p.read_text())
    cL, cT = bulk_speeds(); res['speeds'] = dict(c_L=cL, c_T=cT, analytical={int(f): dict(S0=cg(f, 'S0'), A0=cg(f, 'A0')) for f in FREQS})
    R_ = {}
    for name in MESHES:
        for plate in ('healthy', 'defect'):
            for mode in ('S0', 'A0'):
                tag = f'{name}_{plate}_{mode}'
                if (out/f'{tag}.npz').exists(): R_[name, plate, mode] = load(out, tag)
    rec0, dt, lab = R_['Q5-2.0', 'healthy', 'S0']; n = len(rec0); t = np.arange(n)*dt

    # (1) pre-recess: defect - healthy before the first recess-reflected arrival
    pre = []
    for name in ('Q5-2.5', 'Q5-2.0', 'Q4-2.0'):
        for inc in ('S0', 'A0'):
            d, h = R_[name, 'defect', inc][0], R_[name, 'healthy', inc][0]
            for x in PRE_X:
                ids = [lab.index(f'pre{x*1e3:.0f}-top'), lab.index(f'pre{x*1e3:.0f}-bot')]
                Dh, Hh = (d-h)[:, :, ids].reshape(n, -1), h[:, :, ids].reshape(n, -1)
                for fc in FREQS:
                    t1 = (C[0]-R-XS)/cg(fc, inc)+(C[0]-R-x)/cmax(fc); Db, Hb = conv(Dh, dt, fc), conv(Hh, dt, fc)
                    before = t < t1; ratio = float(abs(Db[before]).max()/abs(Hb).max())
                    over = np.flatnonzero(abs(Db).max(axis=1) > ROUNDOFF*abs(Hb).max())
                    pre.append(dict(mesh=name, incident=inc, x_m=x, frequency_hz=fc, t_first_s=t1, max_before_rel=ratio,
                                    pass_=ratio <= ROUNDOFF, first_above_roundoff_s=float(t[over[0]]) if len(over) else None,
                                    frame_affected=fc == 50e3))
                # impulse response: earliest time the difference exceeds roundoff
                over = np.flatnonzero(abs(Dh).max(axis=1) > ROUNDOFF*abs(Hh).max())
                pre.append(dict(mesh=name, incident=inc, x_m=x, frequency_hz='impulse',
                                first_above_roundoff_s=float(t[over[0]]) if len(over) else None,
                                earliest_bulk_P_s=(C[0]-R-XS)/cL+(C[0]-R-x)/cL))
    res['pre_recess'] = pre

    # (2) causality at ring points (healthy total field, Q5-2.0 and Q5-2.5)
    caus = []
    for name in ('Q5-2.5', 'Q5-2.0', 'Q4-2.0'):
        for inc in ('S0', 'A0'):
            h = R_[name, 'healthy', inc][0]
            for a in ANGLES:
                ids = [lab.index(f'ring{a}-top'), lab.index(f'ring{a}-bot')]; Hh = h[:, :, ids].reshape(n, -1)
                xr = C[0]+RING_R*np.cos(np.radians(a))
                for fc in FREQS:
                    Hb = conv(Hh, dt, fc); ta = (xr-XS)/cmax(fc); tL = (xr-XS)/cL
                    caus.append(dict(mesh=name, incident=inc, angle=int(a), frequency_hz=fc, t_arrival_s=ta,
                                     max_before_rel=float(abs(Hb[t < ta]).max()/abs(Hb).max()),
                                     max_before_bulkP_rel=float(abs(Hb[t < tL]).max()/abs(Hb).max())))
                over = np.flatnonzero(abs(Hh).max(axis=1) > ROUNDOFF*abs(Hh).max())
                caus.append(dict(mesh=name, incident=inc, angle=int(a), frequency_hz='impulse', t_bulkP_s=(xr-XS)/cL,
                                 first_above_roundoff_s=float(t[over[0]]) if len(over) else None))
    res['causality'] = caus

    # (3) scattered-field mesh comparisons (Phase 2 defect-induced metric) on the ring
    taper = np.ones(n); m5 = int(round(5e-6/dt)); taper[-m5:] = .5*(1+np.cos(np.pi*np.arange(1, m5+1)/m5))
    scat = {}
    for name in ('Q5-2.5', 'Q5-2.0', 'Q4-2.0'):
        for inc in ('S0', 'A0'):
            d = ring_channels(R_[name, 'defect', inc][0], lab); h = ring_channels(R_[name, 'healthy', inc][0], lab)
            for k in d:
                for fc in FREQS:
                    scat[name, inc, k, fc] = (conv(d[k]*taper, dt, fc), conv(h[k]*taper, dt, fc))
    rows = []
    for coarse, fine in (('Q5-2.5', 'Q5-2.0'), ('Q4-2.0', 'Q5-2.0')):
        for inc in ('S0', 'A0'):
            for fc in FREQS:
                for ch in ('S0', 'A0', 'SH0'):
                    ringmax = max(env(scat[fine, inc, (a, ch), fc][0]-scat[fine, inc, (a, ch), fc][1]).max() for a in ANGLES)
                    for a in ANGLES:
                        if ch == 'SH0' and a in (0, 180): continue
                        dc, hc = scat[coarse, inc, (a, ch), fc]; df, hf = scat[fine, inc, (a, ch), fc]
                        r = defect_induced(t, dc, hc, df, hf, fc, window_end(fc, inc, a))
                        full = float(np.linalg.norm(env(dc-hc)-env(df-hf))/np.linalg.norm(env(df-hf)))
                        rows.append(dict(pair=f'{coarse} vs {fine}', incident=inc, frequency_hz=fc, channel=ch, angle=int(a),
                                         arrival_difference_periods=r.get('arrival_difference_periods'), arrival_pass=r.get('arrival_pass'),
                                         window_end_s=r['window_end_s'], inside=r['direct_packet_inside_window'],
                                         envelope_relative=r['envelope_relative'], phase_periods=r['phase_periods'],
                                         windowed_pass=r['windowed_pass'], full_record_envelope_relative=full,
                                         full_record_peak_relative=float(env((dc-hc)-(df-hf)).max()/ringmax),
                                         fine_peak_over_ring_peak=float(env(df-hf).max()/ringmax)))
    res['scattered_mesh_comparison'] = rows

    # (4) SH0 conversion (each mesh), ring maxima of the scattered envelopes
    conv_rows = []
    for name in ('Q5-2.5', 'Q5-2.0', 'Q4-2.0'):
        for inc in ('S0', 'A0'):
            hin = R_[name, 'healthy', inc][0]; i = lab.index('pre65-top'); j = lab.index('pre65-bot')
            inc_ch = (hin[:, 0, i]+hin[:, 0, j])/2 if inc == 'S0' else (hin[:, 2, i]+hin[:, 2, j])/2
            for fc in FREQS:
                pk = {ch: max(env(scat[name, inc, (a, ch), fc][0]-scat[name, inc, (a, ch), fc][1]).max() for a in ANGLES) for ch in ('S0', 'A0', 'SH0')}
                ainc = float(env(conv(inc_ch, dt, fc)).max())
                conv_rows.append(dict(mesh=name, incident=inc, frequency_hz=fc, incident_peak=ainc,
                                      **{f'{ch}_scattered_peak_over_incident': pk[ch]/ainc for ch in pk},
                                      SH0_over_S0=pk['SH0']/pk['S0'], SH0_over_A0=pk['SH0']/pk['A0']))
    res['sh0_conversion'] = conv_rows

    # (5) healthy: patch-filled vs plain grid (Q5-2.5), relative to the defect signal
    pp = []
    if ('Q5-2.5-plain', 'healthy', 'S0') in R_:
        for inc in ('S0', 'A0'):
            hp = ring_channels(R_['Q5-2.5', 'healthy', inc][0], lab); hq = ring_channels(R_['Q5-2.5-plain', 'healthy', inc][0], lab)
            for fc in FREQS:
                for ch in ('S0', 'A0', 'SH0'):
                    ringmax = max(env(scat['Q5-2.5', inc, (a, ch), fc][0]-scat['Q5-2.5', inc, (a, ch), fc][1]).max() for a in ANGLES)
                    for a in ANGLES:
                        if ch == 'SH0' and a in (0, 180): continue
                        diff = env(conv((hp[a, ch]-hq[a, ch])*taper, dt, fc)).max()
                        dsig = env(scat['Q5-2.5', inc, (a, ch), fc][0]-scat['Q5-2.5', inc, (a, ch), fc][1]).max()
                        pp.append(dict(incident=inc, frequency_hz=fc, channel=ch, angle=int(a), over_defect_signal_here=float(diff/dsig),
                                       over_ring_max_defect_signal=float(diff/ringmax),
                                       over_healthy_here=float(diff/env(conv(hp[a, ch]*taper, dt, fc)).max())))
    res['patch_vs_plain'] = pp

    # (6) linearity: 2 x top-only source == S0 run + A0 run (defect, Q5-2.5), first 8000 steps
    if (out/'lin_defect_top2.npz').exists():
        L, _, _ = load(out, 'lin_defect_top2'); m = len(L); ref = R_['Q5-2.5', 'defect', 'S0'][0][:m]+R_['Q5-2.5', 'defect', 'A0'][0][:m]
        res['linearity'] = dict(steps=m, max_abs_diff_over_max=float(abs(L-ref).max()/abs(ref).max()))
    # (7) symmetry: full-width S0 run vs half model, mirror points, u_y on the plane
    if (out/'sym_defect_S0.npz').exists():
        Fz = np.load(out/'sym_defect_S0.npz'); Fr = Fz['rec']; fl = list(Fz['labels']); m = len(Fr); H = R_['Q5-2.5', 'defect', 'S0'][0][:m]
        common = [l for l in lab]; scale = abs(Fr).max()
        half_vs_full = max(abs(Fr[:, :, fl.index(l)]-H[:, :, lab.index(l)]).max() for l in common)/scale
        mirror = 0.
        for a in ANGLES[1:-1]:
            for s in ('top', 'bot'):
                u, v = Fr[:, :, fl.index(f'ring{a}-{s}')], Fr[:, :, fl.index(f'mring{a}-{s}')]
                mirror = max(mirror, abs(u[:, 0]-v[:, 0]).max(), abs(u[:, 1]+v[:, 1]).max(), abs(u[:, 2]-v[:, 2]).max())
        plane = max(abs(Fr[:, 1, fl.index(l)]).max() for l in fl if l.startswith('plane') or l.startswith('pre') or l.startswith('ring0-') or l.startswith('ring180-'))
        info = json.loads((out/'sym_defect_S0.json').read_text())
        res['symmetry'] = dict(steps=m, full_vs_half_rel=float(half_vs_full), mirror_rel=float(mirror/scale), uy_on_plane_probes_rel=float(plane/scale),
                               uy_on_plane_all_nodes_final_rel=info['final_uy_on_plane_max_m']/info['final_u_max_m'],
                               half_model_uy_on_plane='exactly 0 (constrained)')
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'results.json').write_text(json.dumps(res, indent=1, default=float))
    summarize(res)


def summarize(res):
    import collections
    print('PRE-RECESS (burst, judged 100-300 kHz):')
    for r in res['pre_recess']:
        if r['frequency_hz'] != 'impulse' and r['x_m'] == PRE_X[0]:
            pass
    g = collections.defaultdict(list)
    for r in res['pre_recess']:
        if r['frequency_hz'] != 'impulse': g[r['mesh'], r['incident'], r['frequency_hz']].append(r['max_before_rel'])
    for k, v in g.items(): print('  ', k, f'{max(v):.2e}', 'PASS' if max(v) <= ROUNDOFF else 'FAIL')
    g = collections.defaultdict(list)
    for r in res['scattered_mesh_comparison']: g[r['pair'], r['incident'], r['frequency_hz'], r['channel']].append(r)
    print('SCATTERED (worst over angles):')
    for k, v in g.items():
        app = [r for r in v if r['inside']]
        ar = [abs(r['arrival_difference_periods']) for r in v if r['arrival_difference_periods'] is not None]
        print('  ', k, 'windowed n', len(app), 'env', f"{max([r['envelope_relative'] for r in app], default=float('nan')):.4f}",
              'phase', f"{max([r['phase_periods'] for r in app], default=float('nan')):.4f}", 'arr', f"{max(ar, default=float('nan')):.4f}",
              'full', f"{max(r['full_record_envelope_relative'] for r in v):.4f}", 'pkrel', f"{max(r['full_record_peak_relative'] for r in v):.4f}")
    for r in res['sh0_conversion']: print('  SH0', r['mesh'], r['incident'], int(r['frequency_hz']/1e3), f"{r['SH0_scattered_peak_over_incident']:.4f}", f"{r['SH0_over_S0']:.3f}", f"{r['SH0_over_A0']:.3f}")
    for k in ('linearity', 'symmetry'):
        if k in res: print(k, res[k])


if __name__ == '__main__':
    stage, out = sys.argv[1], Path(sys.argv[2])
    if stage == 'setup': stage_setup(out)
    elif stage == 'run': stage_run(out, sys.argv[3])
    else: stage_analyze(out)
