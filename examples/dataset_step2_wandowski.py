"""Amendment 5, section 2: Wandowski et al. (2025) plate 1, truncated healthy half model with the current dataset solver
(dataset profile, CD, PlateForceSolver), v3 processing with the W4 band, against the raw measured signals.
Spec: docs/dataset-step2-protocol-amendment-5.md section 2 (fixed before any run).

python -m examples.dataset_step2_wandowski data          # hash-check / copy the measured .mat into the worktree outputs
python -m examples.dataset_step2_wandowski checks        # source / sensor functional unit checks (CPU, no run)
python -m examples.dataset_step2_wandowski pilot LF|HF [steps]   # short timed GPU run (memory + ms/step), not judged
python -m examples.dataset_step2_wandowski run LF|HF     # full GPU run (queue tasks wandowski_LF / wandowski_HF)
python -m examples.dataset_step2_wandowski analyse       # comparison (queue task wandowski_analyse)

Sensors are exact linear functionals of the displacement, evaluated each step on the GPU by a small fixed-order block
reduction added here (the traxis solver modules are unchanged): slot k = u^(k+1), as PlateForceSolver's probes.
"""
import gc
import hashlib
import json
import math
import shutil
import stat
import sys
import time
from pathlib import Path

import numpy as np

from examples.dataset_step2_axisym import DOCS, OUT, band_v4, jdump, ram_guard

E_PA, NU, RHO, T = 71e9, .33, 2700., 1e-3
R_ACT = R_PZT = .005; D_SENS = .25; GAUGE = .01
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3)
RUNS = dict(LF=dict(h=3e-3, Lx=.72, Ly=.21, frame=.06, rec=390e-6, freqs=(50e3, 100e3)),
            HF=dict(h=1.875e-3, Lx=.643125, Ly=.1125, frame=.04, rec=220e-6, freqs=(150e3, 200e3, 250e3)))
SENSORS = ('pzt_top', 'pzt_bottom', 'fbg_top', 'fbg_bottom')
SCOPE = dict(fbg_top=0, fbg_bottom=1, pzt_top=2, pzt_bottom=3)
DATA_NAME = 'Alu_1_2FBG_2PZT.mat'
DATA_SHA = '128bf3c84c140147fa8332d94488b67c1e123828e9b1135b761cb8f547d158e6'
DATA = Path('outputs/experimental-validation-20261116/sources')/DATA_NAME
DATA_MAIN = Path('../../outputs/experimental-references/experimental-validation-20261116/sources')/DATA_NAME
WDIR = OUT/'wandowski'
LIMIT = .03; MATCH_FLIGHT = .15; DETECT, PARTNER = .10, .05; FS = 5e6
OLD = dict(
    fbg_A0_flight_commit_1514732={'50': .0063, '100': -.0950, '150': -.0879, '200': .0113, '250': .0019},
    pzt_run010_S0={'50': .0128, '100': .0543, '150': .0128, '200': .0370, '250': .0122},
    pzt_run010_A0={'50': .0196, '100': .0241, '150': 'candidate only', '200': 'candidate only', '250': 'candidate only'},
    note='magnitudes as reported (docs/validation-literature.md 5.3, docs/experimental-five-results-20261116.md); run-010 signs as stored there')

_SENS = r'''
extern "C" __global__ void sens(const double* u, const long long* ptr, const long long* idx, const double* w, int nsens,
                                double* out, const long long* ctr, long long steps) {
    __shared__ double buf[256];
    int s = blockIdx.x; double acc = 0.;
    for (long long j = ptr[s] + threadIdx.x; j < ptr[s+1]; j += 256) acc = __dadd_rn(acc, __dmul_rn(w[j], u[idx[j]]));
    buf[threadIdx.x] = acc; __syncthreads();
    for (int k = 128; k > 0; k >>= 1) { if (threadIdx.x < k) buf[threadIdx.x] = __dadd_rn(buf[threadIdx.x], buf[threadIdx.x+k]); __syncthreads(); }
    long long c = *ctr; if (threadIdx.x == 0 && c < steps) out[c*nsens + s] = buf[0];
}
'''


def material():
    from traxis.config import Material
    return Material(young_pa=E_PA, poisson=NU, density_kg_m3=RHO)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def data():
    """The measured .mat in the worktree outputs (copied read-only from the main checkout if missing), hash-checked."""
    if not DATA.exists():
        if not DATA_MAIN.exists(): raise FileNotFoundError(f'{DATA_NAME} not found at {DATA} or {DATA_MAIN}')
        if sha256(DATA_MAIN) != DATA_SHA: raise ValueError('source .mat hash mismatch')
        DATA.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(DATA_MAIN, DATA); DATA.chmod(stat.S_IREAD)
    if sha256(DATA) != DATA_SHA: raise ValueError(f'{DATA} hash mismatch')
    return DATA


def record(f):
    from scipy.io import loadmat
    rows = [r for r in loadmat(data(), simplify_cells=True)['Alu_1_2FBG_2PZT'] if r['centerFreq'] == f]
    if len(rows) != 1: raise KeyError(f'{len(rows)} rows at {f}')
    r = rows[0]
    if r['numCycles'] != 5 or r['sampleRate'] != FS: raise ValueError('unexpected burst / sample rate')
    return np.asarray(r['nifgen_avg_waveform_ch1'], float), np.asarray(r['niscope_avg_waveform'], float)


def velocities(f):
    from traxis.dispersion import mode_velocity
    return {m: mode_velocity(f, T, m, material()).group_m_s for m in ('S0', 'A0')}


def interval(f, mode):
    """Theory-centred interval (amendment 5): t_c = 250 mm / c_g + T_b/2, [t_c - T_b, t_c + T_b]; S0 ends <= 750 mm / c_g."""
    cg = velocities(f)[mode]; Tb = 5/f; tc = D_SENS/cg+Tb/2; a, b = max(0., tc-Tb), tc+Tb
    if mode == 'S0': b = min(b, .75/cg)
    return a, b, cg, Tb


# ------------------------------------------------------------------------------------------------ mesh, source, sensors
def geometry(run):
    c = RUNS[run]; ze = [0., T/2, T]; xa = c['Lx']/2
    return c, ze, xa


def build(run):
    from examples.dataset_step2b_accuracy import layered_slab
    c, ze, xa = geometry(run); return layered_slab(c['Lx'], c['Ly'], c['h'], ze)


def point_weights(mesh, run, p):
    """{scalar node: N_node(p)} of the Q5 field at point p (the element containing p; on an element boundary either side
    gives the same continuous field)."""
    from examples.dataset_step2b_r1s import lagrange
    from traxis.layout_slab import _gll
    c, ze, _ = geometry(run); g = _gll(); h = c['h']; ze = np.asarray(ze)
    nx, ny, nl = round(c['Lx']/h), round(c['Ly']/h), len(ze)-1
    i = min(int(math.floor(p[0]/h+1e-12)), nx-1); j = min(int(math.floor(p[1]/h+1e-12)), ny-1)
    k = max(min(int(np.searchsorted(ze, p[2]+1e-15)-1), nl-1), 0)
    lx = lagrange(g, (p[0]-i*h)/h); ly = lagrange(g, (p[1]-j*h)/h); lz = lagrange(g, (p[2]-ze[k])/(ze[k+1]-ze[k]))
    e = (i*ny+j)*nl+k; nodes = mesh.elements[e]; Xe = mesh.X[e]; out = {}
    for a in range(6):
        for b in range(6):
            for cc in range(6):
                v = lx[a]*ly[b]*lz[cc]
                if abs(v) < 1e-14: continue
                loc = (a*6+b)*6+cc
                if not np.allclose(Xe[loc], [i*h+h*g[a], j*h+h*g[b], ze[k]+(ze[k+1]-ze[k])*g[cc]], atol=1e-12): raise RuntimeError('node order')
                out[int(nodes[loc])] = out.get(int(nodes[loc]), 0.)+v
    return out


def rim_quadrature(run, centre, radius, q=24):
    """Gauss points on the half circle 0 <= theta <= pi (half model, y >= 0), split where the circle crosses element edges."""
    from numpy.polynomial.legendre import leggauss
    c, _, _ = geometry(run); h = c['h']; cuts = {0., math.pi}
    for xl in np.arange(math.ceil((centre[0]-radius)/h), math.floor((centre[0]+radius)/h)+1)*h:
        r_ = (xl-centre[0])/radius
        if -1 < r_ < 1: cuts.add(math.acos(r_))
    for yl in np.arange(1, math.floor((centre[1]+radius)/h)+1)*h:
        r_ = (yl-centre[1])/radius
        if 0 < r_ < 1: cuts.update((math.asin(r_), math.pi-math.asin(r_)))
    cuts = sorted(cuts); xg, wg = leggauss(q); th, w = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        th.append((xg+1)*(b-a)/2+a); w.append(wg*(b-a)/2*radius)
    return np.concatenate(th), np.concatenate(w)


def _accumulate(mesh, run, terms):
    """terms: iterable of (point, component, weight) -> {dof: weight} with dof = component * ns + node."""
    ns = len(mesh.points); out = {}
    for p, comp, wt in terms:
        for node, v in point_weights(mesh, run, p).items():
            d = comp*ns+node; out[d] = out.get(d, 0.)+v*wt
    return out


def source(mesh, run, fixed):
    """Ideal radial rim traction, 1 N/m, top surface, r = 5 mm about the actuator centre (half circle; consistent load)."""
    _, _, xa = geometry(run); th, w = rim_quadrature(run, (xa, 0.), R_ACT); terms = []
    for t_, w_ in zip(th, w):
        p = (xa+R_ACT*math.cos(t_), R_ACT*math.sin(t_), T); terms += [(p, 0, w_*math.cos(t_)), (p, 1, w_*math.sin(t_))]
    F = _accumulate(mesh, run, terms); idx = np.array(sorted(F), np.int64); wv = np.array([F[k] for k in idx])
    keep = ~np.asarray(fixed, bool)[idx] & (np.abs(wv) > 0); return idx[keep], wv[keep]


def sensors(mesh, run):
    """CSR rows (ptr, idx, w) of the four sensor functionals, order SENSORS.
    PZT: half-rim integral of u.n ds about (xa + 250 mm, 0) at z = T / 0 (= area integral of in-plane div u, half disc).
    FBG: [u_x(x + 5 mm) - u_x(x - 5 mm)] / 10 mm at (xa - 250 mm, 0), z = T / 0."""
    _, _, xa = geometry(run); xp, xf = xa+D_SENS, xa-D_SENS; rows = []
    th, w = rim_quadrature(run, (xp, 0.), R_PZT)
    for z in (T, 0.):
        terms = []
        for t_, w_ in zip(th, w):
            p = (xp+R_PZT*math.cos(t_), R_PZT*math.sin(t_), z); terms += [(p, 0, w_*math.cos(t_)), (p, 1, w_*math.sin(t_))]
        rows.append(_accumulate(mesh, run, terms))
    for z in (T, 0.):
        rows.append(_accumulate(mesh, run, [((xf+GAUGE/2, 0., z), 0, 1/GAUGE), ((xf-GAUGE/2, 0., z), 0, -1/GAUGE)]))
    ptr = np.cumsum([0]+[len(r) for r in rows]).astype(np.int64)
    idx = np.concatenate([np.array(sorted(r), np.int64) for r in rows]); wv = np.concatenate([np.array([r[k] for k in sorted(r)]) for r in rows])
    return ptr, idx, wv


def unit_checks(run):
    """Exact checks on Q5-representable fields: source moments, PZT functional on u = (x - xp, y, 0), FBG on u_x = x."""
    mesh = build(run); ns = len(mesh.points); P = mesh.points; _, _, xa = geometry(run)
    fixed = np.zeros(3*ns, bool); fixed[ns+np.flatnonzero(abs(P[:, 1]) < 1e-12)] = True
    idx, w = source(mesh, run, fixed); comp, node = idx//ns, idx % ns
    fx, fy = comp == 0, comp == 1
    out = dict(source_dofs=len(idx), sum_Fx=float(w[fx].sum()), sum_Fx_expected=0.,
               moment_xx=float((w[fx]*(P[node[fx], 0]-xa)).sum()), moment_xx_expected=math.pi*R_ACT**2/2,
               sum_Fy_free=float(w[fy].sum()), sum_Fy_expected_before_drop=2*R_ACT)
    ptr, sidx, sw = sensors(mesh, run); sc, sn = sidx//ns, sidx % ns
    u = np.zeros(len(sidx)); xp = xa+D_SENS
    u[sc == 0] = P[sn[sc == 0], 0]-xp; u[sc == 1] = P[sn[sc == 1], 1]
    vals = [float((sw[ptr[s]:ptr[s+1]]*u[ptr[s]:ptr[s+1]]).sum()) for s in range(2)]
    ux = np.where(sc == 0, P[sn, 0], 0.); vals += [float((sw[ptr[s]:ptr[s+1]]*ux[ptr[s]:ptr[s+1]]).sum()) for s in (2, 3)]
    out.update(pzt_divergence_test=vals[:2], pzt_expected=math.pi*R_PZT**2, fbg_strain_test=vals[2:], fbg_expected=1.,
               sensor_entries=[int(ptr[s+1]-ptr[s]) for s in range(4)])
    out['passed'] = bool(abs(out['sum_Fx']) < 1e-12 and abs(out['moment_xx']/out['moment_xx_expected']-1) < 1e-9
                         and all(abs(v/out['pzt_expected']-1) < 1e-9 for v in vals[:2]) and all(abs(v-1) < 1e-9 for v in vals[2:]))
    return out


# ------------------------------------------------------------------------------------------------ GPU run
def _solver_class():
    from traxis.q5_force_source import PlateForceSolver

    class SensorSolver(PlateForceSolver):
        """PlateForceSolver + per-step sensor functionals (fixed-order block reduction, CUDA-graph capturable)."""

        def attach(self, ptr, idx, w, steps):
            cp = self.cp; self.k_sens = cp.RawModule(code=_SENS).get_function('sens')
            self.S = dict(ptr=cp.asarray(ptr), idx=cp.asarray(idx), w=cp.asarray(w), n=len(ptr)-1, steps=steps,
                          out=cp.zeros(steps*(len(ptr)-1)))

        def _step(self, u, uo, un, r):
            R = self.R; S = self.S; n = self.n
            self.plate.apply(u, r, -1., n)
            m = R['m']; self.k_force(((m+255)//256,), (256,), (R['idx'], R['w'], np.int32(m), r, R['sig'], self.ctr))
            self.cd(r, self.Dinv, u, uo, R['c'], self.keep, R['dt2'], un)
            self.k_sens((S['n'],), (256,), (un, S['ptr'], S['idx'], S['w'], np.int32(S['n']), S['out'], self.ctr, np.int64(S['steps'])))
            self.k_tick((1,), (32,), (self.ctr,))
    return SensorSolver


def run(which, steps_override=None):
    import cupy as cp
    from examples.q5_plate8_protocol import dataset_config
    from traxis.layout_slab import frame_eta, host_system
    from traxis.peak_monitor import PeakMonitor
    pilot = steps_override is not None
    WDIR.mkdir(parents=True, exist_ok=True); path = WDIR/(f'pilot_{which}.npz' if pilot else f'{which}.npz')
    if path.exists() and not pilot: print('skip', path); return
    c, ze, xa = geometry(which); nx, ny = round(c['Lx']/c['h']), round(c['Ly']/c['h']); dofs = 3*(5*nx+1)*(5*ny+1)*11
    need = dofs*260+.3e9; free = ram_guard(need)
    print(f'RAM GUARD wandowski-{which}: {dofs/1e6:.1f} M DOFs, need {(need+1.5e9)/1e9:.1f} GB, have {free/1e9:.1f} GB', flush=True)
    gfree, gtot = cp.cuda.runtime.memGetInfo(); gneed = dofs*260
    if gfree < gneed: raise MemoryError(f'GPU guard: need ~{gneed/1e9:.1f} GB, free {gfree/1e9:.1f} GB')
    for f in c['freqs']:
        for mode in ('S0', 'A0'):
            if interval(f, mode)[1]+50e-6 > c['rec']+1e-12: raise ValueError(f'record {c["rec"]*1e6:.0f} us too short for {mode} at {f/1e3:g} kHz')
    t0 = time.perf_counter(); m = material(); cfg = dataset_config()
    with PeakMonitor() as mon:
        mesh = build(which); base, fixed, info = host_system(mesh, m, defect=False, deterministic=True)
        eta = frame_eta(mesh.points, c['Lx'], c['Ly'], c['frame']); idx, w = source(mesh, which, fixed); ptr, sidx, sw = sensors(mesh, which)
        dt = .9*base.stable_dt_s; steps = steps_override or math.ceil(c['rec']/dt)
        est = steps*dofs*.36e-9
        print(f'ESTIMATE wandowski-{which}: {dofs:,} DOFs, dt {dt*1e9:.4f} ns, {steps} steps, ~{est:.0f} s', flush=True)
        base.stiffness = None; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        solver = _solver_class()(cfg, mesh, m, base, fixed, eta, defect=False); solver.attach(ptr, sidx, sw, steps)
        del mesh; gc.collect()
        imp = np.zeros(steps); imp[0] = 1.
        r = solver.run(dt, idx, w, imp, steps, probes=np.zeros(0, np.int64),
                       progress=lambda d, t, e: print(f'  step {d}/{t}, {e:.0f} s', flush=True))
        rec = cp.asnumpy(solver.S['out']).reshape(steps, 4); del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta = dict(run=which, spec=c, dt_s=dt, steps=steps, source_dofs=len(idx), sensors=list(SENSORS), info=info,
                host_stable_dt_s=float(info['host_dt_s']), **r.metadata, **mon.peaks(), total_s=time.perf_counter()-t0, pilot=pilot)
    if not np.isfinite(rec).all(): raise FloatingPointError('non-finite sensor record')
    np.savez(path, rec=rec, dt=dt); jdump(path.with_suffix('.json'), meta)
    print(f"DONE wandowski-{which}: {r.wall_s:.0f} s ({r.metadata['s_per_step']*1e3:.2f} ms/step), "
          f"precision {r.metadata['solver']['plate_precision_used']}, peak RSS {meta.get('peak_rss_bytes', 0)/1e9:.2f} GB, "
          f"device {meta.get('peak_device_used_bytes', 0)/1e9:.2f} GB", flush=True)
    return meta


# ------------------------------------------------------------------------------------------------ analysis
def model_signals(f, drive):
    """Model sensor signals on the 5 MHz grid: W4 on the full impulse record, linear interpolation, convolution with the
    recorded drive (exact discrete convolution of band-limited signals)."""
    from scipy.signal import fftconvolve
    which = next(k for k, v in RUNS.items() if f in v['freqs']); z = np.load(WDIR/f'{which}.npz'); dt = float(z['dt'])
    rec = band_v4(z['rec'], dt); tm = np.r_[0., (np.arange(len(rec))+1)*dt]; rec = np.vstack([np.zeros((1, 4)), rec])
    n = int(math.floor(tm[-1]*FS)); t5 = np.arange(n+1)/FS
    h5 = np.stack([np.interp(t5, tm, rec[:, s]) for s in range(4)], axis=1)
    y = np.stack([fftconvolve(h5[:, s], drive)[:len(t5)]/FS for s in range(4)], axis=1)
    return t5, dict(zip(SENSORS, y.T))


def modes(sig, kind):
    return dict(S0=(sig[f'{kind}_top']+sig[f'{kind}_bottom'])/2, A0=(sig[f'{kind}_top']-sig[f'{kind}_bottom'])/2)


def _packets(t, y, f, iv, level):
    from traxis.mesh_pass_metrics import band_limit
    from traxis.modal_adaptive import analytic_envelope, packets
    e = analytic_envelope(band_limit(t, y, f))
    return [p for p in packets(t, None, interval=iv, relative_height=level, envelope=e) if not p['clipped'] and p['status'] == 'interior_peak'], e


def arrival(t, sim, meas, f, iv, Tb):
    """Packet rule of amendment 5 + tallest-peak alongside. Error = (t_sim - t_meas) / (t_meas - T_b / 2)."""
    ms, _ = _packets(t, meas, f, iv, DETECT); mc, _ = _packets(t, meas, f, iv, PARTNER); sc, _ = _packets(t, sim, f, iv, PARTNER)
    out = dict(interval_s=list(iv))
    if not ms: out.update(status='UNRESOLVED', reason='no interior measured packet >= 0.10')
    else:
        pm = min(ms, key=lambda p: p['time_s']); fl = pm['time_s']-Tb/2
        near = lambda p, pool: min(pool, key=lambda q: abs(q['time_s']-p['time_s']), default=None)
        ps = near(pm, sc); back = near(ps, mc) if ps is not None else None
        ok = ps is not None and back is not None and abs(back['time_s']-pm['time_s']) < 1e-15 and abs(ps['time_s']-pm['time_s']) <= MATCH_FLIGHT*fl
        out.update(meas_packet_s=pm['time_s'], meas_flight_s=fl, meas_group_m_s=D_SENS/fl, meas_rel_amp=pm['relative_amplitude'])
        if not ok: out.update(status='UNRESOLVED', reason='no mutual-nearest simulated packet within 0.15 flight',
                              nearest_sim_s=None if ps is None else ps['time_s'])
        else:
            err = (ps['time_s']-pm['time_s'])/fl
            out.update(sim_packet_s=ps['time_s'], sim_flight_s=ps['time_s']-Tb/2, error=err, status='PASS' if abs(err) <= LIMIT else 'FAIL')
    return out


def tallest(t, sim, meas, f, win, Tb):
    from traxis.mesh_pass_metrics import band_limit
    from traxis.modal_adaptive import analytic_envelope
    from traxis.modal_arrival import subsample_peak
    r = {}
    for k, y in (('sim', sim), ('meas', meas)):
        p = subsample_peak(t, analytic_envelope(band_limit(t, y, f)), interval=win); r[k] = p['time_s']; r[f'{k}_status'] = p['status']
    if r['sim'] is not None and r['meas'] is not None: r['error'] = (r['sim']-r['meas'])/(r['meas']-Tb/2)
    r['window_s'] = list(win); return r


def shape_info(t, sim, meas, f, iv, Tb):
    """Information only: phase difference at f (periods, wrapped), zero-lag normalised correlation, max normalised
    cross-correlation within +/- T_b/2 and its lag (periods; positive = simulated later)."""
    from scipy.signal.windows import tukey
    sel = (t >= iv[0]) & (t <= iv[1]); w = tukey(int(sel.sum()), .2); a, b = sim[sel]*w, meas[sel]*w; ts = t[sel]
    ph = np.angle(np.sum(a*np.exp(-2j*np.pi*f*ts))*np.conj(np.sum(b*np.exp(-2j*np.pi*f*ts))))/(2*np.pi)
    ph = float(ph-1 if ph > .5 else ph)
    na, nb = np.linalg.norm(a), np.linalg.norm(b); L = int(round(Tb/2*FS)); best = (-2., 0)
    for k in range(-L, L+1):
        v = float(np.dot(a[max(k, 0):len(a)+min(k, 0)], b[max(-k, 0):len(b)+min(-k, 0)])/(na*nb))
        if v > best[0]: best = (v, k)
    return dict(phase_diff_periods=ph, corr_zero_lag=float(np.dot(a, b)/(na*nb)), xcorr_max=best[0], xcorr_lag_periods=best[1]/FS*f)


def analyse():
    rows = []
    for f in FREQS:
        drive, scope = record(f); tm_ = np.arange(len(scope))/FS
        meas = {s: band_v4(scope[:, SCOPE[s]], 1/FS) for s in SENSORS}
        t5, sim = model_signals(f, drive); n = len(t5); meas = {k: v[:n] for k, v in meas.items()}
        for kind in ('pzt', 'fbg'):
            ms_, ss_ = modes(meas, kind), modes(sim, kind)
            for mode in ('S0', 'A0'):
                a, b, cg, Tb = interval(f, mode); iv = (a, b)
                row = arrival(t5, ss_[mode], ms_[mode], f, iv, Tb)
                win = (D_SENS/cg, min(D_SENS/cg+Tb, b))
                row.update(sensor=kind.upper(), mode=mode, f_khz=f/1e3, cg_theory_m_s=cg, Tb_s=Tb,
                           tallest_peak=tallest(t5, ss_[mode], ms_[mode], f, win, Tb), shape=shape_info(t5, ss_[mode], ms_[mode], f, iv, Tb))
                rows.append(row)
                print(f"{kind.upper()} {mode} {f/1e3:5.0f} kHz: {row['status']:10s} err {row.get('error', float('nan'))*100:+6.2f}%  "
                      f"tallest {row['tallest_peak'].get('error', float('nan'))*100:+6.2f}%  phase {row['shape']['phase_diff_periods']:+.3f} per  "
                      f"corr {row['shape']['corr_zero_lag']:+.3f} / max {row['shape']['xcorr_max']:+.3f}", flush=True)
    judged = rows; n_pass = sum(r['status'] == 'PASS' for r in judged)
    out = dict(spec='docs/dataset-step2-protocol-amendment-5.md section 2', limit=LIMIT, data_file=DATA_NAME, data_sha256=DATA_SHA,
               runs={k: json.loads((WDIR/f'{k}.json').read_text()) for k in RUNS}, rows=rows, old_errors=OLD,
               summary=dict(rows=len(judged), PASS=n_pass, FAIL=sum(r['status'] == 'FAIL' for r in judged),
                            UNRESOLVED=sum(r['status'] == 'UNRESOLVED' for r in judged)))
    for k in out['runs']: out['runs'][k].pop('info', None)
    jdump(DOCS/'wandowski_dataset_profile.json', out); print('SUMMARY', out['summary']); return out


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'data': print(data(), 'OK', DATA_SHA)
    elif cmd == 'checks':
        res = {r: unit_checks(r) for r in RUNS}; print(json.dumps(res, indent=1)); WDIR.mkdir(parents=True, exist_ok=True)
        jdump(DOCS/'wandowski_unit_checks.json', res)
        if not all(v['passed'] for v in res.values()): raise SystemExit('unit checks FAILED')
    elif cmd == 'pilot': run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 3000)
    elif cmd == 'run': run(sys.argv[2])
    elif cmd == 'analyse': analyse()
    else: raise SystemExit(__doc__)
