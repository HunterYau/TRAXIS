"""Literature validation, Stage 1, Diligent (2003) ch. 5 / Fig. 5.11: S0 reflection from 50 % deep flat-bottom holes.

Solver: SolverConfig(time_scheme='cd') (no 'dataset' profile exists) through traxis.q5_force_source.PlateForceSolver (new,
off by default): bare Q5 plate, radial body-force disc source uniform through the thickness (near-pure S0, EMAT stand-in;
see that module for why the source radius cancels in the reflected / incident ratio). Half model (u_y = 0 on y = 0),
absorbing frame 40 mm on x = 0, x = Lx, y = Ly. Plate: configs/validation-literature/materials/diligent2003-aluminium.json.
Signals: S0 channel = (u_x top + u_x bottom)/2 on the axis (removes A0 exactly by mid-plane antisymmetry, as Diligent's
mid-thickness FE monitor); u_x top (EMAT-like surface) reported as a variant. Every metric uses 5-cycle Hann bursts
convolved with the impulse response (band-limited rule); never the raw impulse response.

python -m examples.validation_literature_diligent plan | run CASE | analyze-width | analyze
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path('outputs/validation-literature/diligent'); DOCS = Path('docs/research-results/validation-literature/diligent')
MATERIAL = 'configs/validation-literature/materials/diligent2003-aluminium.json'
W = .04                      # absorbing frame width (qualified 40 mm)
SRC_R = .004                 # source disc radius (k a <= 1.6 at 340 kHz in 3 mm)
NS_PER_DOF_STEP = .36e-9; MS_FIXED = .5

# ---------------------------------------------------------------------------------------------------- frame-width check
# Healthy 3 mm plate, coarse h 3 mm (S0 only: the source excites no A0; S0 lambda >= 15.7 mm -> >= 5.2 cells), source at
# x = 63 mm, axis probes every 24 mm from 51 to 699 mm. Two free half-widths (Ly - W): 41 mm and 161 mm.
WIDTH = {f'WIDTH-{tag}': dict(T=.003, h=.003, Lx=.81, Ly=ly, xs=.063, hole=None, record_s=190e-6,
                              axis=[.063+d*1e-3 for d in range(51, 700, 24)])
         for tag, ly in (('041', .081), ('161', .201))}
CASES = dict(WIDTH)

# ---------------------------------------------------------------------------------------------------- experiment geometry
# Diligent p. 94: emitter d_e from the hole's leading edge, receiver d_r further away (same side); 3 mm plates, 50 % deep
# flat-bottom holes (bottom face). h 2.25 mm = lambda_A0(340 kHz)/3.07 (standard: <= /3.04); every patch cell <= 2.25 mm.
# Axis: receiver x_r = 54 mm, hole centre on the grid; free half-width 162.5 mm (RAM-limited; see width check).
H_EXP, LX_EXP, LY_EXP, REC_EXP = .00225, .5895, .2025, 190e-6
PATCH_EXP = {30: dict(P=.0225, n_in=4, n_out=9, a_frac=.55), 40: dict(P=.027, n_in=7, n_out=9, a_frac=.5),
             50: dict(P=.0315, n_in=7, n_out=9, a_frac=.55)}
GEOM_EXP = {50: (.125, .300), 40: (.130, .300), 30: (.140, .250)}          # (d_e, d_r), p. 94


def exp_case(D, defect, depth=.5):
    d_e, d_r = GEOM_EXP[D]; xr = .054; xs = xr+d_r; xe = xs+d_e; xc = round((xe+D/2e3)/H_EXP)*H_EXP
    if abs(xc-(xe+D/2e3)) > 1e-9: raise ValueError('hole centre not on the grid')
    tag = f'EXP-D{D}' + ('' if depth == .5 else f'-depth{round(depth*100)}')
    axis = [xr]+[xr+k*H_EXP for k in (-4, -3, -2, -1, 1, 2, 3, 4)]+[xe]+[xs-r for r in (.06, .12, .18, .24)]
    return tag+('-D' if defect else '-H'), dict(T=.003, h=H_EXP, Lx=LX_EXP, Ly=LY_EXP, xs=xs, record_s=REC_EXP, defect=defect,
        hole=dict(D=D/1e3, depth=depth, xc=xc, **PATCH_EXP[D]), axis=axis, xr=xr, xe=xe, d_e=d_e, d_r=d_r,
        **({'dt_from': tag+'-H'} if defect else {}))


for D in (30, 40, 50):
    for dfc in (False, True): k, v = exp_case(D, dfc); CASES[k] = v
for dep in (.45, .55):                                                      # sensitivity: hole depth (D50)
    for dfc in (False, True): k, v = exp_case(50, dfc, dep); CASES[k] = v

# ---------------------------------------------------------------------------------------------------- Diligent's own FE geometry
# p. 90, 98, 101: 5 mm plate, S0 from a 120 mm diameter ring source whose edge is 960 mm from the hole's leading edge
# (stand-in: the radial disc at the ring centre, 1020 mm from the edge; the outgoing field is the same Hankel wave),
# receiver (mid-thickness u_x) 425 mm from the hole edge between source and hole. h 3.75 mm = lambda_A0(200 kHz)/3.11.
H_FE, LX_FE, LY_FE, REC_FE = .00375, 1.23, .27, 440e-6
PATCH_FE = {30: dict(P=.0225, n_in=2, n_out=5, a_frac=.55), 36: dict(P=.02625, n_in=2, n_out=5, a_frac=.6),
            50: dict(P=.03375, n_in=3, n_out=6, a_frac=.55), 57: dict(P=.04125, n_in=3, n_out=8, a_frac=.6),
            60: dict(P=.04125, n_in=4, n_out=8, a_frac=.55), 66: dict(P=.045, n_in=4, n_out=8, a_frac=.55),
            72: dict(P=.04875, n_in=5, n_out=9, a_frac=.55)}
for D in PATCH_FE:
    xc = round((.07+1.02+D/2e3)/H_FE)*H_FE; xs = xc-D/2e3-1.02
    CASES[f'FE-D{D}'] = dict(T=.005, h=H_FE, Lx=LX_FE, Ly=LY_FE, xs=xs, record_s=REC_FE, defect=True,
                             hole=dict(D=D/1e3, depth=.5, xc=xc, **PATCH_FE[D]), axis=[xs+.595], xr=xs+.595, xe=xc-D/2e3)
CASES['FE-H'] = dict(T=.005, h=H_FE, Lx=LX_FE, Ly=LY_FE, xs=.07, record_s=REC_FE, defect=False, hole=None,
                     axis=[.07+r for r in [.06, .123]+[i*.05 for i in range(3, 23)]], xr=.07+.595)


def material():
    from traxis.material_config import plate_material
    return plate_material(MATERIAL)


def node(points, x, y, z, tol=None):
    k = int(np.argmin(np.linalg.norm(points-np.array([x, y, z]), axis=1)))
    if tol is not None and np.linalg.norm(points[k]-np.array([x, y, z])) > tol: raise ValueError(f'no node near {(x, y, z)}')
    return k


def build(name):
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    c = CASES[name]; m, minfo = material()
    rec = None
    if c['hole'] is not None:
        hd = c['hole']; rec = dict(c=(hd['xc'], 0.), R=hd['D']/2, depth=hd['depth']*c['T'], P=hd['P'], n_in=hd['n_in'], n_out=hd['n_out'],
                                   a_frac=hd.get('a_frac', .55))
    mesh = build_mesh(c['Lx'], c['Ly'], c['h'], c['T'], recess=rec)
    defect = bool(c.get('defect', False))
    base, fixed, info = host_system(mesh, m, defect=defect, deterministic=True)
    eta = frame_eta(mesh.points, c['Lx'], c['Ly'], W)
    probes, where = [], []
    for x in c['axis']:
        for z in (c['T'], 0.):
            k = node(mesh.points, x, 0., z); probes.append(k); where.append(mesh.points[k].tolist())
    if max(abs(p[0]-x) for p, x in zip(where[::2], c['axis'])) > c['h']/2: raise ValueError('axis probe too far from its target')
    from traxis.q5_force_source import radial_disc_force
    idx, w = radial_disc_force(mesh, base.mass_diagonal, fixed, (c['xs'], 0.), SRC_R)
    info.update(material=minfo, probes_xyz=where, force_dofs=int(len(idx)), recess_elements=int(mesh.recess_elements.sum()))
    return mesh, m, base, fixed, eta, idx, w, np.array(probes), info


def estimate(dofs, dt, record_s):
    steps = math.ceil(record_s/dt); return steps, steps*(dofs*NS_PER_DOF_STEP+MS_FIXED*1e-3)


def run(name):
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_force_source import PlateForceSolver
    from traxis.q5_solver import SolverConfig
    OUT.mkdir(parents=True, exist_ok=True); path = OUT/f'{name}.npz'
    if path.exists(): print('SKIP', name, path); return
    c = CASES[name]; cfg = SolverConfig(time_scheme='cd'); t0 = time.perf_counter()
    nx, ny = round(c['Lx']/c['h']), round(c['Ly']/c['h']); dofs = 33*(5*nx+1)*(5*ny+1)
    need = dofs*260+.3e9+1.5e9; free = psutil.virtual_memory().available          # peak 260 B/DOF + 0.3 GB (measured 244-251 B/DOF here)
    print(f'RAM GUARD {name}: ~{dofs/1e6:.1f} M DOFs, need {need/1e9:.1f} GB available, have {free/1e9:.1f} GB', flush=True)
    if free < need: raise RuntimeError('RAM guard: not enough available memory')
    with PeakMonitor() as mon:
        mesh, m, base, fixed, eta, idx, w, probes, info = build(name)
        dt = c['dt_from'] if 'dt_from' in c else None
        if isinstance(dt, str): dt = json.loads((OUT/f'{dt}.json').read_text())['dt_s']
        dt = dt or .9*base.stable_dt_s
        steps, est = estimate(3*len(mesh.points), dt, c['record_s'])
        print(f"ESTIMATE {name}: {3*len(mesh.points):,} DOFs, dt {dt*1e9:.3f} ns (host stable {base.stable_dt_s*1e9:.3f}), {steps} steps, "
              f"~{est:.0f} s, free RAM {psutil.virtual_memory().available/1e9:.1f} GB, build {time.perf_counter()-t0:.0f} s", flush=True)
        if est > 600: raise RuntimeError(f'{name}: projected over the 10 min limit')
        solver = PlateForceSolver(cfg, mesh, m, base, fixed, eta, defect=bool(c.get('defect', False)))
        del mesh; gc.collect()
        def progress(done, total, el): print(f'  {name}: step {done}/{total} ({100*done/total:.0f} %), {el:.0f} s, ETA {el/done*(total-done):.0f} s', flush=True)
        imp = np.zeros(steps); imp[0] = 1.
        r = solver.run(dt, idx, w, imp, steps, probes=probes, progress=progress)
        del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta = dict(case=name, spec={k: v for k, v in c.items()}, dt_s=dt, steps=steps, info=info, **r.metadata, **mon.peaks(),
                total_s=time.perf_counter()-t0)
    np.savez(path, disp=r.disp, dt=dt)
    (OUT/f'{name}.json').write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))
    print('DONE', name, f"{r.wall_s:.0f} s ({r.metadata['s_per_step']*1e3:.3f} ms/step), precision {r.metadata['solver']['plate_precision_used']}, "
          f"RSS {meta['peak_rss_bytes']/1e9:.2f} GB, device {meta['peak_device_used_bytes']/1e9:.2f} GB", flush=True)


# ---------------------------------------------------------------------------------------------------- signal processing
def burst(t, fc, cycles=5):
    Tb = cycles/fc; ins = (t >= 0) & (t <= Tb)
    return np.where(ins, np.sin(np.pi*t/Tb)**2*np.sin(2*np.pi*fc*t), 0.)


def burst_response(y, dt, fc, n_out=None):
    """Impulse response y (slot k = time (k+1) dt) convolved with the 5-cycle Hann burst; 5 us end taper."""
    from scipy.signal import fftconvolve
    n = len(y); m = int(round(5e-6/dt)); taper = np.ones(n); taper[-m:] = .5*(1+np.cos(np.pi*np.arange(1, m+1)/m))
    N = n_out or n; t = (np.arange(N)+1)*dt
    return t, fftconvolve(y*taper, burst(np.arange(N)*dt, fc))[:N]*dt


def spectral(t, y, f):
    return complex(np.sum(y*np.exp(-2j*np.pi*f*t))*(t[1]-t[0]))


def s0_channel(disp, j, variant='mid'):
    top, bot = disp[:, 0, 2*j], disp[:, 0, 2*j+1]
    return (top+bot)/2 if variant == 'mid' else top


def hankel_amp(k, r):
    from scipy.special import hankel1
    return abs(hankel1(1, k*r))


def analyze_width():
    from traxis.dispersion import mode_velocity
    m, _ = material(); res = {}
    for name in WIDTH:
        d = np.load(OUT/f'{name}.npz'); meta = json.loads((OUT/f'{name}.json').read_text()); dt = float(d['dt'])
        xs = np.array([p[0] for p in meta['info']['probes_xyz'][::2]]); r = xs-CASES[name]['xs']; rows = {}
        for fc in (120e3, 150e3, 190e3, 220e3, 270e3, 340e3):
            k = 2*np.pi*fc/mode_velocity(fc, .003, 'S0', m).phase_m_s
            amp = np.array([abs(spectral(*burst_response(s0_channel(d['disp'], j), dt, fc), fc)) for j in range(len(xs))])
            norm = amp/hankel_amp(k, r); ref = norm[np.argmin(abs(r-.123))]
            rows[f'{fc/1e3:.0f}'] = dict(r_mm=(r*1e3).round(1).tolist(), amp_over_hankel_rel_r123=(norm/ref).round(4).tolist())
        res[name] = rows
    a, b = res['WIDTH-041'], res['WIDTH-161']; summ = {}
    for fc in a:
        ra, rb = np.array(a[fc]['amp_over_hankel_rel_r123']), np.array(b[fc]['amp_over_hankel_rel_r123'])
        summ[fc] = dict(max_dev_from_hankel_041=float(abs(ra-1).max()), max_dev_from_hankel_161=float(abs(rb-1).max()),
                        max_diff_041_vs_161=float(abs(ra/rb-1).max()))
        print(fc, 'kHz', {k: round(v, 4) for k, v in summ[fc].items()})
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'width_check.json').write_text(json.dumps(dict(summary=summ, rows=res), indent=1))


# ---------------------------------------------------------------------------------------------------- main analysis
EXP_FC = (150e3, 190e3, 220e3, 270e3, 340e3); TOL_EXP, TOL_FE, DIG_EXP, DIG_FE = .15, .05, .023, .068
FE_PATH, FE_REC = 1.020, .425


def load(name):
    d = np.load(OUT/f'{name}.npz'); meta = json.loads((OUT/f'{name}.json').read_text())
    return d['disp'], float(d['dt']), meta


def vel(f, T):
    from traxis.dispersion import mode_velocity
    return mode_velocity(f, T, 'S0', material()[0])


def gated(y, dt, f, a, b):
    t, z = burst_response(y, dt, f); return spectral(t, z*((t >= a) & (t <= b)), f), t, z, (t >= a) & (t <= b)


def env_peak(t, z, g):
    from scipy.signal import hilbert
    return float(np.abs(hilbert(z))[g].max())


def ratio(inc_y, refl_y, dt, f, T, r_inc, path_near, D):
    v = vel(f, T); cg = v.group_m_s; ti = r_inc/cg; tn = path_near/cg; tf = tn+(2*D+(np.pi-2)*D/2)/cg
    si, t, zi, gi = gated(inc_y, dt, f, ti-1/f, ti+6/f); sr, _, zr, gr = gated(refl_y, dt, f, tn-1/f, tf+6/f)
    return dict(R=abs(sr)/abs(si), R_env=env_peak(t, zr, gr)/env_peak(t, zi, gi), lam=v.phase_m_s/f, gate_inc_end_s=ti+6/f, gate_refl_start_s=tn-1/f)


def spreading(name, T, r_targets, freqs):
    """|gated amplitude / Hankel - 1| at the probe nearest each r (normalised at r = 123 mm) for a healthy spreading run."""
    disp, dt, meta = load(name); xs = CASES[name]['xs']; xp = np.array([q[0] for q in meta['info']['probes_xyz'][::2]]); r = xp-xs
    out = {}
    for f in freqs:
        v = vel(f, T); k = 2*np.pi*f/v.phase_m_s; amp = []
        for j in range(len(r)):
            t, z = burst_response(s0_channel(disp, j), dt, f); t0 = r[j]/v.group_m_s
            amp.append(abs(spectral(t, z*((t >= t0-1/f) & (t <= t0+6/f)), f))/hankel_amp(k, r[j]))
        amp = np.array(amp); amp /= amp[np.argmin(abs(r-.123))]
        dev = np.abs(amp-1); out[f] = [float(np.interp(rt, r, dev)) for rt in r_targets]
    return out


def norm_factors(D):
    d_e, d_r = GEOM_EXP[D]; R = D/2e3; exp_ = math.sqrt(d_r/d_e); fe = math.sqrt((FE_PATH-FE_REC)/FE_PATH)
    var = {'nominal': fe/exp_,
           'fe_900mm': math.sqrt((.96-FE_REC)/.96)/exp_,
           'hole_centre': math.sqrt((FE_PATH-FE_REC)/(FE_PATH+R))/math.sqrt(d_r/(d_e+R))}
    if D == 30: var['d30_rec_425'] = var['nominal']*math.sqrt((.390+R)/(.425+R))
    return var


def exp_curves(D, tag='', variant='mid'):
    H, dt, mH = load(f'EXP-D{D}{tag}-H'); Dd, dt2, mD = load(f'EXP-D{D}{tag}-D'); c = CASES[f'EXP-D{D}{tag}-H']
    if dt != dt2: raise ValueError('defect and healthy steps differ')
    xr_act = mH['info']['probes_xyz'][0][0]; r_inc = c['xs']-xr_act; path = c['d_e']+(c['xe']-xr_act)
    def chan(disp):
        if variant == 'aperture': return np.mean([disp[:, 0, 2*j] for j in range(9)], axis=0)
        return s0_channel(disp, 0, 'mid' if variant == 'mid' else 'top')
    inc = chan(H); refl = chan(Dd)-inc; fs = np.r_[np.arange(120e3, 340e3+1, 2e3), EXP_FC]; rows = []
    for f in np.unique(fs):
        q = ratio(inc, refl, dt, f, .003, r_inc, path, D/1e3); q.update(f=float(f), D_over_lam=D/1e3/q['lam']); rows.append(q)
    return dict(rows=rows, receiver_x=xr_act, r_inc=r_inc, path_near=path, dt=dt)


def judge_exp(curves, factors, dom):
    pts = json.loads(Path('docs/research-results/validation-literature/digitised/diligent2003_fig5_11.json').read_text())['markers']['exp_open_circle']
    out = []
    for x, y in pts:
        per = {}
        for D, cv in curves.items():
            xs = np.array([r['D_over_lam'] for r in cv['rows']]); fs = np.array([r['f'] for r in cv['rows']])
            o = np.argsort(xs); xs, fs = xs[o], fs[o]
            if not xs[0] <= x <= xs[-1]: continue
            Rr = np.interp(x, xs, np.array([r['R'] for r in cv['rows']])[o]); f = float(np.interp(x, xs, fs))
            e = max(np.interp(f, sorted(dom[D]), [dom[D][k] for k in sorted(dom[D])]) for _ in [0])
            per[D] = dict(f=f, R_sim=float(Rr*factors[D]), dev=float(Rr*factors[D]/y-1), domain_err=float(e))
        if y < DIG_EXP: v = 'inconclusive (digitising)'
        else:
            ok = {D: p for D, p in per.items() if p['domain_err'] <= TOL_EXP/2}
            if not per: v = 'not covered'
            elif not ok: v = 'inconclusive (domain)'
            else: v = 'PASS' if any(abs(p['dev']) <= TOL_EXP for p in ok.values()) else 'FAIL'
        strict = (None if y < DIG_EXP or not per else all(abs(p['dev']) <= TOL_EXP for p in per.values()))
        out.append(dict(D_over_lam=x, R_exp=y, per_hole=per, verdict=v, strict_all_covering_pass=strict))
    return out


def analyze():
    res = dict(protocol='docs/research-results/validation-literature/diligent/protocol.md')
    # domain (spreading) errors, experiment legs from WIDTH-161, per hole: max over d_r, d_e, receiver-hole near..far
    fgrid = np.arange(120e3, 340e3+1, 10e3); dom = {}
    for D in (30, 40, 50):
        d_e, d_r = GEOM_EXP[D]; legs = [d_r, d_e]+list(np.linspace(d_e+d_r, d_e+d_r+D/1e3, 4))
        sp = spreading('WIDTH-161', .003, legs, fgrid); dom[D] = {float(f): max(v) for f, v in sp.items()}
    res['domain_error_exp'] = {D: {f'{f/1e3:.0f}': round(e, 4) for f, e in d.items()} for D, d in dom.items()}
    curves = {D: exp_curves(D) for D in (30, 40, 50)}
    nominal = {D: norm_factors(D)['nominal'] for D in curves}
    res['norm_factors'] = {D: norm_factors(D) for D in curves}
    res['exp_curves'] = {D: dict(rows=[dict(f=r['f'], D_over_lam=r['D_over_lam'], R_raw=r['R'], R_norm=r['R']*nominal[D], R_env_raw=r['R_env'])
                                       for r in cv['rows']], receiver_x=cv['receiver_x'], r_inc=cv['r_inc']) for D, cv in curves.items()}
    res['fifteen_cases'] = [dict(D_mm=D, f_khz=f/1e3, **{k: v for k, v in next(r for r in curves[D]['rows'] if r['f'] == f).items() if k in ('R', 'D_over_lam', 'R_env')},
                                 R_norm=next(r for r in curves[D]['rows'] if r['f'] == f)['R']*nominal[D]) for D in (30, 40, 50) for f in EXP_FC]
    res['exp_points'] = judge_exp(curves, nominal, dom)
    # sensitivity: normalisation variants (low/high), receiver variants, depth
    sens = {}
    allv = {D: norm_factors(D) for D in curves}
    for lab, pick in (('norm_low', min), ('norm_high', max)):
        fac = {D: pick(allv[D].values()) for D in curves}; j = judge_exp(curves, fac, dom)
        sens[lab] = dict(factors=fac, verdicts=[p['verdict'] for p in j], devs=[{D: round(q['dev'], 4) for D, q in p['per_hole'].items()} for p in j])
    for var in ('top', 'aperture'):
        cv = {D: exp_curves(D, variant=var) for D in (30, 40, 50)}; j = judge_exp(cv, nominal, dom)
        sens[f'receiver_{var}'] = dict(verdicts=[p['verdict'] for p in j], devs=[{D: round(q['dev'], 4) for D, q in p['per_hole'].items()} for p in j],
                                       R_norm_at_15={f'D{D}-{f/1e3:.0f}': next(r for r in cv[D]['rows'] if r['f'] == f)['R']*nominal[D] for D in cv for f in EXP_FC})
    for dep in ('depth45', 'depth55'):
        if not (OUT/f'EXP-D50-{dep}-D.npz').exists(): continue
        cvd = dict(curves); cvd[50] = exp_curves(50, tag='-'+dep); j = judge_exp(cvd, nominal, dom)
        sens[dep] = dict(verdicts=[p['verdict'] for p in j], devs=[{D: round(q['dev'], 4) for D, q in p['per_hole'].items()} for p in j],
                         R_norm_D50={f'{f/1e3:.0f}': next(r for r in cvd[50]['rows'] if r['f'] == f)['R']*nominal[50] for f in EXP_FC})
    res['sensitivity'] = sens
    # FE geometry
    fe_pts = json.loads(Path('docs/research-results/validation-literature/digitised/diligent2003_fig5_11.json').read_text())['markers']
    fgf = np.arange(50e3, 200e3+1, 5e3)
    domfe = {}
    for D in PATCH_FE:
        legs = [.595, FE_PATH, FE_PATH+D/1e3]+list(np.linspace(FE_REC, FE_REC+D/1e3, 3))
        sp = spreading('FE-H', .005, legs, fgf); domfe[D] = {float(f): max(v) for f, v in sp.items()}
    res['domain_error_fe'] = {D: {f'{f/1e3:.0f}': round(e, 4) for f, e in d.items()} for D, d in domfe.items()}
    Hd, dtH, mH = load('FE-H')
    fe_curves, fe_judged = {}, []
    for D in PATCH_FE:
        disp, dt, meta = load(f'FE-D{D}'); c = CASES[f'FE-D{D}']; xr = meta['info']['probes_xyz'][0][0]
        y = s0_channel(disp, 0); r_inc = xr-c['xs']; path = (c['xe']-c['xs'])+(c['xe']-xr); rows = []
        for f in np.arange(40e3, 210e3+1, 1e3):
            q = ratio(y, y, dt, f, .005, r_inc, path, D/1e3); q.update(f=float(f), D_over_lam=D/1e3/q['lam']); rows.append(q)
        fe_curves[D] = dict(rows=[dict(f=r['f'], D_over_lam=r['D_over_lam'], R=r['R'], R_env=r['R_env'],
                                       separated=bool(r['gate_inc_end_s'] < r['gate_refl_start_s'])) for r in rows], receiver_x=xr, r_inc=r_inc)
        key = [k for k in fe_pts if k.startswith(f'FE_{D}mm')][0]
        xs = np.array([r['D_over_lam'] for r in rows]); fs = np.array([r['f'] for r in rows]); Rs = np.array([r['R'] for r in rows])
        for x, yv in fe_pts[key]:
            f = float(np.interp(x, xs, fs, left=np.nan, right=np.nan)) if xs[0] <= x <= xs[-1] else float('nan')
            if not (50e3 <= f <= 200e3): fe_judged.append(dict(D_mm=D, D_over_lam=x, R_FE=yv, f_khz=f/1e3, verdict='not judged (band)')); continue
            Rsim = float(np.interp(x, xs, Rs)); dev = Rsim/yv-1; e = float(np.interp(f, sorted(domfe[D]), [domfe[D][k] for k in sorted(domfe[D])]))
            v = ('inconclusive (digitising)' if yv < DIG_FE else 'inconclusive (domain)' if e > TOL_FE/2 else 'PASS' if abs(dev) <= TOL_FE else 'FAIL')
            fe_judged.append(dict(D_mm=D, D_over_lam=x, R_FE=yv, f_khz=f/1e3, R_sim=Rsim, dev=dev, domain_err=e, verdict=v))
    res['fe_curves'] = fe_curves; res['fe_points'] = fe_judged
    # FE-H background in the reflection gate of each D (ratio to the incident)
    bg = {}
    for D in PATCH_FE:
        c = CASES[f'FE-D{D}']; xr = fe_curves[D]['receiver_x']; j = int(np.argmin([abs(q[0]-c['xs']-(xr-c['xs'])) for q in mH['info']['probes_xyz'][::2]]))
        yH = s0_channel(Hd, j); rH = mH['info']['probes_xyz'][2*j][0]-CASES['FE-H']['xs']
        bg[D] = {f'{f/1e3:.0f}': ratio(yH, yH, dtH, f, .005, rH, (FE_PATH)+(FE_REC), D/1e3)['R'] for f in (60e3, 100e3, 150e3, 200e3)}
    res['fe_background_ratio'] = bg
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS/'results.json').write_text(json.dumps(res, indent=1, default=float))
    from collections import Counter
    print('EXP points:', Counter(p['verdict'] for p in res['exp_points']))
    print('FE points :', Counter(p['verdict'] for p in res['fe_points']))
    for lab, sv in sens.items(): print('sens', lab, Counter(sv['verdicts']))
    return res


# ---------------------------------------------------------------------------------------------------- plots
SLOTS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2']     # dataviz reference order (validated)
TXT, TXT2, GRID = '#1f1f1f', '#6b6b6b', '#e6e6e6'
FE_MARK = {30: 'o', 36: 's', 50: '^', 57: 'P', 60: 'D', 66: 's', 72: 'v'}


def _axes(ax):
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
    for sp in ('left', 'bottom'): ax.spines[sp].set_color(TXT2)
    ax.tick_params(colors=TXT2, labelsize=9); ax.grid(color=GRID, lw=.8); ax.set_axisbelow(True)


def plots():
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    res = json.loads((DOCS/'results.json').read_text())
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150); _axes(ax)
    for i, D in enumerate(('30', '40', '50')):
        rows = res['exp_curves'][D]['rows']; x = np.array([r['D_over_lam'] for r in rows]); y = np.array([r['R_norm'] for r in rows]); o = np.argsort(x)
        ax.plot(x[o], y[o], color=SLOTS[i], lw=2, label=f'TRAXIS, {D} mm hole (experiment geometry, normalised)')
        ax.fill_between(x[o], y[o]*.85, y[o]*1.15, color=SLOTS[i], alpha=.12, lw=0)
        c = [q for q in res['fifteen_cases'] if q['D_mm'] == int(D)]
        ax.plot([q['D_over_lam'] for q in c], [q['R_norm'] for q in c], ls='none', marker='o', ms=7, color=SLOTS[i], mec='white', mew=1.5)
    sym = {'PASS': ('o', 'none', TXT), 'FAIL': ('X', TXT, TXT)}
    for q in res['exp_points']:
        m, fc, ec = sym.get(q['verdict'], ('o', 'none', TXT2))
        ax.plot(q['D_over_lam'], q['R_exp'], marker=m, ms=8, mfc=fc, mec=ec, mew=1.5, ls='none')
    ax.plot([], [], 'o', mfc='none', mec=TXT, ms=8, label='Diligent experiment: PASS (within 15 % of a hole curve)')
    ax.plot([], [], 'X', color=TXT, ms=8, label='Diligent experiment: FAIL')
    ax.plot([], [], 'o', mfc='none', mec=TXT2, ms=8, label='Diligent experiment: inconclusive / not covered')
    ax.set_xlabel('Hole diameter / S0 wavelength', color=TXT); ax.set_ylabel('S0 reflection ratio', color=TXT)
    ax.set_title('Diligent (2003) Fig. 5.11 experiment vs TRAXIS (shaded: ±15 %; filled dots: the 15 nominal cases)', color=TXT, fontsize=10, loc='left')
    ax.legend(fontsize=8, frameon=False, loc='upper left'); ax.set_xlim(0, 3); ax.set_ylim(0, .25)
    fig.tight_layout(); fig.savefig(DOCS/'diligent_experiment_overlay.png'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=150); _axes(ax)
    for i, D in enumerate(str(d) for d in PATCH_FE):
        rows = [r for r in res['fe_curves'][D]['rows'] if 50e3 <= r['f'] <= 200e3]
        x = np.array([r['D_over_lam'] for r in rows]); y = np.array([r['R'] for r in rows])
        ax.plot(x, y, color=SLOTS[i], lw=1.2, alpha=.6, label=f'{D} mm')
        p = [q for q in res['fe_points'] if q['D_mm'] == int(D)]
        ax.plot([q['D_over_lam'] for q in p], [q['R_FE'] for q in p], ls='none', marker=FE_MARK[int(D)], ms=6,
                mfc='white' if int(D) == 66 else SLOTS[i], mec=SLOTS[i], mew=1.2)
    ax.set_xlabel('Hole diameter / S0 wavelength (5 mm plate)', color=TXT); ax.set_ylabel('S0 reflection ratio', color=TXT)
    ax.set_title("Diligent's FE (markers, his symbols) vs TRAXIS in his FE geometry (lines, 50-200 kHz)\n"
                 "INFORMATION ONLY: the domain check fails at almost every frequency (side-frame channelling over the 1020 mm path)",
                 color=TXT, fontsize=9, loc='left')
    ax.legend(title='hole diameter', fontsize=8, title_fontsize=8, frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1)); ax.set_xlim(0, 3); ax.set_ylim(0, .25)
    fig.tight_layout(); fig.savefig(DOCS/'diligent_fe_overlay.png'); plt.close(fig)
    print('plots written')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'run': run(sys.argv[2])
    elif cmd == 'analyze-width': analyze_width()
    elif cmd == 'analyze': analyze()
    elif cmd == 'plots': plots()
    else: raise SystemExit(__doc__)
