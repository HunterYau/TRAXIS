"""Diligent FE comparison, follow-up: half-vs-full check of the force source on the symmetry plane, and a side-boundary
contamination width study (new file; uses examples/validation_literature_diligent.py unchanged).

Facts (checked in the code before this script): every Diligent run is already a half model about the axis through the
source and the hole centre (layout_slab.build_mesh keeps y > 0; host_system(symmetry_y0=True) fixes u_y on y = 0, the P2
kind). Symmetry therefore frees no memory.

1. Half vs full (HF-HALF / HF-FULL): 5 mm plate, h 3.75 mm (FE-geometry resolution), 30 mm 50 % hole, defect run, same dt.
   The full mesh is the half mesh mirrored about y = 0 (orientation kept by reversing the local y index), no symmetry
   condition, frame on both sides. Stage B limits: envelope <= 0.3 %, phase <= 0.002 periods (mesh_pass_metrics.compare),
   packet arrival <= 0.005 periods (packet_arrival.arrival_row), 50-200 kHz bursts.
2. Contamination width study (healthy, FE geometry): S0-only, so a coarse S0-resolving mesh suffices (h 6 mm: >= 4.4
   cells per S0 wavelength at 200 kHz; 7.5 mm: >= 3.6). Contamination(f) = |gated reflection-window spectrum| /
   |gated incident spectrum| at the receiver of a healthy plate, with the D72 gates (as FE-H's fe_background_ratio).
   CW-6-270 reproduces FE-H's width at the coarse h (consistency check against FE-H at h 3.75).
python -m examples.validation_literature_diligent_width run CASE | analyze
"""
import gc
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from examples.validation_literature_diligent import (OUT, DOCS, W, SRC_R, material, node, burst_response, spectral, s0_channel,
                                                     ratio, FE_PATH, FE_REC, CASES as DCASES)

T5 = .005
HF = dict(T=T5, h=.00375, Lx=.3, Ly=.09, xs=.08, record_s=150e-6,
          hole=dict(D=.03, depth=.5, xc=.2025, P=.0225, n_in=2, n_out=5, a_frac=.55),
          probes=[('receiver', .135, 0.), ('behind', .255, 0.), ('side+', .2025, .045)])
FE_AXIS = sorted([.07+r for r in [.06, .123, .595]+[i*.05 for i in range(3, 23)]])
CW = {f'CW-{tag}': dict(T=T5, h=h, Lx=lx, Ly=ly, xs=.07, record_s=440e-6, axis=FE_AXIS)
      for tag, h, lx, ly in (('6-270', .006, 1.23, .27), ('6-540', .006, 1.23, .54), ('6-270L', .006, 1.47, .27),
                             ('7.5-540', .0075, 1.23, .54), ('7.5-810', .0075, 1.23, .81), ('7.5-1080', .0075, 1.23, 1.08))}
CASES = {'HF-HALF': dict(HF, full=False), 'HF-FULL': dict(HF, full=True, dt_from='HF-HALF'), **CW}


def mirror_full(m):
    """Half mesh (y >= 0) -> full mesh: elements mirrored about y = 0 with the local y index reversed (orientation kept)."""
    perm = np.arange(216).reshape(6, 6, 6)[:, ::-1, :].ravel()            # local index = (i*6 + j)*6 + kz
    Xm = m.X[:, perm, :].copy(); Xm[:, :, 1] *= -1
    X = np.concatenate([m.X, Xm]); layer = np.r_[m.layer, m.layer]; rec = np.r_[m.recess_elements, m.recess_elements]
    key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return SimpleNamespace(points=X.reshape(-1, 3)[first], elements=inv.reshape(len(X), -1).astype(np.int64), X=X, h=m.h, thickness=m.thickness,
                           Lx=m.Lx, Ly=m.Ly, order=m.order, layer=layer, interface_z=m.interface_z, recess=m.recess, recess_elements=rec,
                           patches=[], full_width=True)


def eta_full(points, Lx, Ly, width, cmax=5400.):
    p = points; d = np.maximum.reduce([width-p[:, 0], p[:, 0]-(Lx-width), np.abs(p[:, 1])-(Ly-width)])
    return np.tile(9*cmax*4/width*np.clip(d/width, 0, 1)**3, 3)


def build(name):
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.q5_force_source import radial_disc_force
    c = CASES[name]; m, minfo = material(); rec = None
    if c.get('hole'):
        hd = c['hole']; rec = dict(c=(hd['xc'], 0.), R=hd['D']/2, depth=hd['depth']*c['T'], P=hd['P'], n_in=hd['n_in'], n_out=hd['n_out'], a_frac=hd['a_frac'])
    mesh = build_mesh(c['Lx'], c['Ly'], c['h'], c['T'], recess=rec); full = c.get('full', False)
    if full: mesh = mirror_full(mesh)
    defect = bool(c.get('hole'))
    base, fixed, info = host_system(mesh, m, defect=defect, deterministic=True, symmetry_y0=not full)
    if info['min_gll_det'] <= 0: raise ValueError('inverted element')
    eta = eta_full(mesh.points, c['Lx'], c['Ly'], W) if full else frame_eta(mesh.points, c['Lx'], c['Ly'], W)
    probes, where = [], []
    targets = c['probes'] if 'probes' in c else [(f'x{x:.3f}', x, 0.) for x in c['axis']]
    for _, x, y in targets:
        for z in (c['T'], 0.):
            k = node(mesh.points, x, y, z, tol=None if 'axis' in c else 1e-9); probes.append(k); where.append(mesh.points[k].tolist())
    if full:                                                               # mirror image of the off-axis probe
        for _, x, y in targets:
            if y > 0:
                for z in (c['T'], 0.): k = node(mesh.points, x, -y, z, tol=1e-9); probes.append(k); where.append(mesh.points[k].tolist())
    idx, w = radial_disc_force(mesh, base.mass_diagonal, fixed, (c['xs'], 0.), SRC_R)
    info.update(material=minfo, probes_xyz=where, force_dofs=int(len(idx)), full=full)
    return mesh, m, base, fixed, eta, idx, w, np.array(probes), info


def run(name):
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_force_source import PlateForceSolver
    from traxis.q5_solver import SolverConfig
    OUT.mkdir(parents=True, exist_ok=True); path = OUT/f'{name}.npz'
    if path.exists(): print('SKIP', name); return
    c = CASES[name]; cfg = SolverConfig(time_scheme='cd'); t0 = time.perf_counter()
    nx, ny = round(c['Lx']/c['h']), round(c['Ly']/c['h'])*(2 if c.get('full') else 1); dofs = 33*(5*nx+1)*(5*ny+1)
    need = dofs*260+.3e9+1.5e9; free = psutil.virtual_memory().available
    print(f'RAM GUARD {name}: ~{dofs/1e6:.1f} M DOFs, need {need/1e9:.1f} GB available, have {free/1e9:.1f} GB', flush=True)
    if free < need: raise RuntimeError('RAM guard: not enough available memory')
    with PeakMonitor() as mon:
        mesh, m, base, fixed, eta, idx, w, probes, info = build(name)
        dt = json.loads((OUT/f"{c['dt_from']}.json").read_text())['dt_s'] if 'dt_from' in c else .9*base.stable_dt_s
        steps = math.ceil(c['record_s']/dt); n = 3*len(mesh.points); est = steps*(n*.36e-9+.5e-3)
        print(f'ESTIMATE {name}: {n:,} DOFs, dt {dt*1e9:.3f} ns (host {base.stable_dt_s*1e9:.3f}), {steps} steps, ~{est:.0f} s', flush=True)
        if est > 600: raise RuntimeError('over the 10 min limit')
        solver = PlateForceSolver(cfg, mesh, m, base, fixed, eta, defect=bool(c.get('hole'))); del mesh; gc.collect()
        imp = np.zeros(steps); imp[0] = 1.
        r = solver.run(dt, idx, w, imp, steps, probes=probes,
                       progress=lambda d, tot, el: print(f'  {name}: {d}/{tot} ({100*d/tot:.0f} %), {el:.0f} s', flush=True))
        del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta = dict(case=name, spec=c, dt_s=dt, steps=steps, info=info, **r.metadata, **mon.peaks(), total_s=time.perf_counter()-t0)
    np.savez(path, disp=r.disp, dt=dt)
    (OUT/f'{name}.json').write_text(json.dumps(meta, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))
    print('DONE', name, f"{r.wall_s:.0f} s, RSS {meta['peak_rss_bytes']/1e9:.2f} GB, device {meta['peak_device_used_bytes']/1e9:.2f} GB", flush=True)


def load(name):
    d = np.load(OUT/f'{name}.npz'); return d['disp'], float(d['dt']), json.loads((OUT/f'{name}.json').read_text())


HF_FREQS = (50e3, 75e3, 100e3, 125e3, 150e3, 175e3, 200e3)


def half_vs_full():
    from traxis.mesh_pass_metrics import compare
    from traxis.packet_arrival import arrival_row
    a, dta, ma = load('HF-HALF'); b, dtb, mb = load('HF-FULL')
    if dta != dtb: raise ValueError('different steps')
    n = min(len(a), len(b)); rows = []
    chans = {'S0 receiver (ux mid)': (s0_channel(a, 0), s0_channel(b, 0)), 'S0 behind (ux mid)': (s0_channel(a, 1), s0_channel(b, 1)),
             'uz top receiver': (a[:, 2, 0], b[:, 2, 0]), 'uz top behind': (a[:, 2, 2], b[:, 2, 2]),
             'ux top side+': (a[:, 0, 4], b[:, 0, 4]), 'uy top side+': (a[:, 1, 4], b[:, 1, 4]), 'uz top side+': (a[:, 2, 4], b[:, 2, 4])}
    mirror = {'ux side+ vs side- (full)': (b[:, 0, 6], b[:, 0, 4]), 'uy side+ vs -(side-) (full)': (-b[:, 1, 6], b[:, 1, 4])}
    for group in (chans, mirror):
        for q, (x, y) in group.items():
            for fc in HF_FREQS:
                t, xa = burst_response(x[:n], dta, fc); _, yb = burst_response(y[:n], dta, fc)
                row = compare(t, xa, yb, fc, float(t[-1]), arrival=False); ar = arrival_row(t, xa, yb, fc, limit_periods=.005)
                row.update(quantity=q, packet_arrival_max_periods=ar['packet_arrival_max_periods'], packet_arrival_pass=ar['packet_arrival_pass'])
                rows.append(row)
    def worst(k, rr): v = [abs(r[k]) for r in rr if r.get(k) is not None]; return max(v) if v else None
    hv = [r for r in rows if not r['quantity'].endswith('(full)')]; mr = [r for r in rows if r['quantity'].endswith('(full)')]
    res = {}
    for lab, rr in (('half_vs_full', hv), ('mirror_in_full', mr)):
        fails = [(r['quantity'], r['frequency_hz']/1e3) for r in rr if not (r['envelope_relative'] is not None and r['envelope_relative'] <= .003
                                                                             and r['phase_periods'] <= .002 and r['packet_arrival_pass'])]
        res[lab] = dict(rows=len(rr), pass_=not fails, failures=fails, worst_envelope=worst('envelope_relative', rr),
                        worst_phase_periods=worst('phase_periods', rr), worst_packet_arrival_periods=worst('packet_arrival_max_periods', rr))
    res['dofs'] = dict(half=ma['solver']['dofs'], full=mb['solver']['dofs']); res['dt_s'] = dta
    return res


def contamination(name, freqs, xs=.07, D=.072):
    """Healthy-run reflection-window content relative to the incident, at the receiver (FE geometry, D72 gates)."""
    disp, dt, meta = load(name); xp = np.array([q[0] for q in meta['info']['probes_xyz'][::2]])
    j = int(np.argmin(abs(xp-(xs+.595)))); y = s0_channel(disp, j); r_inc = xp[j]-xs; path = FE_PATH+(FE_PATH-r_inc)
    return {f'{f/1e3:.0f}': ratio(y, y, dt, f, T5, r_inc, path, D)['R'] for f in freqs}, float(xp[j])


def analyze():
    res = dict(half_vs_full=half_vs_full())
    pts = json.loads(Path('docs/research-results/validation-literature/digitised/diligent2003_fig5_11.json').read_text())['markers']
    counts = {k: dict(R_ge_0068=sum(1 for x, y in v if y >= .068)) for k, v in pts.items() if k.startswith('FE_')}
    fe = json.loads((DOCS/'results.json').read_text())['fe_points']
    for k in counts:
        D = int(k.split('_')[1][:-2]); counts[k]['R_ge_0068_in_50_200kHz'] = sum(1 for p in fe if p['D_mm'] == D and p['R_FE'] >= .068 and 50 <= p['f_khz'] <= 200)
    res['hole_choice'] = dict(counts=counts, rule='most points judgeable under the digitising rule (R_FE >= 0.068); tie -> larger')
    d72 = sorted(p['f_khz'] for p in fe if p['D_mm'] == 72 and p['R_FE'] >= .068 and 50 <= p['f_khz'] <= 200)
    freqs = sorted(set([f*1e3 for f in d72]+[f*1e3 for f in range(50, 201, 10)]))
    res['d72_point_freqs_khz'] = d72
    con = {}
    for name in ['FE-H']+[n for n in CW if (OUT/f'{n}.npz').exists()]:
        c, xr = contamination(name, freqs); con[name] = dict(receiver_x=xr, by_freq=c)
    res['contamination'] = con
    (DOCS/'width_study.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['half_vs_full'], indent=1, default=float)); print(res['hole_choice'])
    print('f kHz  ' + '  '.join(f'{n:>10}' for n in con))
    for f in freqs:
        k = f'{f/1e3:.0f}'; print(f'{k:>5}' + ('*' if f/1e3 in [round(x) for x in d72] else ' ') + '  '.join(f'{con[n]["by_freq"][k]:10.4f}' for n in con))


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(sys.argv[2])
    elif sys.argv[1] == 'analyze': analyze()
