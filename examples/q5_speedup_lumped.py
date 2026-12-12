"""Speedup (a): GLL-lumped diagonal mass for the Q5 x Q3 PZT body, verified on the Step 5 reduced layout.

Layout and settings exactly as Step 5 main cases (examples.q5_step5_layout: 300 x 60 mm half model, 30 mm absorbing
frame, PZT A at 50 mm driven by a 1 V impulse, recess at 150 mm, PZT B at 250 mm open, NCE51, nominal 30 um bond with
damper, coarse mesh h 2.5 mm), Step 5 common dt 4.612446651495 ns, 23,849 steps (110 us), CG (50, 64), residual check
every 1000 steps, EXCEPT: deterministic host kernel (the full-plate setting, so run-to-run reproducibility is a
property of the bodies only). Variants (the only difference is the body mass):
  consistent      reference body (Gauss-integrated mass)
  lumped          body_mass='lumped' (traxis.pzt_lumped)
  *-rep           identical repeat of C-D, for the bit-reproducibility check
Criteria (fixed 2026-12-11, before any result; the speedup error budget): lumped vs consistent on 5-cycle Hann bursts
(record_time.burst_response, (k+1) dt labels), whole record window, for defect, healthy and defect - healthy, all 7
channels (S0 / A0 at the 3 probes, receiver voltage), judged 100-300 kHz outside the 270/285 kHz dip (50 kHz and the
dip reported only): windowed envelope < 0.1 %, phase < 0.002 periods, packet-matched arrival (traxis.packet_arrival,
rules 1 + 2) < 0.005 periods. Tallest-peak arrival reported alongside.
Full plate (after the layout passes): ONE coarse pair C-D-lumped / C-H-lumped (examples.q5_fullplate_runs variants,
variant check D_variant_report.json, common dt 4.6119 ns, each run in its own fresh process, >= 7 GB free RAM before
starting) vs the reference C-D / C-H. Criteria (fixed 2026-12-11 before any full-plate lumped result): the same
thresholds and rows as above on the full-plate G channels (S0 / A0 at the 5 probes, receiver voltage; 11 channels),
whole 350 us record, judged 100-300 kHz outside the dip; D4 of the lumped pair reported (informational).
python -m examples.q5_speedup_lumped <run NAME VARIANT | compare | fullplate-compare>
"""
import gc
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_step5_layout as S5

OUT = Path('outputs/q5-speedup-a'); DOCS = Path('docs/research-results/q5-speedup-a')
DT, STEPS = 4.612446651495498e-09, 23849
ENV, PHASE, ARRIVAL = 1e-3, 2e-3, 5e-3


def build(name, body_mass):
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    mname, defect, kind = S5.CASES[name]; m = S5.MESHES[mname]
    if kind != 'main': raise ValueError('main cases only')
    pz = [dict(c=(x, 0.), R=.0035, **m['pzt']) for x in (S5.XA, S5.XB)]
    mesh = build_mesh(S5.LX, S5.LY, m['h'], S5.TH, pzt_patches=pz, recess=dict(c=(S5.XR, 0.), R=S5.RR, depth=S5.DEPTH, **m['recess']))
    hm, _ = plate_material(); pm, _ = pzt_material()
    base, fixed, info = host_system(mesh, hm, defect=defect, deterministic=True)
    first = 3*len(mesh.points); bodies = []
    for p, e in zip(mesh.patches, ('voltage', 'open')):
        b = build_body(mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                       first_dof=first, bond=S5.bond(), body_mass=body_mass); bodies.append(b); first = b.next_dof
    eta = frame_eta(mesh.points, S5.LX, S5.LY, S5.W); probes = []
    for z in (S5.TH, 0.):
        for x, y in S5.PROBES.values():
            q = np.array([x, y, z]); k = int(np.argmin(np.linalg.norm(mesh.points-q, axis=1)))
            if np.linalg.norm(mesh.points[k]-q) > 1e-9: raise ValueError(f'probe {q} is not a node')
            probes.append(k)
    slab = SparseCoupledSlab(base, fixed, bodies, eta, iterations=(50, 64))
    return slab, np.array(probes), info


def run(name, variant):
    import cupy as cp
    import psutil
    from traxis.peak_monitor import PeakMonitor
    from traxis.time_step import coupled_step
    body_mass = 'lumped' if variant.startswith('lumped') else 'consistent'
    OUT.mkdir(parents=True, exist_ok=True); path = OUT/f'{name}-{variant}.npz'
    est = STEPS*2.62e6*(5.3e-9 if body_mass == 'consistent' else 4.0e-9)
    print(f'ESTIMATE {name} {variant}: 2.62M DOFs, {STEPS} steps at {DT*1e9:.4f} ns, ~{est:.0f} s, < 2 GB RAM, < 2.5 GB device; '
          f'free RAM {psutil.virtual_memory().available/1e9:.1f} GB', flush=True)
    with PeakMonitor() as mon:
        t0 = time.perf_counter(); slab, probes, info = build(name, body_mass); build_s = time.perf_counter()-t0
        _, own = coupled_step(slab, None, log=None)                         # this variant's own stable step
        _, rep = coupled_step(slab, DT, policy='raise', log=None)
        imp = np.zeros(STEPS); imp[0] = 1.
        t0 = time.perf_counter()
        r = slab.run(DT, imp, STEPS, actuator=0, receivers=(1, 0), probes=probes, residual_check_every=1000, log=lambda s: None)
        wall = time.perf_counter()-t0; fin = slab.group.residuals()
        resid = max([max(x['potential'], x['mass']) for x in slab.residual_log]+[max(fin.values())])
        g = slab.group; its = dict(potential=g.it_d, mass=g.it_m, damped_mass=getattr(g, 'it_c', None),
                                   nnz_A_m=int(g.A_m.nnz), nnz_A_c=int(g.A_c.nnz) if hasattr(g, 'A_c') else None)
        n = int(slab.n); del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta = dict(case=name, variant=variant, body_mass=body_mass, dt_s=DT, steps=STEPS, own_time_step=own, time_step=rep, build_s=build_s,
                wall_s=wall, s_per_step=wall/STEPS, max_cg_residual=resid, final_cg_residuals=fin, cg=its, dofs=n,
                host_kernel='deterministic', **mon.peaks())
    np.savez(path, disp=r.disp, volt=r.volt, dt=DT, meta=json.dumps(meta, default=str))
    print('DONE', name, variant, f"{wall:.1f} s ({wall/STEPS*1e3:.2f} ms/step), own stable dt {own['stable_dt_s']*1e9:.4f} ns, "
          f"CG {its}, residual {resid:.1e}, RSS {meta['peak_rss_bytes']/1e9:.2f} GB, device {meta['peak_device_used_bytes']/1e9:.2f} GB", flush=True)


def _rows(A, B, Ah=None, Bh=None, chan=None, freqs=None, dip=None):
    from traxis.mesh_pass_metrics import compare
    from traxis.packet_arrival import arrival_row
    from traxis.record_time import burst_response
    chan = chan or S5.channels; freqs = freqs or S5.FREQS; dip = dip or S5.DIP
    if float(A['dt']) != float(B['dt']): raise ValueError('variant and reference must share dt')
    dt = float(B['dt']); CA, CB = chan(A), chan(B)
    CAh = chan(Ah) if Ah is not None else None; CBh = chan(Bh) if Bh is not None else None; rows = []
    for q in CB:
        for fc in freqs:
            ya = CA[q]-(CAh[q] if CAh else 0.); yb = CB[q]-(CBh[q] if CBh else 0.)
            t, yl = burst_response(ya, dt, fc); _, yr = burst_response(yb, dt, fc)
            row = compare(t, yl, yr, fc, float(t[-1]), arrival=False)
            arr = arrival_row(t, yl, yr, fc, limit_periods=ARRIVAL)
            row.update(quantity=q, judged=bool(fc >= 100e3 and fc not in dip),
                       packet_arrival_max_periods=arr['packet_arrival_max_periods'], packet_pairs=len(arr['packet_pairs']),
                       packet_unmatched=arr['packet_unmatched'], ambiguous_splits=len(arr['ambiguous_splits']),
                       tallest_peak_difference_periods=arr['tallest_peak_difference_periods'])
            row['pass_'] = bool(row['envelope_relative'] is not None and row['envelope_relative'] < ENV and row['phase_periods'] < PHASE
                                and arr['packet_arrival_pass'])
            rows.append(row)
    return rows


def summary(rows):
    def worst(rs, k, absv=False):
        v = [r for r in rs if r.get(k) is not None]
        if not v: return None
        r = max(v, key=lambda r: abs(r[k])); return dict(value=abs(r[k]) if absv else r[k], quantity=r['quantity'], f_khz=r['frequency_hz']/1e3)
    J = [r for r in rows if r['judged']]; U = [r for r in rows if not r['judged']]
    return dict(rows_judged=len(J), pass_=all(r['pass_'] for r in J), failures=[(r['quantity'], r['frequency_hz']) for r in J if not r['pass_']],
                worst_envelope=worst(J, 'envelope_relative'), worst_phase=worst(J, 'phase_periods'),
                worst_packet_arrival=worst(J, 'packet_arrival_max_periods'), worst_tallest_peak=worst(J, 'tallest_peak_difference_periods', True),
                unmatched_packets=sum(len(r['packet_unmatched']) for r in J), ambiguous_splits=sum(r['ambiguous_splits'] for r in J),
                reported_only=dict(worst_envelope=worst(U, 'envelope_relative'), worst_phase=worst(U, 'phase_periods'),
                                   worst_packet_arrival=worst(U, 'packet_arrival_max_periods'),
                                   failing=[(r['quantity'], r['frequency_hz']) for r in U if not r['pass_']]))


def bitwise(a, b):
    out = {}
    for k in ('disp', 'volt'):
        x, y = a[k], b[k]; out[k] = dict(identical=bool(np.array_equal(x, y)), max_abs_diff=float(abs(x-y).max()),
                                         max_rel_to_peak=float(abs(x-y).max()/abs(y).max()))
    return out


def compare_all():
    L = {p.stem: dict(np.load(p)) for p in OUT.glob('*.npz')}
    for z in L.values(): z['meta'] = json.loads(str(z['meta']))
    R = L['C-D-consistent'], L['C-H-consistent']; T = L['C-D-lumped'], L['C-H-lumped']
    res = dict(criteria=dict(envelope=ENV, phase_periods=PHASE, packet_arrival_periods=ARRIVAL, window='whole record',
                             judged='100-300 kHz excluding 270/285 kHz'),
               runs={k: {x: v['meta'][x] for x in ('wall_s', 's_per_step', 'build_s', 'max_cg_residual', 'cg', 'dofs', 'peak_rss_bytes',
                                                   'peak_device_used_bytes')} | dict(own_stable_dt_s=v['meta']['own_time_step']['stable_dt_s'],
                                                                                    own_limit_dt_s=v['meta']['own_time_step']['limit_dt_s'])
                     for k, v in sorted(L.items())})
    for tag, rows in (('defect', _rows(T[0], R[0])), ('healthy', _rows(T[1], R[1])), ('defect_minus_healthy', _rows(T[0], R[0], T[1], R[1]))):
        res[tag] = dict(summary=summary(rows), rows=rows); s = res[tag]['summary']
        print(tag, 'PASS' if s['pass_'] else 'FAIL', {k: s[k] for k in ('worst_envelope', 'worst_phase', 'worst_packet_arrival', 'worst_tallest_peak',
                                                                         'unmatched_packets', 'ambiguous_splits', 'failures')}, flush=True)
        print('   reported only:', s['reported_only'], flush=True)
    for v in ('lumped', 'consistent'):
        a, b = L.get(f'C-D-{v}'), L.get(f'C-D-{v}-rep')
        if a is not None and b is not None: res[f'reproducible_{v}'] = bitwise(a, b); print('run-to-run', v, res[f'reproducible_{v}'], flush=True)
    res['pass_'] = all(res[t]['summary']['pass_'] for t in ('defect', 'healthy', 'defect_minus_healthy'))
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'layout_compare.json').write_text(json.dumps(res, indent=1, default=float))
    print('LAYOUT VERDICT', 'PASS' if res['pass_'] else 'FAIL', flush=True)


def fullplate_compare():
    from examples import q5_fullplate_runs as F
    ld = lambda n: dict(np.load(F.OUT/n/'records.npz'))
    R = ld('C-D'), ld('C-H'); T = ld('C-D-lumped'), ld('C-H-lumped')
    kw = dict(chan=F._channels, freqs=F.FREQS, dip=F.DIP)
    res = dict(criteria=dict(envelope=ENV, phase_periods=PHASE, packet_arrival_periods=ARRIVAL, window='whole 350 us record',
                             judged='100-300 kHz excluding 270/285 kHz', channels=11),
               runs={n: json.loads((F.OUT/n/'result.json').read_text()) for n in ('C-D', 'C-H', 'C-D-lumped', 'C-H-lumped')})
    for tag, rows in (('defect', _rows(T[0], R[0], **kw)), ('healthy', _rows(T[1], R[1], **kw)),
                      ('defect_minus_healthy', _rows(T[0], R[0], T[1], R[1], **kw))):
        res[tag] = dict(summary=summary(rows), rows=rows); s = res[tag]['summary']
        print(tag, 'PASS' if s['pass_'] else 'FAIL', {k: s[k] for k in ('worst_envelope', 'worst_phase', 'worst_packet_arrival', 'worst_tallest_peak',
                                                                         'unmatched_packets', 'ambiguous_splits', 'failures')}, flush=True)
        print('   reported only:', s['reported_only'], flush=True)
    # D4 of the lumped pair (informational), same definition as q5_fullplate_runs.stage_analyze
    from traxis.material_config import plate_material
    from traxis.record_time import burst_response
    import math
    hm, _ = plate_material(); E, nu, rho = hm.young_pa, hm.poisson, hm.density_kg_m3; cL = math.sqrt(E*(1-nu)/(rho*(1+nu)*(1-2*nu)))
    t_echo = ((F.XR-F.RR-(F.XA+F.RPZT))+(F.XR-F.RR-F.PROBES['pre x=200'][0]))/cL; i = list(F.PROBES).index('pre x=200'); k = len(F.PROBES); worst = 0.
    for j in (i, k+i):
        for c in range(3):
            H = T[1]['disp'][:, c, j]; Dd = T[0]['disp'][:, c, j]
            if not np.any(H): continue
            for fc in F.FREQS:
                t, yh = burst_response(H, float(T[0]['dt']), fc); _, yd = burst_response(Dd, float(T[0]['dt']), fc)
                worst = max(worst, float(abs((yd-yh)[t < t_echo]).max()/abs(yh).max()))
    res['D4_lumped_pair'] = dict(max_rel=worst, limit=1e-6, pass_=worst < 1e-6, t_echo_s=t_echo); print('D4 lumped pair', res['D4_lumped_pair'], flush=True)
    res['pass_'] = all(res[t]['summary']['pass_'] for t in ('defect', 'healthy', 'defect_minus_healthy'))
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'fullplate_compare.json').write_text(json.dumps(res, indent=1, default=float))
    print('FULL-PLATE VERDICT', 'PASS' if res['pass_'] else 'FAIL', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'run': run(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == 'fullplate-compare': fullplate_compare()
    else: compare_all()
