"""TEST-ONLY speedup round (a)-(f) on the Step 5 layout and small domains. Nothing is adopted, no default changes; the
options live in traxis.q5_fast_ops (new) and the off-by-default build_body(body_mass='lumped').

Reference: consistent PZT body mass, FP64, current code (deterministic host kernel), Step 5 coarse layout, dt 4.6124 ns,
23,849 steps (110 us): outputs/q5-speedup-a/{C-D,C-H}-consistent.npz (same code path, recorded in speedup (a)).

Criteria (fixed 2026-12-11 before any result of this round), per method AND cumulatively, vs the reference:
5-cycle Hann bursts (exact convolution, (k+1) dt labels), whole record; defect, healthy and defect - healthy; every
channel (7); ALL frequencies 50-300 kHz (50, 100, 150, 200, 250, 270, 285, 300 kHz) judged;
envelope <= 0.1% per method (<= 0.3% for the stack), phase <= 0.002 periods, packet-matched arrival (rules 1 + 2,
limit 0.005 periods) <= 0.005 periods.

Stages (each run a fresh process, small-test limits: <= 10 min, <= 6 GB RAM, <= 6 GB VRAM):
  run CASE CFG [rep] [long]   one layout run (CFG in CFGS; long = 350 us record)
  bitcheck                    fused vs unfused (deterministic CG), 2000 layout steps, bitwise
  profile                     component timings and device memory (layout; 8-PZT-size body group)
  slab SCHEME                 patch-free slab (ME4 / CD time error): SCHEME = ref | cd | me4
  meshcount                   DOF / element counts for the projections (CPU)
  compare | slab-compare | project
"""
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_step5_layout as S5
from examples import q5_speedup_lumped as QA

OUT = Path('outputs/q5-speedup-tests'); DOCS = Path('docs/research-results/q5-speedup-tests'); OUT_A = QA.OUT
DT, STEPS = QA.DT, QA.STEPS; STEPS_LONG = math.ceil(350e-6/DT)
ENV, ENV_TOTAL, PHASE, ARRIVAL = 1e-3, 3e-3, 2e-3, 5e-3
CFGS = {'b': dict(mass='consistent', det=True, fused=True), 'c': dict(mass='consistent', affine=True),
        'd': dict(mass='consistent', fp32=True), 'b-unfused': dict(mass='consistent', det=True),
        'ab': dict(mass='lumped', det=True, fused=True), 'abc': dict(mass='lumped', det=True, fused=True, affine=True),
        'abcd': dict(mass='lumped', det=True, fused=True, affine=True, fp32=True),
        'abd': dict(mass='lumped', det=True, fused=True, fp32=True), 'ab-unfused': dict(mass='lumped', det=True)}
MS_PER_STEP = {'consistent': 11.9, 'lumped': 5.8}                       # measured in (a); used for the run estimates


def _free_gb():
    import psutil
    return psutil.virtual_memory().available/1e9


def build(case, cfg):
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.q5_fast_ops import FastSlab, plate_storage
    from traxis.sparse_pzt import build_body
    import cupy as cp
    c = CFGS[cfg]; mname, defect, kind = S5.CASES[case]; m = S5.MESHES[mname]
    pz = [dict(c=(x, 0.), R=.0035, **m['pzt']) for x in (S5.XA, S5.XB)]
    mesh = build_mesh(S5.LX, S5.LY, m['h'], S5.TH, pzt_patches=pz, recess=dict(c=(S5.XR, 0.), R=S5.RR, depth=S5.DEPTH, **m['recess']))
    hm, _ = plate_material(); pm, _ = pzt_material()
    base, fixed, info = host_system(mesh, hm, defect=defect, deterministic=True)
    plate = None
    if c.get('affine') or c.get('fp32'):
        plate = plate_storage(mesh, hm, defect=defect, affine=bool(c.get('affine')), fp32=bool(c.get('fp32')))
        base.stiffness.storage = plate; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    first = 3*len(mesh.points); bodies = []
    for p, e in zip(mesh.patches, ('voltage', 'open')):
        b = build_body(mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                       first_dof=first, bond=S5.bond(), body_mass=c['mass']); bodies.append(b); first = b.next_dof
    eta = frame_eta(mesh.points, S5.LX, S5.LY, S5.W); probes = []
    for z in (S5.TH, 0.):
        for x, y in S5.PROBES.values():
            q = np.array([x, y, z]); k = int(np.argmin(np.linalg.norm(mesh.points-q, axis=1)))
            if np.linalg.norm(mesh.points[k]-q) > 1e-9: raise ValueError(f'probe {q} is not a node')
            probes.append(k)
    slab = FastSlab(base, fixed, bodies, eta, iterations=(50, 64), det_cg=bool(c.get('det')), plate=plate)
    return slab, np.array(probes), info, mesh


def _plate_bytes(st):
    if hasattr(st, 'device_bytes'): return st.device_bytes()
    return int(sum(getattr(st, a).nbytes for a in ('derivative', 'indices', 'inverse', 'volume', 'ptr', 'base', 'contrib')))


def run(case, cfg, rep=False, long=False):
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.time_step import coupled_step
    c = CFGS[cfg]; steps = STEPS_LONG if long else STEPS
    tag = f'{case}-{cfg}'+('-rep' if rep else '')+('-350' if long else '')
    OUT.mkdir(parents=True, exist_ok=True); path = OUT/f'{tag}.npz'
    est = steps*MS_PER_STEP[c['mass']]*1e-3*(.8 if c.get('fp32') else 1.)
    print(f'ESTIMATE {tag}: 2.62M DOFs, {steps} steps at {DT*1e9:.4f} ns, ~{est:.0f} s (+~40 s setup), < 2 GB RAM, < 2.5 GB device; '
          f'free RAM {_free_gb():.1f} GB', flush=True)
    if est > 560: raise RuntimeError('estimate above the 10-min small-test limit: not running')
    with PeakMonitor() as mon:
        t0 = time.perf_counter(); slab, probes, info, mesh = build(case, cfg); build_s = time.perf_counter()-t0
        _, own = coupled_step(slab, None, log=None); _, tsrep = coupled_step(slab, DT, policy='raise', log=None)
        imp = np.zeros(steps); imp[0] = 1.
        kw = dict(actuator=0, receivers=(1, 0), probes=probes, residual_check_every=1000, log=lambda s: None)
        t0 = time.perf_counter()
        r = slab.run_fused(DT, imp, steps, **kw) if c.get('fused') else slab.run(DT, imp, steps, **kw)
        wall = time.perf_counter()-t0; fin = slab.group.residuals()
        resid = max([max(x['potential'], x['mass']) for x in slab.residual_log]+[max(fin.values())])
        g = slab.group
        mem = dict(plate_storage_bytes=_plate_bytes(slab.st), body_group_bytes=int(g.device_bytes()),
                   plate=getattr(slab.st, 'report', None))
        its = dict(potential=g.it_d, mass=g.it_m, damped_mass=getattr(g, 'it_c', None))
        n = int(slab.n); del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    meta = dict(case=case, cfg=cfg, options=c, tag=tag, dt_s=DT, steps=steps, own_time_step=own, time_step=tsrep, build_s=build_s,
                wall_s=wall, s_per_step=wall/steps, max_cg_residual=resid, final_cg_residuals=fin, cg=its, dofs=n, memory=mem, **mon.peaks())
    np.savez(path, disp=r.disp, volt=r.volt, dt=DT, meta=json.dumps(meta, default=str))
    print('DONE', tag, f"{wall:.1f} s ({wall/steps*1e3:.2f} ms/step), own stable dt {own['stable_dt_s']*1e9:.4f} ns, CG {its}, "
          f"residual {resid:.1e}, RSS {meta['peak_rss_bytes']/1e9:.2f} GB, device {meta['peak_device_used_bytes']/1e9:.2f} GB", flush=True)


# ---------------------------------------------------------------------------------------------------------- bitcheck
def bitcheck():
    """Fused vs unfused with deterministic CG, 2000 steps, consistent and lumped: records and final state bitwise."""
    import cupy as cp
    out = {}; n = 2000; imp = np.zeros(n); imp[0] = 1.
    print(f'ESTIMATE bitcheck: 4 x {n} layout steps, ~2 min, < 2 GB RAM / device; free RAM {_free_gb():.1f} GB', flush=True)
    for cfg in ('b', 'ab'):
        slab, probes, _, _ = build('C-D', cfg); kw = dict(actuator=0, receivers=(1, 0), probes=probes, log=lambda s: None)
        t0 = time.perf_counter(); r0 = slab.run(DT, imp, n, **kw); cp.cuda.Device().synchronize(); t_un = time.perf_counter()-t0
        t0 = time.perf_counter(); r1 = slab.run_fused(DT, imp, n, **kw); t_fu = time.perf_counter()-t0
        same = bool(np.array_equal(r0.disp, r1.disp) and np.array_equal(r0.volt, r1.volt))
        same_bits = bool(np.array_equal((r0.disp+0.).view(np.int64), (r1.disp+0.).view(np.int64)) and
                         np.array_equal((r0.volt+0.).view(np.int64), (r1.volt+0.).view(np.int64)))
        out[cfg] = dict(steps=n, records_equal=same, records_bitwise_after_signed_zero_normalisation=same_bits,
                        unfused_ms_per_step=t_un/n*1e3, fused_ms_per_step=t_fu/n*1e3)
        print(cfg, out[cfg], flush=True); del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'bitcheck.json').write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------------------- profile
def _gpu_time(fn, reps=50, warm=3):
    import cupy as cp
    for _ in range(warm): fn()
    a, b = cp.cuda.Event(), cp.cuda.Event(); a.record()
    for _ in range(reps): fn()
    b.record(); b.synchronize(); return cp.cuda.get_elapsed_time(a, b)/reps*1e-3


def profile():
    import cupy as cp
    from traxis.material_config import plate_material
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_fast_ops import DeterministicBodyGroup, plate_storage
    from traxis.sparse_pzt import BodyGroup
    print(f'ESTIMATE profile: layout C-D build x2, 4 plate storages, body groups up to 16 half bodies (~1.5 GB device), '
          f'~3-4 GB RAM, ~4 min; free RAM {_free_gb():.1f} GB', flush=True)
    res = {}
    with PeakMonitor() as mon:
        slab, probes, info, mesh = build('C-D', 'b-unfused'); hm, _ = plate_material(); ns = len(mesh.points)
        x = cp.asarray(np.random.default_rng(0).random(3*ns)-.5); y = cp.empty(3*ns)
        st0 = slab.st; res['plate'] = {'production_deterministic': dict(s=_gpu_time(lambda: st0._launch(x, y, 1.), 100),
                                                                         bytes=_plate_bytes(st0), elements=int(st0.ne))}
        from traxis.deterministic_mapped import _GATHER
        kg = cp.RawKernel(_GATHER, 'gather')
        res['plate']['gather_only_s'] = _gpu_time(lambda: kg(((3*ns+255)//256,), (256,), (st0.ptr, st0.base, st0.contrib, y,
                                                                                          np.int64(ns), np.int32(st0.n))), 100)
        for nm, kw in (('fp64', {}), ('affine', dict(affine=True)), ('fp32', dict(fp32=True)), ('affine_fp32', dict(affine=True, fp32=True))):
            st = plate_storage(mesh, hm, defect=True, **kw); R = st.real; s1 = np.float64(1.); nsl = np.int64(ns)
            row = dict(s=_gpu_time(lambda: st._launch(x, y, 1.), 100), bytes=st.device_bytes(), **st.report)
            if st.n_gen:
                row['general_s'] = _gpu_time(lambda: st.k_gen((st.n_gen,), (256,), (st.D, st.indices, st.inverse, st.volume, x, st.contrib,
                                                              nsl, R(st.lam), R(st.mu), s1, np.int32(st.n_gen), st.gen)), 100)
            if st.n_uni:
                row['affine_s'] = _gpu_time(lambda: st.k_aff((st.n_uni,), (256,), (st.D, st.w1, st.indices, st.cls, st.tab, x, st.contrib,
                                                             nsl, R(st.lam), R(st.mu), s1, np.int32(st.n_uni), st.uni)), 100)
            res['plate'][nm] = row; print(nm, row, flush=True); del st; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        # bodies: the layout pair and an 8-full-PZT-size group (16 half bodies), atomic vs deterministic CG, consistent vs lumped
        from traxis.layout_slab import build_mesh
        from traxis.material_config import pzt_material
        from traxis.pzt_receiver import DiskGeometry
        from traxis.sparse_pzt import build_body
        pm, _ = pzt_material(); D = slab.group.dvec; fixed_host = None
        Dh = slab.Dvec.get()[:slab.nh]; del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        m = S5.MESHES['coarse']; pz = [dict(c=(x_, 0.), R=.0035, **m['pzt']) for x_ in (S5.XA, S5.XB)]
        from traxis.layout_slab import host_system
        mesh2 = build_mesh(S5.LX, S5.LY, m['h'], S5.TH, pzt_patches=pz, recess=dict(c=(S5.XR, 0.), R=S5.RR, depth=S5.DEPTH, **m['recess']))
        fixed = np.zeros(3*len(mesh2.points), bool); fixed[len(mesh2.points)+np.flatnonzero(abs(mesh2.points[:, 1]) < 1e-12)] = True
        res['body'] = {}
        for mass in ('consistent', 'lumped'):
            first = 3*len(mesh2.points); bodies = []
            for p, e in zip(mesh2.patches, ('voltage', 'open')):
                b = build_body(mesh2, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                               first_dof=first, bond=S5.bond(), body_mass=mass); bodies.append(b); first = b.next_dof
            for size, bl in (('2_half', bodies), ('16_half', bodies*8)):
                for det in (False, True):
                    g = (DeterministicBodyGroup if det else BodyGroup)(bl, Dh, cp, (50, 64)); g.set_damping_dt(DT)
                    u = cp.asarray(np.random.default_rng(1).random(g.N)-.5)
                    row = dict(stiffness_s=_gpu_time(lambda: (g.u_in.__setitem__(Ellipsis, u), g.graphs['stiffness'].launch()), 50),
                               damped_mass_s=_gpu_time(lambda: (g.r_in.__setitem__(Ellipsis, u), g.graphs['mass_c'].launch()), 50),
                               damper_s=_gpu_time(lambda: g.damper(u), 50), voltages_s=_gpu_time(lambda: g.voltages(u), 50),
                               it_c=g.it_c, N=int(g.N), nnz={k: int(v.nnz) for k, v in g.g.items()}, device_bytes=int(g.device_bytes()))
                    key = f"{mass}_{size}_{'det' if det else 'atomic'}"; res['body'][key] = row; print(key, row, flush=True)
                    del g; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
            del bodies; gc.collect()
    res['peaks'] = mon.peaks(); res['layout_dofs_plate'] = 3*ns
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'profile.json').write_text(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------- compare
def _load(path):
    d = dict(np.load(path)); d['meta'] = json.loads(str(d['meta'])); return d


def _rows(A, B, Ah=None, Bh=None, chan=None, freqs=S5.FREQS, interval=None, window_end=None):
    from traxis.mesh_pass_metrics import compare
    from traxis.packet_arrival import arrival_row
    from traxis.record_time import burst_response
    chan = chan or S5.channels; dt = float(B['dt'])
    if float(A['dt']) != dt: raise ValueError('dt differs')
    CA, CB = chan(A), chan(B); CAh = chan(Ah) if Ah is not None else None; CBh = chan(Bh) if Bh is not None else None; rows = []
    for q in CB:
        for fc in freqs:
            ya = CA[q]-(CAh[q] if CAh else 0.); yb = CB[q]-(CBh[q] if CBh else 0.)
            t, yl = burst_response(ya, dt, fc); _, yr = burst_response(yb, dt, fc)
            we = float(t[-1]) if window_end is None else window_end
            row = compare(t, yl, yr, fc, we, arrival=False)
            arr = arrival_row(t, yl, yr, fc, limit_periods=ARRIVAL, interval=interval)
            row.update(quantity=q, packet_arrival_max_periods=arr['packet_arrival_max_periods'], packet_pairs=len(arr['packet_pairs']),
                       packet_unmatched=arr['packet_unmatched'], ambiguous_splits=len(arr['ambiguous_splits']),
                       tallest_peak_difference_periods=arr['tallest_peak_difference_periods'], packet_arrival_pass=arr['packet_arrival_pass'])
            rows.append(row)
    return rows


def judge(rows, env_limit=ENV):
    def worst(k, absv=False):
        v = [r for r in rows if r.get(k) is not None]
        if not v: return None
        r = max(v, key=lambda r: abs(r[k])); return dict(value=abs(r[k]) if absv else r[k], quantity=r['quantity'], f_khz=r['frequency_hz']/1e3)
    fails = [(r['quantity'], r['frequency_hz']/1e3) for r in rows
             if not (r['envelope_relative'] is not None and r['envelope_relative'] <= env_limit and r['phase_periods'] <= PHASE
                     and r['packet_arrival_pass'])]
    return dict(rows=len(rows), pass_=not fails, failures=fails, worst_envelope=worst('envelope_relative'), worst_phase=worst('phase_periods'),
                worst_packet_arrival=worst('packet_arrival_max_periods'), worst_tallest_peak=worst('tallest_peak_difference_periods', True),
                unmatched_packets=sum(len(r['packet_unmatched']) for r in rows), ambiguous_splits=sum(r['ambiguous_splits'] for r in rows))


def _bitwise(a, b):
    return {k: dict(identical=bool(np.array_equal(a[k], b[k])), max_rel_to_peak=float(abs(a[k]-b[k]).max()/abs(b[k]).max())) for k in ('disp', 'volt')}


def compare_all():
    ref = {c: _load(OUT_A/f'{c}-consistent.npz') for c in ('C-D', 'C-H')}
    src = {'a': lambda c: OUT_A/f'{c}-lumped.npz'}
    for cfg in ('b', 'c', 'd', 'ab', 'abc', 'abcd', 'c-v1', 'abc-v1', 'abcd-v1'): src[cfg] = (lambda cfg: lambda c: OUT/f'{c}-{cfg}.npz')(cfg)
    res = dict(criteria=dict(envelope_per_method=ENV, envelope_stack=ENV_TOTAL, phase_periods=PHASE, packet_arrival_periods=ARRIVAL,
                             frequencies_khz=[f/1e3 for f in S5.FREQS], channels=7, window='whole 110 us record'), methods={})
    for m, f in src.items():
        if not (f('C-D').exists() and f('C-H').exists()): print('missing', m, flush=True); continue
        T = {c: _load(f(c)) for c in ('C-D', 'C-H')}; lim = ENV if m in ('a', 'b', 'c', 'd', 'c-v1') else ENV_TOTAL; r = {}
        for tag, rows in (('defect', _rows(T['C-D'], ref['C-D'])), ('healthy', _rows(T['C-H'], ref['C-H'])),
                          ('defect_minus_healthy', _rows(T['C-D'], ref['C-D'], T['C-H'], ref['C-H']))):
            r[tag] = dict(summary=judge(rows, lim), rows=rows)
        meta = {c: T[c]['meta'] for c in T} if 'meta' in T['C-D'] else {}
        r['pass_'] = all(r[t]['summary']['pass_'] for t in ('defect', 'healthy', 'defect_minus_healthy')); r['envelope_limit'] = lim
        r['runs'] = {c: {k: meta[c].get(k) for k in ('wall_s', 's_per_step', 'max_cg_residual', 'cg', 'peak_rss_bytes', 'peak_device_used_bytes',
                                                       'memory', 'own_time_step')} for c in meta}
        res['methods'][m] = r
        print(m, 'PASS' if r['pass_'] else 'FAIL', {t: {k: r[t]['summary'][k] for k in ('worst_envelope', 'worst_phase', 'worst_packet_arrival',
                                                                                         'unmatched_packets', 'failures')}
                                                    for t in ('defect', 'healthy', 'defect_minus_healthy')}, flush=True)
    rp = {}
    for a, b in (('C-D-b', 'C-D-b-rep'), ('C-D-ab', 'C-D-ab-rep')):
        if (OUT/f'{a}.npz').exists() and (OUT/f'{b}.npz').exists(): rp[f'{a} vs {b}'] = _bitwise(_load(OUT/f'{a}.npz'), _load(OUT/f'{b}.npz'))
    rp['C-D-lumped vs C-D-lumped-rep (a, atomic CG)'] = _bitwise(_load(OUT_A/'C-D-lumped.npz'), _load(OUT_A/'C-D-lumped-rep.npz'))
    rp['C-D-consistent vs C-D-consistent-rep (reference, atomic CG)'] = _bitwise(_load(OUT_A/'C-D-consistent.npz'), _load(OUT_A/'C-D-consistent-rep.npz'))
    res['reproducibility'] = rp; print(json.dumps(rp, indent=1), flush=True)
    # FP32 error growth over the full 350 us record (defect, layout): FP32 stack vs the same stack in FP64
    if (OUT/'C-D-ab-350.npz').exists() and (OUT/'C-D-abd-350.npz').exists():
        A, B = _load(OUT/'C-D-abd-350.npz'), _load(OUT/'C-D-ab-350.npz'); g = {}
        for te in (110e-6, 230e-6, 350e-6):
            g[f'{te*1e6:.0f}us'] = judge(_rows(A, B, interval=(0., te), window_end=te))
        res['fp32_growth_350us'] = g; print('fp32 growth', {k: (v['worst_envelope'], v['worst_phase'], v['worst_packet_arrival']) for k, v in g.items()}, flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'compare.json').write_text(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------- (e) slab
SLAB = dict(Lx=.15, Ly=.04, h=.0025, src=(.02, 0.), probes=(.05, .08, .11, .14), T=350e-6)
MULTS = (1, 2, 3, 4)


def _slab_system():
    from traxis.layout_slab import build_mesh, host_system
    from traxis.material_config import plate_material
    mesh = build_mesh(SLAB['Lx'], SLAB['Ly'], SLAB['h'], S5.TH); hm, _ = plate_material()
    base, fixed, info = host_system(mesh, hm, deterministic=True); ns = len(mesh.points); p = mesh.points
    node = lambda x, y, z: int(np.argmin(np.linalg.norm(p-np.array([x, y, z]), axis=1)))
    src = 2*ns+node(*SLAB['src'], S5.TH); probes = [node(x, 0., z) for z in (S5.TH, 0.) for x in SLAB['probes']]
    return mesh, base, fixed, info, src, np.array(probes)


def slab(scheme):
    """Patch-free uniform half slab (150 x 40 mm, h 2.5 mm, free edges, u_y = 0 on y = 0), undamped. Unit z impulse at the
    source node as an initial velocity v0 = M^-1 e (u0 = 0), 5th-order Taylor start for every scheme; record slot k = u^(k+1).
    CD: u+ = 2u - u- - dt^2 A u;  ME4: u+ = 2u - u- - dt^2 A u + dt^4/12 A^2 u  (A = M^-1 K on the free DOFs).
    scheme: ref (ME4 at dt0/2), cd (CD at 1-4 x dt0), me4 (ME4 at 1-4 x dt0); dt0 = the layout step 4.6124 ns."""
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    mesh, base, fixed, info, src, probes = _slab_system(); st = base.stiffness.storage; ns = len(mesh.points); n = 3*ns
    keep = cp.asarray((~fixed).astype(float)); minv = cp.asarray(1/base.mass_diagonal)*keep
    idx = cp.asarray(np.concatenate([probes+c*ns for c in range(3)])); P = len(probes)
    jobs = [('me4', .5)] if scheme == 'ref' else [(scheme, m) for m in MULTS]
    cost = {'cd': 1, 'me4': 2}; tot = sum(math.ceil(SLAB['T']/(DT*m))*cost[s] for s, m in jobs)
    print(f"ESTIMATE slab {scheme}: {n/1e6:.2f}M DOFs, {tot} operator applications, ~{tot*0.85e-3*n/0.8e6:.0f} s, < 1.5 GB RAM, "
          f"< 1.5 GB device; host stable dt {info['host_dt_s']*1e9:.2f} ns; free RAM {_free_gb():.1f} GB", flush=True)
    y = cp.empty(n); OUT.mkdir(parents=True, exist_ok=True)

    def A(x, out):
        st._launch(x, out, 1.); out *= minv; return out
    with PeakMonitor() as mon:
        for s, m in jobs:
            dt = DT*m; steps = math.ceil(SLAB['T']/dt)
            if s == 'cd' and dt > info['host_dt_s']: raise ValueError('CD step above the host limit')
            if s == 'me4' and dt > math.sqrt(3)*info['host_dt_s']: raise ValueError('ME4 step above its limit')
            v0 = cp.zeros(n); v0[src] = 1.; v0 *= minv; a1 = A(v0, cp.empty(n)).copy(); a2 = A(a1, cp.empty(n)).copy()
            uo = cp.zeros(n); u = dt*v0 - dt**3/6*a1 + dt**5/120*a2; rec = cp.zeros((steps, 3*P)); rec[0] = u[idx]
            t1 = cp.empty(n); t2 = cp.empty(n); t0 = time.perf_counter(); d2 = dt*dt; d4 = d2*d2/12
            for k in range(1, steps):
                A(u, t1)
                if s == 'me4':
                    A(t1, t2); un = 2*u-uo-d2*t1+d4*t2
                else: un = 2*u-uo-d2*t1
                uo, u = u, un; rec[k] = u[idx]
            cp.cuda.Device().synchronize(); wall = time.perf_counter()-t0
            np.savez(OUT/f'slab-{s}-{m:g}.npz', rec=cp.asnumpy(rec).reshape(steps, 3, P), dt=dt,
                     meta=json.dumps(dict(scheme=s, mult=m, dt_s=dt, steps=steps, wall_s=wall, s_per_step=wall/steps, dofs=n,
                                          host_dt_s=info['host_dt_s'])))
            print('DONE slab', s, m, f'{steps} steps, {wall:.1f} s, {wall/steps*1e3:.3f} ms/step', flush=True)
    print('peaks', mon.peaks(), flush=True)


def _slab_channels(rec):
    d = rec['rec']; k = len(SLAB['probes']); dt = float(rec['dt']); out = {}
    for i, x in enumerate(SLAB['probes']):
        out[f'S0 x={x*1e3:.0f}'] = dt*(d[:, 0, i]+d[:, 0, k+i])/2; out[f'A0 x={x*1e3:.0f}'] = dt*(d[:, 2, i]+d[:, 2, k+i])/2
    return out


def slab_compare():
    """Bursts at each run's own dt (impulse response h = dt * u), sampled on the common grid 12 dt0 (exact sub-sampling, no
    interpolation), compared with mesh_pass_metrics.compare and the packet-matched arrival at 110 us and 350 us."""
    from traxis.mesh_pass_metrics import compare
    from traxis.packet_arrival import arrival_row
    from traxis.record_time import burst_response
    G = 12*DT; recs = {(s, m): dict(np.load(OUT/f'slab-{s}-{m:g}.npz')) for s, m in [('me4', .5)]+[(s, m) for s in ('cd', 'me4') for m in MULTS]}
    bursts = {}
    for key, r in recs.items():
        ch = _slab_channels(r); dt = float(r['dt']); stride = int(round(G/dt)); bursts[key] = {}
        for q, h in ch.items():
            for fc in S5.FREQS:
                t, y = burst_response(h, dt, fc); bursts[key][(q, fc)] = y[stride-1::stride]
    res = dict(grid_s=G, cases={}, timing={f'{s}-{m:g}': json.loads(str(r['meta'])) for (s, m), r in recs.items()})
    for refkey, rname in ((('me4', .5), 'vs_exact (ME4 at dt0/2)'), (('cd', 1), 'vs_reference_scheme (CD at dt0)')):
        for key in recs:
            if key == refkey or key == ('me4', .5): continue
            for te in (110e-6, 350e-6):
                rows = []
                for (q, fc), y in bursts[key].items():
                    yr = bursts[refkey][(q, fc)]; L = min(len(y), len(yr)); t = (np.arange(L)+1)*G
                    row = compare(t, y[:L], yr[:L], fc, te, arrival=False)
                    arr = arrival_row(t, y[:L], yr[:L], fc, limit_periods=ARRIVAL, interval=(0., te))
                    row.update(quantity=q, packet_arrival_max_periods=arr['packet_arrival_max_periods'], packet_arrival_pass=arr['packet_arrival_pass'],
                               packet_unmatched=arr['packet_unmatched'], ambiguous_splits=len(arr['ambiguous_splits']),
                               tallest_peak_difference_periods=arr['tallest_peak_difference_periods'])
                    rows.append(row)
                s = judge(rows); res['cases'][f'{key[0]} {key[1]}x {rname} {te*1e6:.0f}us'] = s
                print(f'{key[0]} {key[1]}x {rname} {te*1e6:.0f}us', 'PASS' if s['pass_'] else 'FAIL',
                      {k: s[k] for k in ('worst_envelope', 'worst_phase', 'worst_packet_arrival')}, flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'slab_compare.json').write_text(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------- mesh counts
def meshcount():
    """DOFs and uniform-cell counts for the projections: full-plate coarse half (reference geometry) and the 8-PZT full
    model (estimated from the half-plate pieces: uniform plate + patch increments)."""
    from examples import q5_fullplate_runs as F
    from traxis.layout_slab import build_mesh
    from traxis.tensor_hex import line_rule
    print(f'ESTIMATE meshcount: 4 coarse half-plate meshes on the CPU, ~2 GB RAM, ~2 min; free RAM {_free_gb():.1f} GB', flush=True)
    m = F.MESHES['coarse']; g = line_rule(5)[0]; ref1 = (g+1)/2

    def counts(pz, rec):
        mesh = build_mesh(F.LX, F.LY, m['h'], F.TH, pzt_patches=pz, recess=rec)
        X = mesh.X.reshape(-1, 6, 6, 6, 3); x0 = X[:, 0, 0, 0]
        ei, ej, ek = X[:, -1, 0, 0]-x0, X[:, 0, -1, 0]-x0, X[:, 0, 0, -1]-x0          # reference-axis edge vectors
        lin = (x0[:, None, None, None]+ref1[None, :, None, None, None]*ei[:, None, None, None]
               +ref1[None, None, :, None, None]*ej[:, None, None, None]+ref1[None, None, None, :, None]*ek[:, None, None, None])
        tol = 1e-12*np.abs(X).max()
        aligned = np.all([(np.abs(e) > tol).sum(axis=1) == 1 for e in (ei, ej, ek)], axis=0)
        uni = aligned & (np.abs(X-lin).max(axis=(1, 2, 3, 4)) <= tol)
        r = dict(dofs=3*len(mesh.points), elements=len(mesh.elements), uniform=int(uni.sum())); del mesh, X; gc.collect(); return r
    pz = [dict(c=(x, 0.), R=F.RPZT, **m['pzt']) for x in (F.XA, F.XB)]; rec = dict(c=(F.XR, 0.), R=F.RR, depth=F.DEPTH, **m['recess'])
    res = dict(plain=counts([], None), two_half_pzts=counts(pz, None), recess_only=counts([], rec), reference=counts(pz, rec))
    p, q, r_ = res['plain'], res['two_half_pzts'], res['recess_only']
    d_pz = {k: (q[k]-p[k])/2 for k in ('dofs', 'elements', 'uniform')}; d_rec = {k: r_[k]-p[k] for k in ('dofs', 'elements', 'uniform')}
    # full model: whole 500 x 500 mm plate (twice the half plate), 8 full PZTs (= 16 half-PZT increments), one full recess (2 halves)
    full8 = {k: 2*p[k]+16*d_pz[k]+2*d_rec[k] for k in ('dofs', 'elements', 'uniform')}
    res.update(half_pzt_increment=d_pz, half_recess_increment=d_rec, full_model_8pzt_estimate=full8,
               note='full model = 2 x half plate + 16 half-PZT + 2 half-recess increments (estimate; no symmetry plane, patches not overlapping)')
    print(json.dumps(res, indent=1), flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'meshcount.json').write_text(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------------------------------------------------- projections
# Measured on the 3060 Ti: layout runs (this round and (a)), component profile, full-plate reference C-D/C-H 30.7 ms/step
# (16,781,564 DOFs). H100 values are roofline PROJECTIONS (H100 SXM: 3.35 TB/s at 85% for streaming / 70% for the plate
# kernel, FP64 33.5 TFLOP/s and FP32 67 TFLOP/s at 70%, same kernel latency as the 3060 Ti, CPU enqueue floor).
H100 = dict(bw=3.35e12, eff_stream=.85, eff_kernel=.70, fp64=33.5e12, fp32=67e12, eff_flop=.70)
R3060_STREAM = 391e9                                    # measured CD-update bandwidth (speed investigation)
FLOP_PT = dict(general=401, affine=272)                 # per GLL point, counted from the source (FMA = 2)
BYTES_PT = dict(general64=132, general32=92, affine=52, gather=32)   # minimum traffic per GLL point (model)
ENQUEUE = dict(unfused=1.07e-3, fused=.95e-3)          # CPU enqueue per step: measured unfused; fused = minus ~10 ops x 11.7 us (est.)
FULL_REF_MS, FULL_STEPS, FULL_DOFS = 30.71, 75892, 16781564


def _layout_time(cfg):
    if cfg == 'ref': p = [OUT_A/'C-D-consistent.npz', OUT_A/'C-H-consistent.npz']
    elif cfg == 'a': p = [OUT_A/'C-D-lumped.npz', OUT_A/'C-H-lumped.npz']
    else: p = [OUT/f'C-D-{cfg}.npz', OUT/f'C-H-{cfg}.npz']
    v = [json.loads(str(np.load(x)['meta']))['s_per_step'] for x in p if x.exists()]
    return float(np.mean(v)) if v else None


def project():
    from examples import q5_fullplate_runs as F
    from traxis.dispersion import wavenumber_rad_m
    from traxis.material_config import plate_material
    from traxis.record_time import burst_response
    P = json.loads((DOCS/'profile.json').read_text()); MC = json.loads((DOCS/'meshcount.json').read_text())
    B = json.loads((DOCS/'bitcheck.json').read_text()); pl, bo = P['plate'], P['body']; n_lay = P['layout_dofs_plate']
    cfgs = {'ref': dict(mass='consistent'), 'a': dict(mass='lumped'), **{k: CFGS[k] for k in ('b', 'c', 'd', 'ab', 'abc', 'abcd')}}
    T = {c: _layout_time(c) for c in cfgs}
    # --- body cost per step (fixed; 3060 Ti): reference from the speed investigation's instrumented step (mass solve 6.782 +
    # stiffness 1.274 + dashpot 0.397 ms); lumped and deterministic-CG changes from measured layout step-time differences.
    B_REF = 8.453e-3; d_lump = T['ref']-T['a']
    d_det = dict(consistent=B['b']['unfused_ms_per_step']*1e-3-T['ref'], lumped=B['ab']['unfused_ms_per_step']*1e-3-T['a'])
    fused_saving = dict(consistent=(B['b']['unfused_ms_per_step']-B['b']['fused_ms_per_step'])*1e-3,
                        lumped=(B['ab']['unfused_ms_per_step']-B['ab']['fused_ms_per_step'])*1e-3)
    det_micro = lambda mass, size: sum(bo[f'{mass}_{size}_det'][k] for k in ('stiffness_s', 'damped_mass_s', 'damper_s', 'voltages_s'))
    ratio16 = {m: det_micro(m, '16_half')/det_micro(m, '2_half') for m in ('consistent', 'lumped')}
    # H100 body: latency floor (same as 3060 Ti) + bandwidth part / (H100 streaming / 3060 streaming)
    bwr = R3060_STREAM/(H100['bw']*H100['eff_stream'])
    hb = {}
    for m in ('consistent', 'lumped'):
        b2, b16 = det_micro(m, '2_half'), det_micro(m, '16_half'); unit = (b16-b2)/14; lat = max(b2-2*unit, 0.)
        hb[m] = {s: (lat+nb*unit*bwr)/(lat+nb*unit) for s, nb in (('2_half', 2), ('16_half', 16))}
    # plate kernel per element (micro, 3060 Ti) for the H100 split of the plate-proportional part
    k_el = {'64': pl['fp64']['general_s']/pl['fp64']['elements'], '32': pl['fp32']['general_s']/pl['fp32']['elements']}
    k_aff = {'64': pl['affine']['affine_s']/pl['affine']['uniform_cells'], '32': pl['affine_fp32']['affine_s']/pl['affine_fp32']['uniform_cells']}
    meshes = {'full_plate_coarse_half': dict(n=MC['reference']['dofs'], E=MC['reference']['elements'], U=MC['reference']['uniform'], size='2_half'),
              'full_model_8pzt': dict(n=MC['full_model_8pzt_estimate']['dofs'], E=MC['full_model_8pzt_estimate']['elements'],
                                      U=MC['full_model_8pzt_estimate']['uniform'], size='16_half')}
    E_lay = pl['production_deterministic']['elements']; U_lay = 5662
    out = dict(model='T_step = B_cfg(bodies, fixed) + p_cfg * plate DOFs. B_ref = 8.453 ms (speed investigation, instrumented); '
                     'B_cfg = B_ref - (lumped: measured layout difference ref - a) + (det CG: measured layout difference, bitcheck); '
                     'p_cfg = (measured layout ms/step - B_cfg) / layout plate DOFs. 8-PZT bodies: B_cfg x (16-half / 2-half) deterministic '
                     'micro-timing ratio. H100: plate kernel roofline (bytes/flop model) + remaining plate-proportional part and the body '
                     'bandwidth part scaled by streaming bandwidth (x %.3f), body latency floor unchanged, CPU enqueue floor. Layout ms/step '
                     'MEASURED; everything on the full plate, the 8-PZT model and the H100 is PROJECTED.' % bwr,
               constants=dict(B_ref_s=B_REF, lumped_body_saving_s=d_lump, det_cg_cost_s=d_det, fused_saving_layout_s=fused_saving,
                              body_ratio_16_to_2=ratio16, h100=H100, h100_body_factor=hb, enqueue_s=ENQUEUE, full_steps=FULL_STEPS), configs={})
    for cfg, c in cfgs.items():
        if T[cfg] is None: continue
        Bc = B_REF-(d_lump if c['mass'] == 'lumped' else 0.)+(d_det[c['mass']] if c.get('det') else 0.)
        p = (T[cfg]-Bc)/n_lay; row = dict(layout_ms_per_step_measured=T[cfg]*1e3, body_ms=Bc*1e3, plate_ms_per_mdof=p*1e9)
        for mn, m in meshes.items():
            n, E, U = m['n'], m['E'], m['U']; Bm = Bc*(ratio16[c['mass']] if m['size'] == '16_half' else 1.)
            t3 = Bm+p*n
            pr = '32' if c.get('fp32') else '64'; Eg, Eu = (E-U, U) if c.get('affine') else (E, 0)
            kern3 = Eg*k_el[pr]+Eu*k_aff[pr]; stream3 = max(p*n-kern3, 0.)
            fl = 216*(Eg*FLOP_PT['general']+Eu*FLOP_PT['affine'])/((H100['fp64'] if pr == '64' else H100['fp32'])*H100['eff_flop'])
            by = 216*(Eg*(BYTES_PT['general64'] if pr == '64' else BYTES_PT['general32'])+Eu*BYTES_PT['affine']+E*BYTES_PT['gather'])
            kh = max(fl, by/(H100['bw']*H100['eff_kernel'])); sh = stream3*bwr; bh = Bm*hb[c['mass']][m['size']]
            th = max(kh+sh+bh, ENQUEUE['fused' if c.get('fused') else 'unfused'])
            row[mn] = dict(plate_dofs=n, ms_per_step_3060=t3*1e3, components_3060_ms=dict(bodies=Bm*1e3, plate=p*n*1e3, kernel_part=kern3*1e3),
                           ms_per_step_h100=th*1e3, components_h100_ms=dict(kernel=kh*1e3, stream=sh*1e3, bodies=bh*1e3),
                           minutes_per_run_3060=t3*FULL_STEPS/60, minutes_per_run_h100=th*FULL_STEPS/60)
        out['configs'][cfg] = row
    ref = out['configs']['ref']
    for cfg, row in out['configs'].items():
        row['speedup'] = dict(layout_measured=ref['layout_ms_per_step_measured']/row['layout_ms_per_step_measured'],
                              **{f'{mn}_3060': ref[mn]['ms_per_step_3060']/row[mn]['ms_per_step_3060'] for mn in meshes},
                              **{f'{mn}_h100': ref[mn]['ms_per_step_h100']/row[mn]['ms_per_step_h100'] for mn in meshes})
    out['checks'] = dict(full_plate_reference=dict(projected_ms=ref['full_plate_coarse_half']['ms_per_step_3060'], measured_ms=FULL_REF_MS),
                         full_plate_lumped=dict(projected_ms=out['configs']['a']['full_plate_coarse_half']['ms_per_step_3060'],
                                                measured_ms_partial_run=24.5))
    # memory (device): plate storage per element (measured in the runs) + 12 FP64 state vectors per DOF (model) + body group (measured)
    st = {}
    for cfg, f in (('ref', OUT/'C-D-b.npz'), ('c', OUT/'C-D-c.npz'), ('d', OUT/'C-D-d.npz'), ('cd', OUT/'C-D-abcd.npz')):
        st[cfg] = json.loads(str(np.load(f)['meta']))['memory']['plate_storage_bytes']/E_lay
    bg = {m: {s: bo[f'{m}_{s}_det']['device_bytes'] for s in ('2_half', '16_half')} for m in ('consistent', 'lumped')}
    mem = {}
    for cfg, c in cfgs.items():
        key = ('cd' if c.get('fp32') else 'c') if c.get('affine') else ('d' if c.get('fp32') else 'ref')
        mem[cfg] = {mn: (st[key]*m['E']+12*8*m['n']+bg[c['mass']][m['size']])/1e9 for mn, m in meshes.items()}
    out['memory_gb_model'] = dict(values=mem, display_context_gb=.9, check='full-plate reference measured peak device 3.82 GB incl. display',
                                  plate_storage_bytes_per_element=st, body_group_bytes=bg)
    # (e) LTS projection on the best stack: bulk plate at m x dt (ME4 or CD), patch region (phi of the plate cost) + bodies at dt
    slab = json.loads((DOCS/'slab_compare.json').read_text())
    tm = slab['timing']; cost_me4 = tm['me4-1']['s_per_step']/tm['cd-1']['s_per_step']; PHI, OVH = .085, .05
    lts = dict(assumptions=dict(patch_fraction_of_plate_cost=PHI, interface_overhead_of_plate_cost=OVH, me4_cost_per_step_vs_cd=cost_me4,
                                note='patch fraction from the speed investigation (8.5%, conservative: patch DOF increments are ~1.3% of the '
                                     'plate); interface overhead estimated; bodies stay at dt0'), rows={})
    base = 'abcd' if 'abcd' in out['configs'] else 'ab'
    for mn in meshes:
        r = out['configs'][base][mn]
        for dev, comp in (('3060', r['components_3060_ms']), ('h100', r['components_h100_ms'])):
            if dev == '3060': Bm, Pm = comp['bodies'], comp['plate']
            else: Bm, Pm = comp['bodies'], comp['kernel']+comp['stream']
            t0 = Bm+Pm
            for sch, cr in (('ME4', cost_me4), ('CD', 1.)):
                for mm in (2, 3, 4):
                    t = Bm+Pm*(PHI+(1-PHI)*cr/mm+OVH); lts['rows'][f'{mn} {dev} {sch} {mm}x'] = dict(ms_per_step_equivalent=t, speedup_vs_stack=t0/t)
    out['lts_projection'] = dict(stack=base, **lts)
    # (f) report-only: shorter record and a coarser mesh for 50-150 kHz
    hm, _ = plate_material(); lam = {f'{m} {f/1e3:.0f} kHz': 2*np.pi/wavenumber_rad_m(f, F.TH, m, hm) for m in ('A0', 'S0') for f in (150e3, 300e3)}
    late = {}
    for nm in ('C-D', 'C-H'):
        rec = dict(np.load(F.OUT/nm/'records.npz')); late[nm] = F._channels(rec); dt = float(rec['dt'])
    frac = {}
    for q in late['C-D']:
        for fc in F.FREQS:
            t, yd = burst_response(late['C-D'][q], dt, fc); _, yh = burst_response(late['C-H'][q], dt, fc)
            for tag, y in (('healthy', yh), ('defect_minus_healthy', yd-yh)):
                e = y**2; frac.setdefault(tag, []).append(dict(quantity=q, f_khz=fc/1e3, energy_after_200us=float(e[t > 200e-6].sum()/e.sum())))
    f_short = 200/350
    h_new = .0025*lam['A0 150 kHz']/lam['A0 300 kHz']
    out['f_report_only'] = dict(
        shorter_record=dict(steps_fraction=f_short, speedup=1/f_short,
                            energy_after_200us=dict(**{k: dict(median=float(np.median([r['energy_after_200us'] for r in v])),
                                                               max=max(v, key=lambda r: r['energy_after_200us'])) for k, v in frac.items()}),
                            rows=frac),
        coarser_mesh_50_150kHz=dict(wavelengths_m=lam, h_same_points_per_A0_wavelength_m=h_new, in_plane_dof_factor=(.0025/h_new)**2,
                                    note='bulk DOFs scale ~ (h0/h)^2 (thickness layering unchanged); PZT/recess patches, bodies and the '
                                         'coupled time step (set by the patches/bodies) unchanged; not convergence-qualified'))
    if 'ref' in out['configs']:
        for cfg in ('ref', 'ab', 'abcd'):
            if cfg not in out['configs']: continue
            r = out['configs'][cfg]['full_plate_coarse_half']; comp = r['components_3060_ms']; fct = out['f_report_only']['coarser_mesh_50_150kHz']['in_plane_dof_factor']
            now = comp['plate']+comp['bodies']; t_new = comp['plate']*fct+comp['bodies']
            out['f_report_only']['coarser_mesh_50_150kHz'][f'{cfg}_full_plate_3060_ms_per_step'] = dict(now=now, coarser=t_new, speedup=now/t_new)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'projections.json').write_text(json.dumps(out, indent=1, default=float))
    for cfg, row in out['configs'].items():
        print(cfg, {k: round(v, 2) for k, v in row['speedup'].items()},
              {mn: (round(row[mn]['minutes_per_run_3060'], 1), round(row[mn]['minutes_per_run_h100'], 2)) for mn in meshes}, flush=True)
    print('checks', out['checks'], flush=True); print('memory', json.dumps(out['memory_gb_model']['values']), flush=True)
    print('lts', json.dumps({k: (round(v['ms_per_step_equivalent'], 2), round(v['speedup_vs_stack'], 2)) for k, v in out['lts_projection']['rows'].items()}), flush=True)
    print('f coarse', {k: v for k, v in out['f_report_only']['coarser_mesh_50_150kHz'].items() if k != 'note'}, flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'run': run(sys.argv[2], sys.argv[3], rep='rep' in sys.argv[4:], long='long' in sys.argv[4:])
    elif a == 'bitcheck': bitcheck()
    elif a == 'profile': profile()
    elif a == 'compare': compare_all()
    elif a == 'slab': slab(sys.argv[2])
    elif a == 'slab-compare': slab_compare()
    elif a == 'meshcount': meshcount()
    elif a == 'project': project()
    else: raise SystemExit(__doc__)
