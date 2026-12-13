"""TEST-ONLY speedup round 2 on the Step 5 layout (small models). Nothing adopted, no default changed; the new options
live in traxis.q5_engine (off by default).

Base stack a+b+c+d = lumped PZT mass, deterministic CG + fused step, constant-geometry path, FP32 plate kernel
(round 1, outputs/q5-speedup-tests/{C-D,C-H}-abcd.npz). Original reference = consistent mass, FP64, current code
(outputs/q5-speedup-a/{C-D,C-H}-consistent.npz).

Criteria (fixed by the user before any result of this round): bursts (5-cycle Hann, exact convolution, (k+1) dt labels),
whole 110 us record; defect, healthy, defect - healthy; 7 channels; 8 frequencies 50-300 kHz, all judged:
  per method AND cumulative: envelope <= 0.3%, phase <= 0.002 periods, packet-matched arrival <= 0.005 periods.
  exact methods (i), (g), (h), (j): > 1e-9 relative difference = possible bug (investigate first).

Stages (each a fresh process; small-test limits <= 10 min, <= 6 GB VRAM):
  profile                         Step 0 per-step breakdown of a+b+c+d (and of the new stack)
  run CASE STACK                  one layout run with the engine (STACKS below)
  compare                         all comparisons -> docs/research-results/q5-speedup-tests-2/compare.json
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
from examples import q5_speedup_tests as T1

OUT = Path('outputs/q5-speedup-tests-2'); DOCS = Path('docs/research-results/q5-speedup-tests-2'); OUT1 = T1.OUT; OUTA = T1.OUT_A
DT, STEPS = T1.DT, T1.STEPS
ENV, PHASE, ARRIVAL, EXACT = 3e-3, 2e-3, 5e-3, 1e-9
# stack name -> engine options (all on the a+b+c+d base: lumped, det CG, affine, fp32)
STACKS = {
    'eng':          dict(),                                    # engine, every option off (must equal C-*-abcd bitwise)
    'g':            dict(graph=48),
    'i':            dict(condensed=True),
    'ig':           dict(condensed=True, graph=48),
    'ig-act1':      dict(condensed=True, graph=48, actuators=(1,)),
    'ig-rep':       dict(condensed=True, graph=48),
    'ig-h2':        dict(condensed=True, graph=48, actuators=(0, 1)),
    'ig-h4':        dict(condensed=True, graph=48, actuators=(0, 1, 0, 1)),
    'ig-h8':        dict(condensed=True, graph=48, actuators=(0, 1)*4),
    'ig-j':         dict(condensed=True, graph=48, dft=True),
    'ig-me4x2':     dict(condensed=True, graph=48, scheme='me4', mult=2),
    'ig-me4x3':     dict(condensed=True, graph=48, scheme='me4', mult=3, stability=True),
    'ig-me4x4':     dict(condensed=True, graph=48, scheme='me4', mult=4, stability=True),
    'ig-h2-me4x2':  dict(condensed=True, graph=48, actuators=(0, 1), scheme='me4', mult=2),
    # investigation of (i): the same pair on an FP64 plate kernel (a+b, FastPlateStorage general FP64 = bitwise the production kernel)
    'ig-me4x2-rep': dict(condensed=True, graph=48, scheme='me4', mult=2),
    'ab-eng':       dict(plate64=True),
    'ab-i':         dict(plate64=True, condensed=True),
}


def _free_gb():
    import psutil
    return psutil.virtual_memory().available/1e9


def build(case, *, mass='lumped', affine=True, fp32=True):
    """a+b+c+d FastSlab (det CG, FastPlateStorage) + the body list, as q5_speedup_tests.build('abcd')."""
    from traxis.layout_slab import build_mesh, frame_eta, host_system
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.q5_fast_ops import FastSlab, plate_storage
    from traxis.sparse_pzt import build_body
    import cupy as cp
    mname, defect, kind = S5.CASES[case]; m = S5.MESHES[mname]
    pz = [dict(c=(x, 0.), R=.0035, **m['pzt']) for x in (S5.XA, S5.XB)]
    mesh = build_mesh(S5.LX, S5.LY, m['h'], S5.TH, pzt_patches=pz, recess=dict(c=(S5.XR, 0.), R=S5.RR, depth=S5.DEPTH, **m['recess']))
    hm, _ = plate_material(); pm, _ = pzt_material()
    base, fixed, info = host_system(mesh, hm, defect=defect, deterministic=True)
    plate = plate_storage(mesh, hm, defect=defect, affine=affine, fp32=fp32)
    base.stiffness.storage = plate; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    first = 3*len(mesh.points); bodies = []
    for p, e in zip(mesh.patches, ('voltage', 'open')):
        b = build_body(mesh, p, DiskGeometry(p['c'], .0035, .0002, 'top', 1), 'half', pm, z_order=3, electrical=e, fixed=fixed,
                       first_dof=first, bond=S5.bond(), body_mass=mass); bodies.append(b); first = b.next_dof
    eta = frame_eta(mesh.points, S5.LX, S5.LY, S5.W); probes = []
    for z in (S5.TH, 0.):
        for x, y in S5.PROBES.values():
            q = np.array([x, y, z]); k = int(np.argmin(np.linalg.norm(mesh.points-q, axis=1)))
            if np.linalg.norm(mesh.points[k]-q) > 1e-9: raise ValueError(f'probe {q} is not a node')
            probes.append(k)
    slab = FastSlab(base, fixed, bodies, eta, iterations=(50, 64), det_cg=True, plate=plate)
    return slab, bodies, np.array(probes), info, mesh


def run(case, stack):
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_engine import Engine
    from traxis.time_step import coupled_step
    o = dict(STACKS[stack]); acts = o.get('actuators', (0,)); B = len(acts); mult = o.get('mult', 1); dt = DT*mult
    steps = math.ceil(STEPS/mult); stab = o.get('stability', False)
    if stab: steps = min(steps, 4000)
    tag = f'{case}-{stack}'; OUT.mkdir(parents=True, exist_ok=True)
    cost = (2. if o.get('scheme') == 'me4' else 1.)*(.75+.35*B)*2.6e-3*(1.8 if o.get('plate64') else 1.)
    print(f'ESTIMATE {tag}: 2.63M DOFs x B={B}, {steps} steps at {dt*1e9:.4f} ns, ~{steps*cost:.0f} s (+~60 s setup), '
          f'< 3 GB RAM, < {1.2+.25*B:.1f} GB device; free RAM {_free_gb():.1f} GB', flush=True)
    if steps*cost > 560: raise RuntimeError('estimate above the 10-min small-test limit')
    with PeakMonitor() as mon:
        t0 = time.perf_counter(); slab, bodies, probes, info, mesh = build(case, **(dict(affine=False, fp32=False) if o.get('plate64') else {}))
        eng = Engine(slab, bodies, actuators=acts, condensed=o.get('condensed', False), scheme=o.get('scheme', 'cd')); build_s = time.perf_counter()-t0
        _, own_cd = coupled_step(slab, None, log=None)
        st = dict(slab_stable_dt_s=own_cd['stable_dt_s'])
        if o.get('condensed'): st['engine_stable_dt_s'] = min(eng.stable_dt(200), eng.stable_dt(400))
        st['me4_limit_dt_s'] = math.sqrt(3)*st.get('engine_stable_dt_s', st['slab_stable_dt_s'])
        if o.get('scheme') != 'me4': coupled_step(slab, dt, policy='raise', log=None)
        print('stable steps', {k: f'{v*1e9:.4f} ns' for k, v in st.items()}, flush=True)
        imp = np.zeros(steps); imp[0] = 1.; P = list(probes); dft = None
        if o.get('dft'):
            ns = len(mesh.points); top = np.flatnonzero(abs(mesh.points[:, 2]-S5.TH) < 1e-12)
            sub = top[::max(1, len(top)//400)]; P = P+list(sub)
            bins = [int(round(f*steps*dt)) for f in S5.FREQS]
            dft = dict(dofs=np.concatenate([top+c*ns for c in range(3)]), bins=bins)
        plog = OUT/'progress'/f'{tag}.log'; plog.parent.mkdir(parents=True, exist_ok=True); plog.write_text('')

        def prog(done, total, el):
            with plog.open('a') as f: f.write(json.dumps(dict(phase='propagating', steps_completed=done, requested_steps=total, elapsed_seconds=el, detail=tag))+'\n')
        t0 = time.perf_counter()
        try:
            out = eng.run(dt, imp, steps, probes=np.array(P), graph=o.get('graph', 0), residual_check_every=0 if stab else 1000,
                          dft=dft, log=lambda s: None, progress=prog)
            status = 'completed'
        except ArithmeticError as e:
            out = None; status = f'stopped: {e}'
        wall = time.perf_counter()-t0
        res = eng.residuals() if out is not None else None; mem = eng.device_bytes()
        rlog = eng.residual_log
    meta = dict(case=case, stack=stack, options={k: v for k, v in o.items()}, dt_s=dt, mult=mult, steps=steps, B=B, actuators=list(acts),
                build_s=build_s, wall_s=wall, s_per_step=wall/steps, s_per_step_per_transmitter=wall/steps/B, stable=st,
                final_residuals=res, max_residual=max([max(r['potential'], r['mass']) for r in rlog]+([max(res.values())] if res else [0.])),
                engine_memory=mem, status=status, cg=dict(potential=None if o.get('condensed') else eng.g.it_d, damped_mass=eng.g.it_c,
                                                        me4_mass=getattr(eng, 'it_m_me4', None)), **mon.peaks())
    if out is not None:
        meta.update(capture_s=out.capture_s, eager_steps=out.eager_steps, receivers=out.receivers)
        extra = {}
        if dft is not None:
            k = len(probes); hist = out.disp[0][:, :, k:]                       # (steps, 3, n_sub)
            F = np.fft.fft(hist, axis=0)[dft['bins']]                            # (F, 3, n_sub)
            top = np.flatnonzero(abs(mesh.points[:, 2]-S5.TH) < 1e-12); pos = np.searchsorted(top, np.array(P[k:]))
            X = out.dft[0].reshape(len(dft['bins']), 3, len(top))[:, :, pos]
            rel = abs(X-F).max(axis=(1, 2))/abs(F).max(axis=(1, 2))
            meta['dft'] = dict(bins=dft['bins'], freqs_hz=[b/(steps*dt) for b in dft['bins']], surface_nodes=int(len(top)), surface_dofs=int(3*len(top)),
                               compared_nodes=int(len(pos)), max_rel_diff_per_bin=rel.tolist(), max_rel_diff=float(rel.max()),
                               accumulator_bytes=int(out.dft.nbytes))
            extra['dft'] = out.dft; out.disp = out.disp[:, :, :, :k]
            print('DFT vs FFT max rel', meta['dft']['max_rel_diff'], flush=True)
        np.savez(OUT/f'{tag}.npz', disp=out.disp, volt=out.volt, dt=dt, meta=json.dumps(meta, default=str), **extra)
    else:
        (OUT/f'{tag}.json').write_text(json.dumps(meta, indent=1, default=str))
    if stab and out is not None:
        amp = np.abs(out.disp[0]).max(axis=(1, 2)); meta['stability_growth'] = dict(max_first_1000=float(amp[:1000].max()), max_last_500=float(amp[-500:].max()),
                                                                                  finite=bool(np.isfinite(amp).all()))
        (OUT/f'{tag}.json').write_text(json.dumps(meta, indent=1, default=str))
    (OUT/'progress'/f'{tag}.result.json').write_text(json.dumps(dict(completed=status == 'completed', wall_seconds=wall, error=None if status == 'completed' else status)))
    print('DONE', tag, status, f"{wall:.1f} s ({wall/steps*1e3:.3f} ms/step, {wall/steps/B*1e3:.3f} ms/step/transmitter), "
          f"residual {meta['max_residual']:.1e}, RSS {meta['peak_rss_bytes']/1e9:.2f} GB, device {meta['peak_device_used_bytes']/1e9:.2f} GB", flush=True)


# ---------------------------------------------------------------------------------------------------------- Step 0
def _gpu_time(fn, reps=200, warm=20):
    import cupy as cp
    for _ in range(warm): fn()
    a, b = cp.cuda.Event(), cp.cuda.Event(); a.record()
    for _ in range(reps): fn()
    b.record(); b.synchronize(); return cp.cuda.get_elapsed_time(a, b)/reps*1e-3


def profile():
    """Per-step breakdown of a+b+c+d (FastSlab.run_fused, C-D layout) and of the engine stacks. GPU times of each phase
    replayed back-to-back (queue full: pure device time); wall per step from 2000-step runs; host enqueue time per step
    from the loop with no synchronisation; launch/idle overhead = wall - sum of device times."""
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_engine import Engine
    print(f'ESTIMATE profile: C-D layout build, ~6 x 2000 steps + micro-timings, ~4 min, < 3 GB RAM, < 2.5 GB device; free RAM {_free_gb():.1f} GB', flush=True)
    res = {}
    with PeakMonitor() as mon:
        slab, bodies, probes, info, mesh = build('C-D'); g = slab.group; g.set_damping_dt(DT); n, nh = slab.n, slab.nh
        rng = np.random.default_rng(0); u = cp.asarray(rng.random(n)-.5)*1e-9; uo = cp.asarray(rng.random(n)-.5)*1e-9
        r = cp.empty(n); un = cp.empty(n); K = slab._fused_kernels(); m64 = slab.map64; nb = int(len(m64)); grid = ((nb+255)//256,)
        c = cp.asarray(slab.eta*DT/2); vb = cp.empty(nb); ab = cp.zeros(nb); dt2 = DT*DT
        idx = cp.asarray(np.concatenate([probes+cc*(nh//3) for cc in range(3)])); rec = cp.asarray(np.array([1, 0], np.int64))
        disp = cp.zeros(3*len(probes)); volt = cp.zeros(2)
        # potential CG alone (graph) for the split of the stiffness graph
        fn = lambda: g._cg('D', g.bt, g.w_d, g.S_d, g.sv_d, g.d_dinv_d, g.it_d); fn(); s = cp.cuda.Stream(non_blocking=True)
        with s:
            s.begin_capture(); fn(); pot_graph = s.end_capture()
        ph = {
            'plate kernel (general + affine, FP32)': lambda: (slab.st.k_gen((slab.st.n_gen,), (256,), (slab.st.D, slab.st.indices, slab.st.inverse, slab.st.volume, u, slab.st.contrib, np.int64(slab.st.ns), np.float32(slab.st.lam), np.float32(slab.st.mu), np.float64(-1.), np.int32(slab.st.n_gen), slab.st.gen)) if slab.st.n_gen else None,
                                                     slab.st.k_aff((slab.st.n_uni,), (256,), (slab.st.D, slab.st.w1, slab.st.indices, slab.st.cls, slab.st.tab, u, slab.st.contrib, np.int64(slab.st.ns), np.float32(slab.st.lam), np.float32(slab.st.mu), np.float64(-1.), np.int32(slab.st.n_uni), slab.st.uni))),
            'plate gather (FP64 accumulation)': lambda: slab.st.k_gather(((3*slab.st.ns+255)//256,), (256,), (slab.st.ptr, slab.st.base, slab.st.contrib, r, np.int64(slab.st.ns), np.int32(slab.st.n))),
            'PZT potential solve (CG, 50 it)': lambda: pot_graph.launch(),
            'PZT body stiffness excl. potential (K, B, B\', G, G\' products)': lambda: g.graphs['stiffness'].launch(),
            'damper (velocity, C v, scatter)': lambda: (K['body_velocity'](grid, (256,), (m64, u, uo, np.float64(DT), vb, np.int32(nb))), g.damper(vb)),
            'PZT body mass solve (damped, CG 15 it)': lambda: g.graphs['mass_c'].launch(),
            'CD update (fused) + body update': lambda: (slab._cd_all(r, slab.Dinv, u, uo, c, slab.keep, dt2, un),
                                                       K['body_update'](grid, (256,), (m64, u, uo, ab, c, slab.keep, np.float64(dt2), un, np.int32(nb)))),
            'voltages + records': lambda: (cp.take(u, idx, out=disp), cp.take(slab.voltages(u), rec, out=volt)),
            'gathers / zeroing / scatter (u[map], r[map], r[nh:]=0)': lambda: (u[slab.map], r[slab.map], r[nh:].fill(0.),
                                                                               K['scatter_sub'](grid, (256,), (m64, r, ab, ab, np.int32(nb), np.int32(1)))),
        }
        dev = {k: _gpu_time(f) for k, f in ph.items()}
        dev['PZT body stiffness excl. potential (K, B, B\', G, G\' products)'] -= dev['PZT potential solve (CG, 50 it)']
        imp = np.zeros(2000); imp[0] = 1.
        slab.run_fused(DT, imp, 300, actuator=0, receivers=(1, 0), probes=probes, log=lambda s: None)
        cp.cuda.Device().synchronize(); t0 = time.perf_counter()
        slab.run_fused(DT, imp, 2000, actuator=0, receivers=(1, 0), probes=probes, log=lambda s: None); wall = (time.perf_counter()-t0)/2000
        res['abcd'] = dict(device_s=dev, device_sum_s=sum(dev.values()), wall_s_per_step=wall, launch_and_idle_s=wall-sum(dev.values()))
        print('abcd', json.dumps({k: round(v*1e3, 4) for k, v in dev.items()}), f'sum {sum(dev.values())*1e3:.3f} ms, wall {wall*1e3:.3f} ms', flush=True)
        for nm, kw, gr in (('eng (eager)', dict(), 0), ('i (eager)', dict(condensed=True), 0), ('g (graph)', dict(), 48), ('ig (graph)', dict(condensed=True), 48)):
            e = Engine(slab, bodies, **kw); e.run(DT, imp, 120, probes=probes, graph=gr, log=None)
            out = e.run(DT, imp, 2000, probes=probes, graph=gr, log=None); row = dict(wall_s_per_step=out.wall_s/2000)
            if kw.get('condensed'):
                row['condensed_potential_s'] = _gpu_time(lambda: e.k['dense_b'](((e.nd+7)//8,), (256,), (e.Ad, e.ro, e.cst, e.cl, e.bt, np.int64(e.nd), e.phi,
                                                                                                         np.int64(e.nd), np.int32(e.nd), np.int32(1))))
                row['dense_inverse_bytes'] = e.dense_bytes
            res[nm] = row; print(nm, row, flush=True); del e; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        res['body_sizes'] = dict(N=int(g.N), nd=int(g.nd), bodies=[dict(mech=int(b.K.shape[0]), potential=int(b.D.shape[0])) for b in bodies])
        del slab, bodies; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        res['host_enqueue'] = host_enqueue()
    res['peaks'] = mon.peaks()
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'profile.json').write_text(json.dumps(res, indent=1, default=float))

# ---------------------------------------------------------------------------------------------------------- compare
def _load(path, m=0):
    d = dict(np.load(path)); meta = json.loads(str(d['meta'])); disp, volt = d['disp'], d['volt']
    if disp.ndim == 4: disp = disp[m]; volt = volt[m][:, meta['receivers'][m]]
    return dict(disp=disp, volt=volt, dt=float(d['dt']), meta=meta)


def _src(case, name, m=0):
    """name: 'ref' (consistent FP64), 'abcd' (round 1), or an engine stack; m = batch member."""
    if name == 'ref': return _load(OUTA/f'{case}-consistent.npz')
    if name == 'abcd': return _load(OUT1/f'{case}-abcd.npz')
    if name == 'ab': return _load(OUT1/f'{case}-ab.npz')
    return _load(OUT/f'{case}-{name}.npz', m)


def _exact(A, B):
    out = {}
    for k in ('disp', 'volt'):
        a, b = A[k], B[k]; out[k] = dict(identical=bool(np.array_equal(a, b)), max_rel_to_peak=float(abs(a-b).max()/abs(b).max()))
    out['max_rel'] = max(out['disp']['max_rel_to_peak'], out['volt']['max_rel_to_peak']); out['flag_above_1e-9'] = out['max_rel'] > EXACT
    return out


def rows(A, B, Ah=None, Bh=None):
    """A (test) vs B (reference) on the common grid G = max(dt): bursts at each run's own dt (exact convolution, (k+1) dt
    labels, 5 us end taper), records first cut to the same physical length (a multiple of G), then sampled at t = j G
    (exact sub-sampling). Same dt: identical to round 1 (q5_speedup_tests._rows)."""
    from traxis.mesh_pass_metrics import compare
    from traxis.packet_arrival import arrival_row
    from traxis.record_time import burst_response
    G = max(A['dt'], B['dt']); sa, sb = int(round(G/A['dt'])), int(round(G/B['dt']))
    if abs(sa*A['dt']-G) > 1e-6*G or abs(sb*B['dt']-G) > 1e-6*G: raise ValueError('time steps are not integer multiples')
    nG = min(len(A['disp'])//sa, len(B['disp'])//sb)
    cut = lambda X, s: None if X is None else dict(disp=X['disp'][:nG*s], volt=X['volt'][:nG*s])
    CA, CB = S5.channels(cut(A, sa)), S5.channels(cut(B, sb))
    CAh = S5.channels(cut(Ah, sa)) if Ah is not None else None; CBh = S5.channels(cut(Bh, sb)) if Bh is not None else None; out = []
    for q in CB:
        for fc in S5.FREQS:
            ya = CA[q]-(CAh[q] if CAh else 0.); yb = CB[q]-(CBh[q] if CBh else 0.)
            _, yl = burst_response(ya, A['dt'], fc); _, yr = burst_response(yb, B['dt'], fc)
            yl, yr = yl[sa-1::sa], yr[sb-1::sb]; L = min(len(yl), len(yr)); yl, yr = yl[:L], yr[:L]; t = (np.arange(L)+1)*G
            row = compare(t, yl, yr, fc, float(t[-1]), arrival=False)
            arr = arrival_row(t, yl, yr, fc, limit_periods=ARRIVAL)
            row.update(quantity=q, packet_arrival_max_periods=arr['packet_arrival_max_periods'], packet_pairs=len(arr['packet_pairs']),
                       packet_unmatched=arr['packet_unmatched'], ambiguous_splits=len(arr['ambiguous_splits']),
                       tallest_peak_difference_periods=arr['tallest_peak_difference_periods'], packet_arrival_pass=arr['packet_arrival_pass'])
            out.append(row)
    return out


def metrics(test, ref, m=0, mref=0):
    """test/ref: names for _src; defect, healthy, defect - healthy summaries (limits ENV / PHASE / ARRIVAL)."""
    D, H = _src('C-D', test, m), _src('C-H', test, m); Dr, Hr = _src('C-D', ref, mref), _src('C-H', ref, mref); r = {}
    for tag, rr in (('defect', rows(D, Dr)), ('healthy', rows(H, Hr)), ('defect_minus_healthy', rows(D, Dr, H, Hr))):
        r[tag] = dict(summary=T1.judge(rr, ENV), rows=rr)
    r['pass_'] = all(r[t]['summary']['pass_'] for t in ('defect', 'healthy', 'defect_minus_healthy'))
    r['runs'] = {c: {k: X['meta'].get(k) for k in ('wall_s', 's_per_step', 's_per_step_per_transmitter', 'max_residual', 'stable', 'engine_memory',
                                                   'peak_rss_bytes', 'peak_device_used_bytes', 'dt_s', 'steps', 'B')} for c, X in (('C-D', D), ('C-H', H))}
    return r


def _short(r):
    return {t: {k: r[t]['summary'][k] for k in ('worst_envelope', 'worst_phase', 'worst_packet_arrival', 'failures')}
            for t in ('defect', 'healthy', 'defect_minus_healthy')}


def compare_all():
    have = lambda case, name: (OUT/f'{case}-{name}.npz').exists()
    res = dict(criteria=dict(envelope=ENV, phase_periods=PHASE, packet_arrival_periods=ARRIVAL, exact_flag=EXACT,
                             frequencies_khz=[f/1e3 for f in S5.FREQS], channels=7), exact={}, method={}, cumulative={})
    # exactness
    for case in ('C-D', 'C-H'):
        for a, b in (('eng', 'abcd'), ('g', 'abcd'), ('i', 'abcd'), ('ig', 'i'), ('ig', 'abcd'), ('ab-i', 'ab-eng'), ('ab-eng', 'ab'), ('ig-rep', 'ig')):
            if have(case, a): res['exact'][f'{case} {a} vs {b}'] = _exact(_src(case, a), _src(case, b))
        for st, B in (('ig-h2', 2), ('ig-h4', 4), ('ig-h8', 8)):
            if not have(case, st): continue
            for mm in range(B):
                single = 'ig' if mm % 2 == 0 else 'ig-act1'
                if have(case, single): res['exact'][f'{case} {st} member {mm} vs {single}'] = _exact(_src(case, st, mm), _src(case, single))
        if have(case, 'ig-h2-me4x2') and have(case, 'ig-me4x2'):
            res['exact'][f'{case} ig-h2-me4x2 member 0 vs ig-me4x2'] = _exact(_src(case, 'ig-h2-me4x2', 0), _src(case, 'ig-me4x2'))
    for k, v in res['exact'].items(): print('exact', k, v['disp']['identical'] and v['volt']['identical'], f"{v['max_rel']:.2e}", flush=True)
    both = lambda name: have('C-D', name) and have('C-H', name)
    # per method (vs the same base without it)
    for nm, (test, ref, mt) in {'(i) condensed potential, base a+b+c+d': ('i', 'abcd', 0), '(g) CUDA graphs, base a+b+c+d+i': ('ig', 'i', 0),
                                '(h) batched B=2 member 0 (A), base a+b+c+d+i+g': ('ig-h2', 'ig', 0),
                                '(h) batched B=2 member 1 (B), base a+b+c+d+i+g': ('ig-h2', 'ig-act1', 1),
                                '(e2) ME4 2x, base a+b+c+d+i+g': ('ig-me4x2', 'ig', 0)}.items():
        if both(test) and (ref in ('abcd',) or both(ref)):
            r = metrics(test, ref, mt); res['method'][nm] = r; print(nm, 'PASS' if r['pass_'] else 'FAIL', _short(r), flush=True)
    # cumulative vs the ORIGINAL reference
    for nm, (test, mt) in {'a+b+c+d': ('abcd', 0), '+i': ('i', 0), '+i+g': ('ig', 0), '+i+g+h (B=2, member A)': ('ig-h2', 0),
                           '+i+g+h+e2 (ME4 2x, B=2, member A)': ('ig-h2-me4x2', 0)}.items():
        if test == 'abcd' or both(test):
            r = metrics(test, 'ref', mt); res['cumulative'][nm] = r; print('cumulative', nm, 'PASS' if r['pass_'] else 'FAIL', _short(r), flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'compare.json').write_text(json.dumps(res, indent=1, default=float))


def bodies16():
    """Body-group cost per step for the 8-PZT projection (engine kernels, CUDA graphs): the layout pair (2 half bodies) and
    16 half bodies (= 8 full PZTs in sparse work), B = 1 and 8; condensed potential with 16 half blocks and with 8 full-size
    blocks (2 x the half-body potential count, synthetic SPD matrices of that size: dense cost only)."""
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_engine import Engine, dense_inverse_blocks
    from traxis.q5_fast_ops import DeterministicBodyGroup
    from types import SimpleNamespace
    print(f'ESTIMATE bodies16: layout build + body groups (<= 16 half bodies, B <= 8), ~3 min, < 4 GB RAM, < 3 GB device; free RAM {_free_gb():.1f} GB', flush=True)
    res = {}
    with PeakMonitor() as mon:
        slab, bodies, probes, info, mesh = build('C-D'); Dh = slab.Dvec.get()[:slab.nh]; del slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        for size, bl in (('2_half', bodies), ('16_half', bodies*8)):
            g = DeterministicBodyGroup(bl, Dh, cp, (50, 64)); g.set_damping_dt(DT)
            for B in (1, 8):
                e = Engine.__new__(Engine); e.cp = cp; e.g = g; e.B = B; e.N, e.nd, e.nbody = g.N, g.nd, len(g.cap)
                mod = cp.RawModule(code=__import__('traxis.q5_engine', fromlist=['_BODY'])._BODY, options=('-DMAXB=8',))
                e.k = {nm: mod.get_function(nm) for nm in ('csr_b', 'cg_init_b', 'cg_a_b', 'cg_b_b', 'reduce_b', 'dense_b', 'add_b', 'mul_b')}
                mk = lambda n: SimpleNamespace(n=n, **{k: cp.zeros(B*n) for k in ('x', 'r', 'z', 'p', 'q')})
                e.wd, e.wm = mk(e.nd), mk(e.N); e.ps = max((max(e.nd, e.N)+7)//8, (max(e.nd, e.N)+255)//256)+1; e.part = cp.zeros(B*e.ps)
                e.Sd = cp.zeros((B, 2*g.it_d+4)); Sc = cp.zeros((B, 2*g.it_c+4)); e.dummy = cp.zeros(1)
                for nm in ('ub', 'f', 't', 'rin'): setattr(e, nm, cp.asarray(np.random.default_rng(0).random(B*e.N)-.5))
                e.bt = cp.zeros(B*e.nd); e.phi = cp.zeros(B*e.nd); e.s = cp.zeros(B*e.nbody); e.open = cp.ones(B*e.nbody)
                row = {}
                for cond in (False, True):
                    e.condensed = cond
                    if cond and not hasattr(g, '_dense'): g._dense = [cp.asarray(x) for x in dense_inverse_blocks(bl)]
                    if cond: e.Ad, e.ro, e.cst, e.cl = g._dense
                    fn = lambda: (e._body_stiffness(e.ub, e.f), e._cg('A_c', e.rin, e.wm, Sc, g.it_c, g.d_dinv_c), e._csr('C', e.ub, e.N, e.t, e.N))
                    fn(); st = cp.cuda.Stream(non_blocking=True)
                    with st:
                        st.begin_capture(); fn(); gr = st.end_capture()
                    row['condensed' if cond else 'cg_potential'] = _gpu_time(lambda: gr.launch(), 50, 5)
                row['dense_inverse_bytes'] = int(g._dense[0].nbytes); row['N'] = int(g.N); row['nd'] = int(g.nd)
                res[f'{size}_B{B}'] = row; print(size, B, row, flush=True)
                del e; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
            del g; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        # 8 full-size potential blocks (2 x half count each): dense matvec cost only (synthetic SPD-free random data, same kernel)
        nd1 = int(bodies[0].D.shape[0]); nfull = 2*nd1; nb = 8; A = cp.asarray(np.random.default_rng(2).random(nb*nfull*nfull))
        ro = cp.asarray(np.concatenate([b*nfull*nfull+nfull*np.arange(nfull, dtype=np.int64) for b in range(nb)]))
        cst = cp.asarray(np.repeat(np.arange(nb, dtype=np.int32)*nfull, nfull)); cl = cp.asarray(np.full(nb*nfull, nfull, np.int32))
        mod = cp.RawModule(code=__import__('traxis.q5_engine', fromlist=['_BODY'])._BODY, options=('-DMAXB=8',)); kd = mod.get_function('dense_b')
        for B in (1, 8):
            x = cp.asarray(np.random.default_rng(3).random(B*nb*nfull)); y = cp.zeros(B*nb*nfull); n = nb*nfull
            res[f'dense_8_full_B{B}'] = dict(s=_gpu_time(lambda: kd(((n+7)//8,), (256,), (A, ro, cst, cl, x, np.int64(n), y, np.int64(n), np.int32(n), np.int32(B))), 50, 5),
                                             bytes=int(A.nbytes), block=nfull)
            print('dense 8 full', B, res[f'dense_8_full_B{B}'], flush=True)
    res['peaks'] = mon.peaks(); DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'bodies16.json').write_text(json.dumps(res, indent=1, default=float))


def project2():
    """Step 4 ETA projections. Model (round 1, docs/q5-speedup-tests.md): T_step = B_cfg (bodies, fixed) + p_cfg x plate DOFs,
    calibrated on the 30.71 ms/step full-plate reference. Round 2: the plate part p is unchanged by i, g, h (body-side methods);
    the body part B is reduced by the measured layout saving (a+b+c+d -> stack); 8-PZT bodies scale by the measured engine
    16-half / 2-half ratio (+ the full-size condensation blocks); H100 = round-1 roofline for the plate, body bandwidth part
    scaled, body latency unchanged, no CPU enqueue floor with CUDA graphs. Labels: MEASURED / PROJECTED."""
    R1 = json.loads((T1.DOCS/'projections.json').read_text()); C1 = R1['configs']; K1 = R1['constants']
    B16 = json.loads((DOCS/'bodies16.json').read_text())
    fp = DOCS/'fullplate_compare.json'; FP = json.loads(fp.read_text()) if fp.exists() else None
    meta = lambda n: json.loads(str(np.load(OUT/f'{n}.npz')['meta'])) if (OUT/f'{n}.npz').exists() else None
    lay = lambda *ns: float(np.mean([meta(n)['s_per_step']/meta(n)['mult'] for n in ns if meta(n)]))
    n_full, n_8 = C1['abcd']['full_plate_coarse_half']['plate_dofs'], C1['abcd']['full_model_8pzt']['plate_dofs']
    p_abcd = C1['abcd']['plate_ms_per_mdof']*1e-9; B_abcd = C1['abcd']['body_ms']*1e-3; T_abcd = C1['abcd']['layout_ms_per_step_measured']*1e-3
    steps = K1['full_steps']; hb = K1['h100_body_factor']['lumped']
    r_i16 = B16['16_half_B1']['condensed']/B16['16_half_B1']['cg_potential']
    dense_extra = .5*B16['dense_8_full_B1']['s']                     # 8 full-size blocks vs 16 half blocks: 2x the bytes
    stacks = {'a+b+c+d': dict(T=T_abcd, src='round 1, measured'),
              '+i': dict(T=lay('C-D-i', 'C-H-i'), src='measured'), '+i+g': dict(T=lay('C-D-ig', 'C-H-ig'), src='measured')}
    for B in (2, 4, 8):
        if meta(f'C-D-ig-h{B}'): stacks[f'+i+g+h{B}'] = dict(T=lay(f'C-D-ig-h{B}')/B, src='measured, per transmitter', B=B, T_member=lay(f'C-D-ig-h{B}'))
    if meta('C-D-ig-me4x2'): stacks['+i+g+e2(ME4 2x)'] = dict(T=lay('C-D-ig-me4x2', 'C-H-ig-me4x2'), src='measured, per dt0 of simulated time', me4=True)
    ref = C1['ref']; out = dict(model=project2.__doc__, labels='layout ms/step MEASURED; full plate (unless Step 3B), 8-PZT and H100 PROJECTED',
                                reference=dict(layout_ms=ref['layout_ms_per_step_measured'], full_ms_3060=30.71, full_min_3060=30.71e-3*steps/60,
                                               full_label='MEASURED (C-D/C-H)', pzt8_min_3060=ref['full_model_8pzt']['minutes_per_run_3060'],
                                               full_min_h100=ref['full_plate_coarse_half']['minutes_per_run_h100'], pzt8_min_h100=ref['full_model_8pzt']['minutes_per_run_h100']),
               rows={})
    hk_full = sum(C1['abcd']['full_plate_coarse_half']['components_h100_ms'][k] for k in ('kernel', 'stream'))*1e-3
    hk_8 = sum(C1['abcd']['full_model_8pzt']['components_h100_ms'][k] for k in ('kernel', 'stream'))*1e-3
    for nm, st in stacks.items():
        Bb = B_abcd-(T_abcd-st['T']) if not st.get('B') else None
        if st.get('me4'):                                             # ME4 2x: plate and bodies both ~2x per step at half the steps
            f = st['T']/stacks['+i+g']['T']; Bb = None
        row = dict(layout_ms_per_step=st['T']*1e3, layout_label=st['src'], layout_speedup_vs_ref=ref['layout_ms_per_step_measured']/(st['T']*1e3))
        if Bb is not None:
            # 8-PZT bodies: round-1 a+b+c+d 16-half body cost x the measured 16-half condensed / CG-potential ratio, + the extra
            # bytes of 8 full-size dense blocks, - the absolute layout saving of graphs (launch overhead does not scale with bodies)
            b8_abcd = C1['abcd']['full_model_8pzt']['components_3060_ms']['bodies']*1e-3
            b8 = b8_abcd if nm == 'a+b+c+d' else b8_abcd*r_i16+dense_extra-(stacks['+i']['T']-st['T'])
            full = Bb+p_abcd*n_full
            p8 = b8+p_abcd*n_8; enq = nm in ('a+b+c+d', '+i')
            h_full = max(hk_full+Bb*hb['2_half'], K1['enqueue_s']['fused'] if enq else 0.); h_8 = max(hk_8+b8*hb['16_half'], K1['enqueue_s']['fused'] if enq else 0.)
            row.update(body_ms_2half=Bb*1e3, body_ms_8pzt=b8*1e3, full_ms_3060=full*1e3, full_min_3060=full*steps/60, pzt8_ms_3060=p8*1e3, pzt8_min_3060=p8*steps/60,
                       full_ms_h100=h_full*1e3, full_min_h100=h_full*steps/60, pzt8_ms_h100=h_8*1e3, pzt8_min_h100=h_8*steps/60, label='PROJECTED')
        elif st.get('me4'):
            base = out['rows']['+i+g']
            for k in ('full', 'pzt8'):
                for d in ('3060', 'h100'): row[f'{k}_min_{d}'] = base[f'{k}_min_{d}']*f
            row['note'] = f'measured layout cost ratio vs +i+g per unit simulated time: x{f:.3f} (applied to every projection)'; row['label'] = 'PROJECTED'
        else:
            row['label'] = 'per-transmitter throughput, layout MEASURED'
        out['rows'][nm] = row
    if FP:
        mm = FP['timing'].get('C-D-best', {}); hh = FP['timing'].get('C-H-best', {})
        meas = np.mean([x['s_per_step'] for x in (mm, hh) if x.get('s_per_step')]) if mm else None
        if meas:
            pr = out['rows']['+i+g']['full_ms_3060']*1e-3; out['step3b'] = dict(measured_ms=meas*1e3, measured_min=meas*steps/60, projected_ms=pr*1e3,
                                                                              ratio_measured_over_projected=meas/pr, label='MEASURED (Step 3B)')
            c = meas/pr; g = out['rows']['+i+g']
            out['calibrated_best'] = dict(note='+i+g projections scaled by the Step 3B measured / projected ratio (3060 Ti only)',
                                          full_min_3060=g['full_min_3060']*c, pzt8_min_3060=g['pzt8_min_3060']*c)
    # batching (3060 Ti layout measured; H100 projected): T(B) = F + V B fitted on the measured member step times
    Bs = [1]+[b for b in (2, 4, 8) if meta(f'C-D-ig-h{b}')]; Ts = [lay('C-D-ig')]+[lay(f'C-D-ig-h{b}') for b in Bs[1:]]
    if len(Bs) > 1:
        V, F = np.polyfit(Bs, Ts, 1); out['batching_layout_3060'] = dict(B=Bs, ms_per_step=[t*1e3 for t in Ts], ms_per_transmitter=[t/b*1e3 for t, b in zip(Ts, Bs)],
                                                                         fit_fixed_ms=F*1e3, fit_per_member_ms=V*1e3, label='MEASURED (fit)')
    beta = (B16['16_half_B8']['condensed']/B16['16_half_B1']['condensed']-1)/7          # marginal body cost per extra member (16 half)
    # DFT overhead (layout measured on the whole top surface) per surface-DOF x bin per step, scaled to the 8-PZT top surface
    J, G = meta('C-D-ig-j'), meta('C-D-ig')
    if J and G:
        d = J['dft']; ov = J['s_per_step']-G['s_per_step']; per = ov/(d['surface_dofs']*len(d['bins']))
        top8 = n_8/3/11; dofs8 = 3*top8; bins = 8
        out['dft'] = dict(layout_overhead_ms=ov*1e3, layout_overhead_fraction=ov/G['s_per_step'], layout_surface_dofs=d['surface_dofs'], bins=len(d['bins']),
                          accumulator_bytes_layout=d['accumulator_bytes'], s_per_dofbin=per, label='MEASURED (layout)',
                          pzt8_top_dofs_est=dofs8, pzt8_overhead_ms_3060=per*dofs8*bins*1e3, pzt8_overhead_ms_h100=per*dofs8*bins*1e3*K1['h100']['bw']**-1*391e9/K1['h100']['eff_stream'],
                          pzt8_accumulator_gb_per_member=dofs8*bins*16/1e9, note='8-PZT top-surface DOFs = plate DOFs / 3 / 11 node layers x 3 components (PROJECTED); '
                                                                                   'u_z-only maps would cost 1/3')
        g = out['rows']['+i+g']; b8 = g['body_ms_8pzt']*1e-3; dft_h = out['dft']['pzt8_overhead_ms_h100']*1e-3
        hB8 = hk_8*8 + b8*hb['16_half']*(1+7*beta) + 8*dft_h; hB1 = hk_8 + b8*hb['16_half'] + dft_h
        out['h100_batched'] = dict(beta_marginal_body=beta, B8_ms_per_step=hB8*1e3, B8_min_per_run=hB8*steps/60, B8_min_per_transmitter=hB8*steps/60/8,
                                   B1_with_dft_min=hB1*steps/60, eight_sequential_B1_min=8*hB1*steps/60,
                                   hours_per_variant=hB8*steps/3600, hours={n: n*hB8*steps/3600 for n in (1, 3, 5)},
                                   hours_sequential={n: n*8*hB1*steps/3600 for n in (1, 3, 5)}, label='PROJECTED',
                                   note='one plate variant = one set of healthy wave maps = 8 transmitters (B = 8, one run), 350 us, DFT of the top surface '
                                        'at 8 frequencies; plate work scales x B (no reuse assumed), body latency shared, body bandwidth x (1 + 7 beta)')
        if '+i+g+e2(ME4 2x)' in out['rows']:                        # best stack with ME4 2x: per unit simulated time, the non-DFT part
            f = out['rows']['+i+g+e2(ME4 2x)']['layout_ms_per_step']/out['rows']['+i+g']['layout_ms_per_step']   # x the layout ratio,
            hm = (hB8-8*dft_h)*f + 8*dft_h/2                                # the DFT (once per step) x 1/2 (half the steps)
            out['h100_batched_me4'] = dict(B8_ms_per_dt0=hm*1e3, B8_min_per_run=hm*steps/60, B8_min_per_transmitter=hm*steps/60/8,
                                           hours={n: n*hm*steps/3600 for n in (1, 3, 5)}, layout_ratio=f, label='PROJECTED')
    # memory (8-PZT on the 3060 Ti): round-1 a+b+c+d 5.15 GB + full-size dense potential inverses
    nd = int(B16['2_half_B1']['nd'])//2; out['memory_8pzt'] = dict(abcd_gb=5.15, dense_inverse_gb=8*(2*nd)**2*8/1e9, best_gb=5.15+8*(2*nd)**2*8/1e9,
                                                                    label='PROJECTED', note='+ ~0.9 GB display on the 3060 Ti')
    print(json.dumps(out, indent=1, default=float), flush=True); (DOCS/'projections.json').write_text(json.dumps(out, indent=1, default=float))


def host_enqueue():
    """Host (Python + launch API) time per step, measured on the tiny test layout (tests.test_q5_fast_ops._small: same
    body structure and CG counts, negligible device work, so wall ~ host issue time)."""
    import cupy as cp
    from tests.test_q5_fast_ops import _small
    from traxis.q5_engine import Engine
    from traxis.q5_fast_ops import FastSlab, plate_storage
    mesh, hm, base, fixed, bodies = _small(lumped=True); eta = np.zeros(3*len(mesh.points)); out = {}
    st = plate_storage(mesh, hm, defect=True, affine=True, fp32=True)
    slab = FastSlab(base, fixed, bodies, eta, iterations=(50, 64), det_cg=True, plate=st); n = 600; imp = np.zeros(n); imp[0] = 1.
    slab.run_fused(DT, imp, 50, actuator=0, receivers=(1, 0), probes=np.array([0, 1]), log=lambda s: None)
    t0 = time.perf_counter(); slab.run_fused(DT, imp, n, actuator=0, receivers=(1, 0), probes=np.array([0, 1]), log=lambda s: None)
    out['abcd run_fused'] = (time.perf_counter()-t0)/n
    for nm, kw, gr in (('eng (eager)', dict(), 0), ('i (eager)', dict(condensed=True), 0), ('ig (graph 48)', dict(condensed=True), 48)):
        e = Engine(slab, bodies, **kw); e.run(DT, imp, 60, probes=np.array([0, 1]), graph=gr, log=None)
        o = e.run(DT, imp, n, probes=np.array([0, 1]), graph=gr, log=None); out[nm] = o.wall_s/n
    out['dofs'] = int(slab.n); print('host enqueue', out, flush=True); return out


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'run': run(sys.argv[2], sys.argv[3])
    elif a == 'profile': profile()
    elif a == 'compare': compare_all()
    elif a == 'bodies16': bodies16()
    elif a == 'project': project2()
    else: raise SystemExit(__doc__)
