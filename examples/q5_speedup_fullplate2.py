"""Speedup round 2, Step 3B: full-plate confirmation of the best stack (coarse half model, single transmitter, batching off).

Exactly the C-D / C-H reference model (examples.q5_fullplate_runs: same mesh, materials, salol bond 30 um, NCE51 PZT, source,
probes, dt, 75,892 steps = 350 us), with the best stack of speedup round 2 (traxis.q5_engine on q5_fast_ops):
lumped PZT body mass, deterministic CG + fused step, constant-geometry and FP32 plate kernel, condensed PZT potential,
CUDA graphs. Nothing adopted; the reference runs and their records are not touched.

  verify        mesh / component check against the recorded C-D, C-H hashes (D report) BEFORE any run: node and element
                counts, geometry hashes, defect and healthy share one mesh; only the PZT body mass differs (lumped).
  run NAME      NAME = C-D-best | C-H-best  (fresh process; >= 7 GB free RAM checked by the launcher)
  analyze       comparison with C-D / C-H (Step 2 metrics and limits), D4, energy, causality, D - H floor, timing
"""
import gc
import json
import math
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from examples import q5_fullplate_runs as F

OUT = Path('outputs/q5-speedup-tests-2/fullplate'); DOCS = Path('docs/research-results/q5-speedup-tests-2')
STACK = dict(body_mass='lumped', det_cg=True, fused=True, affine=True, fp32=True, condensed=True, graph=48, scheme='me4', mult=2, batching=False)
NAMES = {'C-D-best': 'C-D', 'C-H-best': 'C-H'}
for _n, _r in NAMES.items(): F.VARIANTS[_n] = (_r, 'lumped')          # the existing variant mechanism: only M differs
ENERGY_EVERY = 960


def _variant_check(name, plan, Drep):
    """q5_fullplate_runs.stage_verify_variant's checks, written to this round's own report (the round-1
    D_variant_report.json is not touched): every hash equal to the recorded reference (D report) hash except the PZT
    bodies and the config; in the bodies only M may differ (K, B, D, C, g, gmap, tied, capacitance, electrical bitwise
    identical) and the variant M must be diagonal; the config may differ only in run, reference_run, pzt_body_mass."""
    from scipy import sparse
    refname = NAMES[name]; diffs = []
    R = F.build_cpu(refname, plan); hr = F.hashes(R, plan)
    if hr != Drep['hashes'][refname]: diffs.append('reference rebuild does not match its recorded D-report hashes')
    V = F.build_cpu(name, plan); hv = F.hashes(V, plan)
    for k in hv:
        if k not in ('pzt_bodies', 'config') and hv[k] != hr[k]: diffs.append(f'{k} hash differs from the reference')
    for i, (x, y) in enumerate(zip(R.bodies, V.bodies)):
        for f in ('K', 'B', 'D', 'C'):
            a, c = getattr(x, f), getattr(y, f)
            if (a is None) != (c is None) or (a is not None and (a.shape != c.shape or (a != c).nnz)): diffs.append(f'body {i} {f} differs')
        for f in ('g', 'gmap', 'tied'):
            if not np.array_equal(getattr(x, f), getattr(y, f)): diffs.append(f'body {i} {f} differs')
        if x.cap != y.cap or x.electrical != y.electrical: diffs.append(f'body {i} capacitance/electrical differs')
        off = y.M-sparse.diags(y.M.diagonal())
        if off.nnz and abs(off).max() != 0: diffs.append(f'body {i} variant M is not diagonal')
        if not (x.M != y.M).nnz: diffs.append(f'body {i} M identical to the reference (variant not applied)')
    ck = {k for k in set(R.cfg) | set(V.cfg) if R.cfg.get(k) != V.cfg.get(k)}
    if ck - {'run', 'reference_run', 'pzt_body_mass'}: diffs.append(f'config differs in {sorted(ck)}')
    counts = dict(nodes=int(len(V.mesh.points)), elements=int(len(V.mesh.elements)), elements_kept=int(V.keep.sum()),
                  host_dofs=int(3*len(V.mesh.points)), body_free_dofs=[int(x.nfree) for x in V.bodies],
                  reference_nodes=int(len(R.mesh.points)), reference_elements=int(len(R.mesh.elements)), reference_elements_kept=int(R.keep.sum()))
    if (counts['nodes'], counts['elements'], counts['elements_kept']) != (counts['reference_nodes'], counts['reference_elements'], counts['reference_elements_kept']):
        diffs.append('node / element counts differ')
    rec_meta = json.loads(str(np.load(F.OUT/refname/'records.npz')['meta']))
    meta_eq = {k: hv[k] == rec_meta['hashes'][k] for k in hv}
    bad = [k for k, ok in meta_eq.items() if not ok and k not in ('pzt_bodies', 'config')]
    if bad: diffs.append(f'differs from the reference records metadata hashes: {bad}')
    mass = [dict(reference_total_kg=float(x.M.sum()), variant_total_kg=float(y.M.sum()), reference_nnz=int(x.M.nnz), variant_nnz=int(y.M.nnz))
            for x, y in zip(R.bodies, V.bodies)]
    return dict(reference=refname, pass_=not diffs, differences=diffs, hashes=hv, config_keys_differing=sorted(ck), counts=counts,
                equal_to_reference_records_meta=meta_eq, body_mass=mass)


def verify():
    """Mesh / component match of C-D-best, C-H-best against C-D, C-H before any run; writes OUT/variant_report.json and
    DOCS/fullplate_verify.json. Stops (SystemExit) if anything differs."""
    plan = json.loads((F.OUT/'plan.json').read_text()); Drep = json.loads((F.OUT/'D_report.json').read_text())
    print(f'ESTIMATE verify: 4 CPU builds of the coarse half plate (no GPU), ~5 min, < 5 GB RAM', flush=True)
    rep = {}
    for n in NAMES:
        rep[n] = _variant_check(n, plan, Drep); gc.collect()
        print(n, 'vs', NAMES[n], 'PASS' if rep[n]['pass_'] else 'FAIL', rep[n]['differences'], rep[n]['counts'], flush=True)
    d, h = rep['C-D-best'], rep['C-H-best']
    share = bool(d['hashes']['mesh_nodes'] == h['hashes']['mesh_nodes'] and d['hashes']['all_elements'] == h['hashes']['all_elements']
                 and d['counts']['nodes'] == h['counts']['nodes'] and d['counts']['elements'] == h['counts']['elements'])
    out = dict(reports=rep, defect_and_healthy_share_mesh=share, pass_=bool(share and all(r['pass_'] for r in rep.values())))
    print('defect and healthy share one mesh:', share, '| overall', 'PASS' if out['pass_'] else 'FAIL', flush=True)
    OUT.mkdir(parents=True, exist_ok=True); DOCS.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(out, indent=1, default=str); (OUT/'variant_report.json').write_text(txt); (DOCS/'fullplate_verify.json').write_text(txt)
    if not out['pass_']: raise SystemExit('mesh / component check FAILED: no run')


def run(name):
    import cupy as cp
    import psutil
    from traxis.layout_slab import host_system
    from traxis.q5_engine import Engine
    from traxis.q5_fast_ops import FastSlab, plate_storage
    from traxis.record_time import record_times
    from traxis.time_step import coupled_step
    ver = json.loads((DOCS/'fullplate_verify.json').read_text())
    if not ver['pass_']: raise RuntimeError('verify did not pass: not running')
    plan = json.loads((F.OUT/'plan.json').read_text()); dt0 = plan['common']['dt_s']; mult = STACK['mult']
    dt = dt0*mult; steps = math.ceil(plan['common']['steps']/mult)               # same 350 us record (75,892 x dt0)
    rdir = OUT/name; rdir.mkdir(parents=True, exist_ok=True); prog = F.Progress(rdir/'progress.log', name, steps, dt)
    (rdir/'result.json').unlink(missing_ok=True); t_all = time.perf_counter()
    print(f'ESTIMATE {name}: 16.78M DOFs, {steps} ME4 steps at {dt*1e9:.4f} ns (= {plan["common"]["steps"]} x dt0, 350 us), projected ~11 ms/step '
          f'(2 x the CD per-step cost, layout-measured ratio) -> ~7-9 min + ~2 min setup (limit 45 min), < 6 GB RAM, ~3 GB device; '
          f'free RAM {psutil.virtual_memory().available/1e9:.1f} GB', flush=True)
    try:
        prog.event('building', extra=dict(free_ram_gb=psutil.virtual_memory().available/1e9))
        b = F.build_cpu(name, plan); hs = F.hashes(b, plan)
        ref = json.loads((OUT/'variant_report.json').read_text())['reports'][name]['hashes']
        bad = [k for k in hs if hs[k] != ref[k]]
        if bad: raise RuntimeError(f'{name}: components differ from the verified variant report: {bad}')
        base, fixed, info = host_system(b.mesh, b.hm, defect=b.cfg['defect'], deterministic=True)
        if not np.array_equal(fixed, b.fixed): raise RuntimeError('constraints differ')
        plate = plate_storage(b.mesh, b.hm, defect=b.cfg['defect'], affine=True, fp32=True); base.stiffness.storage = plate
        gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        slab = FastSlab(base, fixed, b.bodies, b.eta, iterations=F.CG_ITERATIONS, det_cg=True, plate=plate)
        prog.event('time-step check'); _, tsrep = coupled_step(slab, dt0, policy='raise', log=None)
        eng = Engine(slab, b.bodies, condensed=True, scheme=STACK['scheme']); st_eng = min(eng.stable_dt(200), eng.stable_dt(400))
        lim = (math.sqrt(3) if STACK['scheme'] == 'me4' else 1.)*min(st_eng, tsrep['stable_dt_s'])
        print(f'stable: coupled CD {tsrep["stable_dt_s"]*1e9:.4f} ns, engine {st_eng*1e9:.4f} ns, {STACK["scheme"]} limit {lim*1e9:.4f} ns, dt {dt*1e9:.4f} ns', flush=True)
        if dt > lim: raise RuntimeError('dt above the stability limit')
        probes = b.probes; pc = b.probe_coords; plate_report = plate.report; bodies_dofs = [int(x.nfree) for x in b.bodies]; b = None; gc.collect()
        imp = np.zeros(steps); imp[0] = 1.; prog.event('propagating', 0); t0 = time.perf_counter()

        def p(done, total, el):
            r = eng.residual_log[-1] if eng.residual_log else None
            prog.event('propagating', done, dict(cg_residuals=dict(potential=r['potential'], mass=r['mass'])) if r else None)
        out = eng.run(dt, imp, steps, probes=probes, graph=STACK['graph'], residual_check_every=F.RESIDUAL_EVERY, log=None, progress=p,
                      energy_every=ENERGY_EVERY)
        wall = time.perf_counter()-t0; fin = eng.residuals(); resid = max([max(x['potential'], x['mass']) for x in eng.residual_log]+[max(fin.values())])
        m0 = eng.member(out, 0); mem = eng.device_bytes(); n = int(slab.n); cap = [float(c) for c in slab.group.cap]
        energies, esteps = list(eng.energies), list(eng.energy_steps); del eng, slab; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        last = prog.event('propagating', steps)
        meta = dict(run=name, reference_run=NAMES[name], stack=STACK, config=F.config(name, plan), hashes=hs, dofs=n, host=info, dt_s=dt, dt0_s=dt0, mult=mult, steps=steps,
                    time_step=tsrep, engine_stable_dt_s=st_eng, wall_s=wall, s_per_step=wall/steps, final_residuals=fin, max_residual=resid,
                    capacitance_f=cap, plate=plate_report, engine_memory=mem, body_dofs=bodies_dofs, total_s=time.perf_counter()-t_all,
                    probe_labels=[f'{k} {f}' for f in ('top', 'bottom') for k in F.PROBES], probe_coordinates_m=pc, receivers=list(F.RECEIVERS),
                    energy_every=ENERGY_EVERY, record_convention='slot k = u^(k+1) at t = (k+1) dt; impulse response (intermediate): analyse bursts only',
                    peak_rss_bytes=last['peak_rss_bytes'], peak_device_used_bytes_sampled=last['peak_device_used_bytes'])
        np.savez(rdir/'records.npz', disp=m0.disp, volt=m0.volt, dt=dt, t=record_times(steps, dt), energy=np.array(energies),
                 energy_steps=np.array(esteps), meta=json.dumps(meta, default=str))
        res = dict(completed=True, wall_seconds=time.perf_counter()-t_all, error=None, s_per_step=wall/steps, dofs=n, max_residual=resid,
                   peak_rss_bytes=last['peak_rss_bytes'], peak_device_used_bytes=last['peak_device_used_bytes'])
        (rdir/'result.json').write_text(json.dumps(res, indent=1)); print('DONE', name, json.dumps(res), flush=True)
    except Exception as e:
        prog.event('failed', extra=dict(error=repr(e)))
        (rdir/'result.json').write_text(json.dumps(dict(completed=False, wall_seconds=time.perf_counter()-t_all, error=traceback.format_exc()), indent=1))
        raise


def analyze():
    from examples import q5_speedup_tests2 as T2
    from traxis.material_config import plate_material
    from traxis.mesh_pass_metrics import compare
    from traxis.packet_arrival import arrival_row
    from traxis.record_time import burst_response
    hm, _ = plate_material(); E, nu, rho = hm.young_pa, hm.poisson, hm.density_kg_m3; cL = math.sqrt(E*(1-nu)/(rho*(1+nu)*(1-2*nu)))
    load = lambda p: (lambda z: dict(z, meta=json.loads(str(z['meta']))))(dict(np.load(p)))
    R = {n: load(F.OUT/n/'records.npz') for n in ('C-D', 'C-H')}; R.update({n: load(OUT/n/'records.npz') for n in NAMES})
    dt0, dtb = float(R['C-D']['dt']), float(R['C-D-best']['dt']); s = int(round(dtb/dt0))
    if abs(s*dt0-dtb) > 1e-6*dtb or float(R['C-H']['dt']) != dt0 or float(R['C-H-best']['dt']) != dtb: raise ValueError('time steps')
    C = {n: F._channels(R[n]) for n in R}; DTS = {n: float(R[n]['dt']) for n in R}

    def rows(a, b, ah=None, bh=None):
        out = []
        for q in C[b]:
            for fc in F.FREQS:
                ya = C[a][q]-(C[ah][q] if ah else 0.); yb = C[b][q]-(C[bh][q] if bh else 0.)
                # bursts on each run's own grid, then exact sub-sampling to the common grid t = (j+1) G (as q5_speedup_tests2.rows)
                G = max(DTS[a], DTS[b]); sa, sb = int(round(G/DTS[a])), int(round(G/DTS[b])); nG = min(len(ya)//sa, len(yb)//sb)
                _, yl = burst_response(ya[:nG*sa], DTS[a], fc); _, yr = burst_response(yb[:nG*sb], DTS[b], fc)
                yl, yr = yl[sa-1::sa], yr[sb-1::sb]; L = min(len(yl), len(yr)); yl, yr = yl[:L], yr[:L]; t = (np.arange(L)+1)*G
                row = compare(t, yl, yr, fc, float(t[-1]), arrival=False); arr = arrival_row(t, yl, yr, fc, limit_periods=T2.ARRIVAL)
                row.update(quantity=q, packet_arrival_max_periods=arr['packet_arrival_max_periods'], packet_unmatched=arr['packet_unmatched'],
                           ambiguous_splits=len(arr['ambiguous_splits']), tallest_peak_difference_periods=arr['tallest_peak_difference_periods'],
                           packet_arrival_pass=arr['packet_arrival_pass']); out.append(row)
        return out
    res = dict(criteria=dict(envelope=T2.ENV, phase_periods=T2.PHASE, packet_arrival_periods=T2.ARRIVAL, d4=1e-6), comparison={})
    for tag, args in (('defect', ('C-D-best', 'C-D')), ('healthy', ('C-H-best', 'C-H')), ('defect_minus_healthy', ('C-D-best', 'C-D', 'C-H-best', 'C-H'))):
        rr = rows(*args); res['comparison'][tag] = dict(summary=T1judge(T2, rr), rows=rr)
        print(tag, {k: res['comparison'][tag]['summary'][k] for k in ('pass_', 'worst_envelope', 'worst_phase', 'worst_packet_arrival', 'failures')}, flush=True)
    res['pass_'] = all(res['comparison'][t]['summary']['pass_'] for t in res['comparison'])
    # D4 (as q5_fullplate_runs.stage_analyze) for the new pair and the reference pair
    t_echo = ((F.XR-F.RR-(F.XA+F.RPZT))+(F.XR-F.RR-F.PROBES['pre x=200'][0]))/cL; res['D4'] = dict(t_echo_s=t_echo, limit=1e-6)
    for nm, (d, h) in (('reference', ('C-D', 'C-H')), ('best', ('C-D-best', 'C-H-best'))):
        i = list(F.PROBES).index('pre x=200'); k = len(F.PROBES); worst = []; dt = DTS[d]
        for face, j in (('top', i), ('bottom', k+i)):
            for c, comp in enumerate('xyz'):
                H = R[h]['disp'][:, c, j]; Dd = R[d]['disp'][:, c, j]
                if not np.any(H): continue
                for fc in F.FREQS:
                    t, yh = burst_response(H, dt, fc); _, yd = burst_response(Dd, dt, fc)
                    worst.append(dict(face=face, component=comp, f_khz=fc/1e3, rel=float(abs((yd-yh)[t < t_echo]).max()/abs(yh).max())))
        mx = max(worst, key=lambda r: r['rel']); res['D4'][nm] = dict(max_rel=mx['rel'], worst=mx, pass_=bool(mx['rel'] < 1e-6))
    # D - H floor before the first defect arrival at every channel; causality (healthy, before the bulk-P time)
    A = np.array([F.XA, 0.]); Rc = np.array([F.XR, 0.]); pts = dict(F.PROBES, receiver=(F.XB, 0.)); fl = {}; ca = {}
    for nm, (d, h) in (('reference', ('C-D', 'C-H')), ('best', ('C-D-best', 'C-H-best'))):
        frows, crows = [], []; dt = DTS[d]
        for q in C[h]:
            p = np.array(pts['receiver'] if q == 'receiver voltage' else pts[q.split(' ', 1)[1]]); rr = F.RPZT if q == 'receiver voltage' else 0.
            tP = max(np.linalg.norm(p-A)-F.RPZT-rr, 0.)/cL; tE = (max(np.linalg.norm(Rc-A)-F.RPZT-F.RR, 0.)+max(np.linalg.norm(p-Rc)-F.RR-rr, 0.))/cL
            for fc in F.FREQS:
                t, yh = burst_response(C[h][q], dt, fc); _, yd = burst_response(C[d][q], dt, fc); pk = abs(yh).max()
                frows.append(dict(quantity=q, f_khz=fc/1e3, t_s=tE, value=float(abs((yd-yh)[t < tE]).max()/pk)))
                crows.append(dict(quantity=q, f_khz=fc/1e3, t_s=tP, value=float(abs(yh[t < tP]).max()/pk) if (t < tP).any() else 0.))
        fl[nm] = dict(worst=max(frows, key=lambda r: r['value']), pass_=all(r['value'] < 1e-6 for r in frows))
        ca[nm] = dict(worst=max(crows, key=lambda r: r['value']), pass_=all(r['value'] < 1e-6 for r in crows))
    res['d_minus_h_floor'] = fl; res['causality'] = ca
    # energy (damped: bond dashpot, free edges): non-increasing after the impulse; total decay over the record
    en = {}
    for n in NAMES:
        e = R[n]['energy']; s = R[n]['energy_steps']; inc = np.diff(e)/e.max()
        en[n] = dict(samples=len(e), first=float(e[0]), last=float(e[-1]), decay_fraction=float(1-e[-1]/e[0]), max_rel_increase=float(inc.max()),
                     non_increasing=bool(inc.max() <= 1e-12), every_steps=int(s[1]-s[0]) if len(s) > 1 else None)
    res['energy'] = en
    # ME4 2x stability over the full record: finite everywhere, late amplitude not growing, energy non-increasing
    st = {}
    for n in NAMES:
        d = R[n]['disp']; amp = abs(d).max(axis=(1, 2)); k = len(amp)
        st[n] = dict(finite=bool(np.isfinite(d).all() and np.isfinite(R[n]['volt']).all()), max_first_half=float(amp[:k//2].max()),
                     max_last_quarter=float(amp[3*k//4:].max()), energy_non_increasing=en[n]['non_increasing'],
                     stable=bool(np.isfinite(d).all() and amp[3*k//4:].max() <= amp[:k//2].max() and en[n]['non_increasing']))
    res['stability'] = st
    res['timing'] = {n: dict(s_per_step=R[n]['meta'].get('s_per_step'), wall_s=R[n]['meta'].get('wall_s'), total_s=R[n]['meta'].get('total_s'),
                             peak_rss_bytes=R[n]['meta'].get('peak_rss_bytes'), peak_device=R[n]['meta'].get('peak_device_used_bytes_sampled'))
                     for n in R}
    print(json.dumps({k: res[k] for k in ('pass_', 'D4', 'd_minus_h_floor', 'causality', 'energy', 'stability', 'timing')}, indent=1, default=float), flush=True)
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'fullplate_compare.json').write_text(json.dumps(res, indent=1, default=float))


def T1judge(T2, rows):
    return T2.T1.judge(rows, T2.ENV)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'verify': verify()
    elif a == 'run': run(sys.argv[2])
    elif a == 'analyze': analyze()
    else: raise SystemExit(__doc__)
