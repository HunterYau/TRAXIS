"""8-PZT full plate, Stage B: three healthy runs at 450 us + record-length cuts (user approval 2026-12-14).

python -m examples.q5_plate8_stage_b <cut-run L_us | cut-check | run NAME | analyze>

Everything below is fixed BEFORE any Stage B result.

Model and solver: traxis.q5_plate8 (Stage A), healthy only, SM412-fitted v2, adopted solver defaults
(traxis.q5_solver.SolverConfig(): a+b+c+d+i+g+e2, h and j off), dt0 = 4.61186 ns (C-D/C-H), ME4 2x -> dt = 9.2237 ns
(check 3a: 0.769 x the ME4 limit). Unit 1 V impulse at step 0 on the transmitter, every other PZT open circuit.
Record 450 us: 97,575 dt0 = 48,788 ME4 steps; cuts at 350 / 400 / 450 us = the first 37,946 / 43,367 / 48,788 slots
(slot k = u^(k+1) at t = (k+1) dt, i.e. exactly the record a 350 / 400 / 450 us run would have).
Runs (in this order, one fresh process each):  P2-half (P2 transmitting, half model about x = 250 mm),
P1-full (P1 transmitting, full plate), P2-full (P2 transmitting, full plate).
Before each run the component hashes must equal the Stage A GPU-build hashes (docs/research-results/q5-8pzt/gpu*.json):
P2-half = gpu-half (all), P1-full = gpu (all), P2-full = gpu (every component that does not depend on the transmitter).

Cut test (before any full-plate run): the Step 5 coarse healthy layout (examples.q5_step5_layout C-H, its own
dt0 4.6124 ns, ME4 2x, adopted defaults) run to 450, 350 and 400 us (fresh process each). PASS iff the 450 us record
cut at 350 and 400 us is bitwise identical (np.array_equal) to the 350 and 400 us records, for the impulse records
(volt and every probe displacement) AND for the 5-cycle Hann bursts (traxis.record_time.burst_response, the analysis
signal: computed from the cut record and from the true-length record) at all 8 frequencies. If not bitwise: STOP.

Analysis signal: band-limited 5-cycle Hann bursts only (traxis.record_time.burst_response of the cut impulse record,
5 us end taper), 50, 100, 150, 200, 250, 270, 285, 300 kHz, all 8 judged. Every check is done separately for each cut.
Channel = PZT voltage (open receivers: open-circuit voltage; transmitter: the engine's G u / C channel).
  half vs full (P2): every channel of the half model (P1, P2, P6, P7, P8) vs the same channel of P2-full, whole record:
     envelope <= 0.3 %, phase <= 0.002 periods (traxis.mesh_pass_metrics.compare), packet-matched arrival
     <= 0.005 periods (traxis.packet_arrival.arrival_row, rules 1 + 2); judged as q5_speedup_tests.judge.
  symmetry inside a run (same limits): P1-full: P2 vs P8, P3 vs P7, P4 vs P6 (diagonal mirror);
     P2-full: P1 vs P3, P8 vs P4, P7 vs P5 (mirror x = 250).
  reciprocity between runs: V(c -> m) from P1-full vs V(m -> c) from P2-full for every corner c and mid-edge m, mapped
     with the Stage A permutation tables (V(g(a) -> g(b)) = V(a -> b)); relative = max |y_cm - y_mc| / max |y_mc| per
     frequency (bursts, whole cut record); limit 1e-5.
  energy: total energy (Engine, every 960 steps) never increases: max increase <= 1e-12 x max energy.
  causality: burst before the bulk-P time from the transmitter rim to the receiver rim, (|c_tx - c_rx| - 2 R) / c_L,
     <= 1e-6 of the burst peak (every receiver, every frequency).
  noise floor (reported, no limit): max |y_a - y_b| / max |y_b| over the exact mirror pairs (numerical floor of the run).
  ME4 2x stability over 450 us: everything finite, burst maximum in the last quarter <= maximum in the first half
     (every channel and frequency), energy non-increasing.
Record-length comparison: packets of the 450 us burst (band-limited as E1, modal_adaptive.packets, >= 5 % of the
  record's largest packet, peak and 10 % support inside 450 us) whose 10 % support ends after the cut (350 / 400 us);
  relative size = packet envelope peak / largest envelope peak in the 450 us record; labelled with the nearest
  predicted ray path (direct or one free-edge reflection, S0 / A0 / SH0; t = path / c_g + 2.5 / f) within 2.5 / f,
  else 'multiple / unassigned'.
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
OUT = Path('outputs/q5-8pzt/stage-b'); DOCS = Path('docs/research-results/q5-8pzt')
DT0 = 4.6118600513066685e-09
L_US = 450; CUTS_US = (350, 400, 450)
RUNS = {'P2-half': ('half-x250', 'P2'), 'P1-full': ('full', 'P1'), 'P2-full': ('full', 'P2')}
STAGE_A = {'P2-half': 'gpu-half', 'P1-full': 'gpu', 'P2-full': 'gpu'}
TX_INDEPENDENT = ('mesh_nodes', 'all_elements', 'elements_kept', 'recess_elements', 'constraints', 'bond', 'material', 'damping')
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3)
ENV, PHASE, ARRIVAL, RECIP, CAUSAL, ENERGY_TOL = 3e-3, 2e-3, 5e-3, 1e-5, 1e-6, 1e-12
ENERGY_EVERY, RESIDUAL_EVERY = 960, 1000
SYM_PAIRS = {'P1-full': [('P2', 'P8'), ('P3', 'P7'), ('P4', 'P6')], 'P2-full': [('P1', 'P3'), ('P8', 'P4'), ('P7', 'P5')]}
CUT_DIR = OUT/'cut-test'


def steps0(L_us, dt0=DT0):
    return math.ceil(L_us*1e-6/dt0-1e-9)


def n_me4(L_us, dt0=DT0, mult=2):
    return math.ceil(steps0(L_us, dt0)/mult-1e-9)


def _sha_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------- cut test (Step 5)
def cut_run(L):
    """Step 5 coarse healthy layout (C-H), adopted defaults, record L us; fresh process per length."""
    import cupy as cp
    import psutil
    from examples import q5_step5_layout as S5
    from examples.q5_fullplate_runs import Progress
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_solver import SolverConfig, json_meta
    plan = json.loads((S5.OUT/'layout_plan.json').read_text()); dt0 = plan['_common']['dt_main_s']; s0 = steps0(L, dt0)
    d = CUT_DIR/f'L{L}'; d.mkdir(parents=True, exist_ok=True)
    for f in ('progress.log', 'result.json'): (d/f).unlink(missing_ok=True)
    prog = Progress(d/'progress.log', f'cut-test L{L}', math.ceil(s0/2-1e-9), 2*dt0); t_all = time.perf_counter()
    try:
        with PeakMonitor(interval_s=.25) as mon:
            prog.event('building', extra=dict(free_ram_gb=psutil.virtual_memory().available/1e9))
            solver, probes, info = S5.build('C-H', config=SolverConfig())
            imp = np.zeros(s0); imp[0] = 1.; prog.event('propagating', 0)
            r = solver.run(dt0, imp, s0, actuator=0, receivers=(1, 0), probes=probes, residual_check_every=RESIDUAL_EVERY,
                           progress=lambda done, tot, el: prog.event('propagating', done))
            del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        meta = dict(case='C-H', L_us=L, dt0_s=dt0, steps0=s0, **r.metadata, **mon.peaks())
        np.savez(d/'records.npz', disp=r.disp, volt=r.volt, dt=r.dt, meta=json_meta(meta))
        prog.event('done', r.steps); prog.fh.close()
        (d/'result.json').write_text(json.dumps(dict(completed=True, wall_s=r.wall_s, steps=r.steps, total_s=time.perf_counter()-t_all)))
        print('DONE cut-test', L, r.steps, f'{r.wall_s:.0f} s', flush=True)
    except Exception as e:
        prog.event('failed', extra=dict(error=repr(e))); (d/'result.json').write_text(json.dumps(dict(completed=False, error=traceback.format_exc())))
        raise


def _channels_step5(z):
    d = z['disp']; out = {f'volt {i}': z['volt'][:, i] for i in range(z['volt'].shape[1])}
    for p in range(d.shape[2]):
        for c in range(3): out[f'disp p{p} {"xyz"[c]}'] = d[:, c, p]
    return out


def cut_check():
    from traxis.record_time import burst_response
    R = {L: dict(np.load(CUT_DIR/f'L{L}'/'records.npz')) for L in CUTS_US}
    dt = float(R[450]['dt']); res = dict(dt_s=dt, cuts={})
    if any(float(R[L]['dt']) != dt for L in CUTS_US): raise ValueError('time steps differ')
    full = _channels_step5(R[450]); ok = True
    for L in (350, 400):
        n = len(R[L]['volt']); true = _channels_step5(R[L]); rows = []
        imp_ok = all(np.array_equal(full[q][:n], true[q]) for q in true)
        imp_rows = {q: dict(identical=bool(np.array_equal(full[q][:n], true[q])), max_abs_diff=float(abs(full[q][:n]-true[q]).max())) for q in true}
        bok = True; info = []
        for q in true:
            if not np.any(true[q]): continue
            for fc in FREQS:
                t1, y1 = burst_response(full[q][:n], dt, fc); t2, y2 = burst_response(true[q], dt, fc)
                same = bool(np.array_equal(t1, t2) and np.array_equal(y1, y2)); bok &= same
                # informational: the 450 us burst itself cut at L (different end taper / FFT length: not expected bitwise)
                _, y450 = burst_response(full[q], dt, fc); m = len(y2)
                info.append(dict(channel=q, f_khz=fc/1e3, cut_record_burst_bitwise=same,
                                 burst450_cut_vs_true_max_rel=float(abs(y450[:m]-y2).max()/abs(y2).max())))
        res['cuts'][L] = dict(slots=n, impulse_bitwise=imp_ok, impulse_channels=imp_rows, burst_bitwise=bok,
                              burst_rows=info, pass_=bool(imp_ok and bok))
        ok &= imp_ok and bok
        print(f'cut {L} us: slots {n}, impulse bitwise {imp_ok}, bursts bitwise {bok}', flush=True)
    res['pass_'] = bool(ok); res['wall_s'] = {L: json.loads(str(R[L]['meta']))['wall_s'] for L in CUTS_US}
    DOCS.mkdir(parents=True, exist_ok=True); (DOCS/'stage_b_cut_test.json').write_text(json.dumps(res, indent=1, default=float))
    print('CUT TEST', 'PASS' if ok else 'FAIL (STOP)', flush=True)
    return ok


# ------------------------------------------------------------------------------------------------------- 8-PZT runs
def run_plate(name, steps_override=None):
    """One 8-PZT run in a fresh process; records in P order."""
    import cupy as cp
    import psutil
    from examples.q5_fullplate_runs import Progress
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_plate8 import build_cpu, engine_receivers, hashes, host_and_solver
    from traxis.q5_solver import SolverConfig, json_meta
    frame, tx = RUNS[name]; s0 = steps_override or steps0(L_US); tag = name if steps_override is None else f'{name}-test{s0}'
    d = OUT/tag; d.mkdir(parents=True, exist_ok=True)
    for f in ('progress.log', 'result.json'): (d/f).unlink(missing_ok=True)
    cfg = SolverConfig(); mult = cfg.me4_multiple; nst = math.ceil(s0/mult-1e-9)
    prog = Progress(d/'progress.log', tag, nst, DT0*mult); t_all = time.perf_counter(); marks = []
    try:
        with PeakMonitor(interval_s=.5) as mon:
            prog.event('building', extra=dict(free_ram_gb=psutil.virtual_memory().available/1e9, swap_used_bytes=psutil.swap_memory().used))
            b = build_cpu('healthy', frame, tx, body_mass=cfg.body_mass); hs = hashes(b)
            ref_path = DOCS/f'{STAGE_A[name]}.json'
            if ref_path.exists():
                ref = json.loads(ref_path.read_text(encoding='utf-8'))['hashes']
                keys = TX_INDEPENDENT if name == 'P2-full' else tuple(ref)
                bad = [k for k in keys if hs[k] != ref[k]]
                if bad: raise RuntimeError(f'{name}: components differ from the Stage A build: {bad}')
                hash_check = dict(reference=str(ref_path), compared=list(keys), equal=True,
                                  differing_tx_dependent=[k for k in ref if k not in keys and hs[k] != ref[k]])
            else: hash_check = dict(reference=None, note='no Stage A reference (test run)')
            rec, rec_ids = engine_receivers(b); act = b.ids.index(tx); ids = list(b.ids); bcfg = b.cfg
            solver, info = host_and_solver(b, cfg); b = None; gc.collect()
            prog.event('propagating', 0, extra=dict(detail=f'{name}: {solver.n:,} DOFs, {nst} ME4 steps'))
            imp = np.zeros(s0); imp[0] = 1.

            def progress(done, total, el):
                marks.append((int(done), float(el))); rr = solver.engine.residual_log[-1] if solver.engine.residual_log else None
                prog.event('propagating', done, dict(cg_residuals=dict(potential=rr['potential'], mass=rr['mass'])) if rr else None)
            r = solver.run(DT0, imp, s0, actuator=act, receivers=rec, residual_check_every=RESIDUAL_EVERY, progress=progress,
                           energy_every=ENERGY_EVERY)
            n = solver.n; cap = [float(c) for c in solver.slab.group.cap]
            del solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
        pk = mon.peaks(); last = prog.event('propagating', r.steps)
        order = [rec_ids.index(p) for p in ids]; volt = r.volt[:, order]                     # P order (model ids)
        meta = dict(run=name, tag=tag, frame=frame, transmitter=tx, ids=ids, engine_receivers=rec_ids, config=bcfg, hashes=hs,
                    hash_check=hash_check, dofs=n, host=info, capacitance_f=cap, **r.metadata, progress_marks=marks,
                    memory=dict(**pk, swap_used_bytes_end=psutil.swap_memory().used, progress_peak_rss=last['peak_rss_bytes'],
                                progress_peak_device=last['peak_device_used_bytes']),
                    record_convention='slot k = u^(k+1) at t = (k+1) dt; impulse response (intermediate): analyse bursts only')
        meta['solver_total_s'] = meta.pop('total_s', None); meta['total_s'] = time.perf_counter()-t_all
        np.savez(d/'records.npz', volt=volt, dt=r.dt, energy=r.energy, energy_steps=np.array(r.energy_steps), meta=json_meta(meta))
        res = dict(completed=True, wall_s=r.wall_s, total_s=time.perf_counter()-t_all, steps=r.steps, dofs=n, max_residual=r.max_residual,
                   peak_rss_bytes=pk['peak_rss_bytes'], process_lifetime_peak_bytes=pk['process_lifetime_peak_bytes'],
                   peak_device_used_bytes=pk['peak_device_used_bytes'], records_sha256=_sha_file(d/'records.npz'))
        prog.event('done', r.steps); prog.fh.close()
        (d/'result.json').write_text(json.dumps(res, indent=1)); print('DONE', tag, json.dumps(res), flush=True); return res
    except Exception as e:
        prog.event('failed', extra=dict(error=repr(e)))
        (d/'result.json').write_text(json.dumps(dict(completed=False, wall_s=time.perf_counter()-t_all, error=traceback.format_exc()), indent=1))
        raise


# ------------------------------------------------------------------------------------------------------------ analysis
def _load(name, root=None):
    z = dict(np.load((root or OUT)/name/'records.npz')); z['meta'] = json.loads(str(z['meta'])); return z


def _ch(z):
    return {p: z['volt'][:, j] for j, p in enumerate(z['meta']['ids'])}


def _burst(y, dt, n, fc):
    from traxis.record_time import burst_response
    return burst_response(y[:n], dt, fc)


def rows_compare(ya, yb, dt, n, label):
    """Burst comparison rows (ya judged against the reference yb) at every frequency, whole cut record."""
    from traxis.mesh_pass_metrics import compare
    from traxis.packet_arrival import arrival_row
    out = []
    for fc in FREQS:
        t, a = _burst(ya, dt, n, fc); _, b = _burst(yb, dt, n, fc)
        row = compare(t, a, b, fc, float(t[-1]), arrival=False); arr = arrival_row(t, a, b, fc, limit_periods=ARRIVAL)
        row.update(quantity=label, packet_arrival_max_periods=arr['packet_arrival_max_periods'], packet_unmatched=arr['packet_unmatched'],
                   ambiguous_splits=len(arr['ambiguous_splits']), tallest_peak_difference_periods=arr['tallest_peak_difference_periods'],
                   packet_arrival_pass=arr['packet_arrival_pass'], max_abs_rel_to_peak=float(abs(a-b).max()/abs(b).max()))
        out.append(row)
    return out


def judge(rows):
    from examples import q5_speedup_tests as T1
    if T1.PHASE != PHASE: raise ValueError('phase limit mismatch')
    j = T1.judge(rows, ENV); j['worst_abs_rel_to_peak'] = max(r['max_abs_rel_to_peak'] for r in rows); return j


def _perm(name):
    from traxis.q5_plate8 import SYMMETRIES, pzt_permutation
    return {op: pzt_permutation(op) for op in SYMMETRIES} if name is None else pzt_permutation(name)


def reciprocity_pairs():
    """(corner c, mid m) -> (channel of P1-full giving V(c->m), channel of P2-full giving V(m->c), ops used)."""
    P = _perm(None); corners, mids = ('P1', 'P3', 'P5', 'P7'), ('P2', 'P4', 'P6', 'P8'); out = []
    for c in corners:
        for m in mids:
            g = next(op for op, p in P.items() if p['P1'] == c); inv = {v: k for k, v in P[g].items()}       # V(c->m) = V(P1 -> g^-1(m))
            h = next(op for op, p in P.items() if p['P2'] == m); invh = {v: k for k, v in P[h].items()}     # V(m->c) = V(P2 -> h^-1(c))
            out.append(dict(corner=c, mid=m, p1_run_channel=inv[m], p2_run_channel=invh[c], ops=[g, h]))
    return out


def charge_reciprocity(C, dt, n):
    """INFORMATIONAL (added after the small-plate trial, not a pass criterion): open-circuit impedance reciprocity.
    The plain V(c->m) vs V(m->c) check compares two different electrical configurations (driven port shorted after the
    impulse, the other open), which is not an exactly reciprocal pair. With the driven electrode's charge
    Q = C (V - w), w = the actuator's G u / C channel, Z-reciprocity reads v_m(c) * (delta - w_m) = v_c(m) * (delta - w_c)
    (discrete convolution on t = j dt, slot k at (k+1) dt). Same bursts, frequencies and relative measure as the check."""
    from scipy.signal import fftconvolve
    seq = lambda r: np.r_[0., r[:n]]
    q_of = lambda w: np.r_[1., -w[:n]]
    out = []
    for q in reciprocity_pairs():
        vb2, wa2 = seq(C['P1-full'][q['p1_run_channel']]), C['P1-full']['P1']; va3, wb3 = seq(C['P2-full'][q['p2_run_channel']]), C['P2-full']['P2']
        A = fftconvolve(vb2, q_of(wb3))[1:n+1]; B = fftconvolve(va3, q_of(wa2))[1:n+1]
        for fc in FREQS:
            _, a = _burst(A, dt, n, fc); _, b = _burst(B, dt, n, fc); _, pa = _burst(vb2[1:], dt, n, fc); _, pb = _burst(va3[1:], dt, n, fc)
            out.append(dict(corner=q['corner'], mid=q['mid'], f_khz=fc/1e3, charge_corrected=float(abs(a-b).max()/abs(b).max()),
                            plain=float(abs(pa-pb).max()/abs(pb).max())))
    return dict(worst_charge_corrected=max(r['charge_corrected'] for r in out), worst_plain=max(r['plain'] for r in out), rows=out,
                note='informational only; the fixed check is the plain V-V reciprocity above')


def _paths(tx, rx, lx, ly):
    """Direct and single free-edge reflection path lengths (centre to centre, image method)."""
    x, y = rx; imgs = {'direct': (x, y), 'edge x=0': (-x, y), f'edge x={lx*1e3:.0f}': (2*lx-x, y), 'edge y=0': (x, -y), f'edge y={ly*1e3:.0f}': (x, 2*ly-y)}
    return {k: math.hypot(v[0]-tx[0], v[1]-tx[1]) for k, v in imgs.items()}


def record_packets(z, cg, L_cuts=(350, 400)):
    from traxis.mesh_pass_metrics import band_limit
    from traxis.modal_adaptive import packets
    from traxis.q5_plate8 import LX, LY, PZT_CENTERS
    ch = _ch(z); dt = float(z['dt']); n = n_me4(L_US); tx = z['meta']['transmitter']; out = []
    for rx, y in ch.items():
        if rx == tx: continue
        paths = _paths(PZT_CENTERS[tx], PZT_CENTERS[rx], LX, LY)
        for fc in FREQS:
            t, yb = _burst(y, dt, n, fc); h = band_limit(t, yb, fc); keep = t <= L_US*1e-6 + 1e-12
            found = packets(t[keep], h[keep], relative_height=.05); top = max((p['amplitude'] for p in found), default=0.)
            pred = {f'{mode} {k}': d/cg[(fc, mode)]+2.5/fc for k, d in paths.items() for mode in ('S0', 'A0', 'SH0')}
            for p in found:
                if p['clipped']: continue
                lab, tp = min(pred.items(), key=lambda kv: abs(kv[1]-p['time_s'])); lab = lab if abs(tp-p['time_s']) <= 2.5/fc else 'multiple / unassigned'
                for Lc in L_cuts:
                    if p['support_s'][1] > Lc*1e-6:
                        out.append(dict(pair=f'{tx}->{rx}', f_khz=fc/1e3, cut_us=Lc, peak_us=p['time_s']*1e6, support_us=[s*1e6 for s in p['support_s']],
                                        relative_size=p['amplitude']/top, fully_after_cut=bool(p['support_s'][0] > Lc*1e-6), path=lab))
    return out


def analyze(root=None, runs=None, n_cuts=None):
    """All Stage B checks; root / runs / n_cuts let the small-plate test reuse it with short records."""
    import importlib
    from traxis.material_config import plate_material
    from traxis.q5_plate8 import PZT_CENTERS, RPZT
    A = importlib.import_module('examples.q5_plate8_stage_a')
    root = root or OUT; runs = runs or {k: k for k in RUNS}
    R = {k: _load(v, root) for k, v in runs.items()}; dt = float(R['P1-full']['dt'])
    if any(float(z['dt']) != dt for z in R.values()): raise ValueError('time steps differ')
    hm, _ = plate_material(); E, nu, rho = hm.young_pa, hm.poisson, hm.density_kg_m3; cL = math.sqrt(E*(1-nu)/(rho*(1+nu)*(1-2*nu)))
    C = {k: _ch(z) for k, z in R.items()}; nrec = min(len(z['volt']) for z in R.values())
    cuts = n_cuts or {L: n_me4(L) for L in CUTS_US}
    if max(cuts.values()) > nrec: raise ValueError('record shorter than the cut')
    res = dict(limits=dict(envelope=ENV, phase_periods=PHASE, packet_arrival_periods=ARRIVAL, reciprocity=RECIP, causality=CAUSAL,
                           energy_tolerance=ENERGY_TOL), dt_s=dt, cuts={}, runs={})
    for k, z in R.items():
        m = z['meta']; res['runs'][k] = dict(dofs=m['dofs'], wall_s=m['wall_s'], total_s=m['total_s'], s_per_step=m['s_per_step'],
                                            steps=m['solver']['steps'], memory=m['memory'], hash_check=m['hash_check'], max_residual=m['max_residual'])
    for L, n in cuts.items():
        cut = {}
        # half vs full (P2)
        hv = []
        for p in C['P2-half']: hv += rows_compare(C['P2-half'][p], C['P2-full'][p], dt, n, p)
        cut['half_vs_full_P2'] = dict(summary=judge(hv), rows=hv)
        # symmetry inside each run
        sym = {}
        for run, pairs in SYM_PAIRS.items():
            rr = []
            for a, b in pairs: rr += rows_compare(C[run][a], C[run][b], dt, n, f'{a} vs {b}')
            sym[run] = dict(summary=judge(rr), rows=rr)
        cut['symmetry'] = sym
        # reciprocity
        rec = []
        for q in reciprocity_pairs():
            ya, yb = C['P1-full'][q['p1_run_channel']], C['P2-full'][q['p2_run_channel']]
            for fc in FREQS:
                _, a = _burst(ya, dt, n, fc); _, b = _burst(yb, dt, n, fc)
                rec.append(dict(q, f_khz=fc/1e3, relative=float(abs(a-b).max()/abs(b).max())))
        w = max(rec, key=lambda r: r['relative'])
        cut['reciprocity'] = dict(worst=w, pass_=bool(w['relative'] <= RECIP), rows=rec,
                                  by_frequency={f/1e3: max(r['relative'] for r in rec if r['f_khz'] == f/1e3) for f in FREQS})
        cut['reciprocity_charge_diagnostic'] = charge_reciprocity(C, dt, n)
        # causality + noise floor + stability per run
        caus, floor, stab = {}, {}, {}
        for run, ch in C.items():
            tx = R[run]['meta']['transmitter']; crow = []
            for p, y in ch.items():
                if p == tx: continue
                tP = max(math.dist(PZT_CENTERS[tx], PZT_CENTERS[p])-2*RPZT, 0.)/cL
                for fc in FREQS:
                    t, yb = _burst(y, dt, n, fc); pk = abs(yb).max()
                    crow.append(dict(channel=p, f_khz=fc/1e3, t_bulkP_s=tP, value=float(abs(yb[t < tP]).max()/pk) if (t < tP).any() else 0.))
            wc = max(crow, key=lambda r: r['value']); caus[run] = dict(worst=wc, pass_=bool(wc['value'] <= CAUSAL))
            if run in SYM_PAIRS:
                floor[run] = max(r['max_abs_rel_to_peak'] for r in sym[run]['rows'])
            srow = []
            for p, y in ch.items():
                for fc in FREQS:
                    t, yb = _burst(y, dt, n, fc); k = len(yb)
                    srow.append(dict(channel=p, f_khz=fc/1e3, first_half=float(abs(yb[:k//2]).max()), last_quarter=float(abs(yb[3*k//4:]).max())))
            stab[run] = dict(finite=bool(np.isfinite(R[run]['volt'][:n]).all()), late_not_growing=all(r['last_quarter'] <= r['first_half'] for r in srow),
                             worst_late_ratio=max(r['last_quarter']/r['first_half'] for r in srow if r['first_half'] > 0))
        cut['causality'] = caus; cut['noise_floor_mirror_pairs'] = floor; cut['stability'] = stab
        res['cuts'][L] = cut
        print(f'cut {L}: half-vs-full {cut["half_vs_full_P2"]["summary"]["pass_"]} env {cut["half_vs_full_P2"]["summary"]["worst_envelope"]} '
              f'| symmetry ' + ', '.join(f'{r} {s["summary"]["pass_"]} env {s["summary"]["worst_envelope"]}' for r, s in sym.items()) +
              f' | reciprocity {cut["reciprocity"]["pass_"]} {w["relative"]:.2e} | causality ' + ', '.join(f'{r} {c["worst"]["value"]:.1e}' for r, c in caus.items()),
              flush=True)
    # energy over the full record
    en = {}
    for run, z in R.items():
        e = np.asarray(z['energy'], float); inc = np.diff(e)/e.max() if len(e) > 1 else np.zeros(1)
        en[run] = dict(samples=len(e), first=float(e[0]), last=float(e[-1]), decay_fraction=float(1-e[-1]/e[0]), max_rel_increase=float(inc.max()),
                       non_increasing=bool(inc.max() <= ENERGY_TOL))
    res['energy'] = en
    for L in cuts:
        for run in res['cuts'][L]['stability']:
            s = res['cuts'][L]['stability'][run]; s['energy_non_increasing'] = en[run]['non_increasing']
            s['stable'] = bool(s['finite'] and s['late_not_growing'] and s['energy_non_increasing'])
    # record length: packets cut off at 350 / 400 us; timing marks
    if n_cuts is None:
        cg, *_ = A._velocities(); res['record_packets'] = {run: record_packets(R[run], cg) for run in ('P1-full', 'P2-full')}
        tm = {}
        for run, z in R.items():
            mk = np.array(z['meta']['progress_marks'], float)
            at = {L: float(np.interp(n_me4(L), mk[:, 0], mk[:, 1])) for L in CUTS_US} if len(mk) else {}
            tm[run] = dict(wall_s=z['meta']['wall_s'], total_s=z['meta']['total_s'], time_to_mark_s=at, mark_resolution_steps=480)
        res['timing'] = tm
    res['pass_'] = dict({f'cut {L}': dict(half_vs_full=c['half_vs_full_P2']['summary']['pass_'],
                                          symmetry={r: s['summary']['pass_'] for r, s in c['symmetry'].items()},
                                          reciprocity=c['reciprocity']['pass_'], causality={r: v['pass_'] for r, v in c['causality'].items()},
                                          stability={r: v['stable'] for r, v in c['stability'].items()}) for L, c in res['cuts'].items()},
                        energy={r: v['non_increasing'] for r, v in en.items()})
    return res


def timing_projection(res):
    """3060 Ti: MEASURED propagation time to the 350 / 400 / 450 us marks (progress marks, 480-step resolution) plus the
    measured build time; one set of healthy wave maps = P1-full + P2-half. H100: PROJECTED with the round-2 8-PZT
    H100 / 3060 Ti ratio (docs/research-results/q5-speedup-tests-2/projections.json, row +i+g+e2) applied to the
    measured 3060 Ti propagation; the running-DFT wave-map overhead (j, PROJECTED, ms per ME4 step) listed separately."""
    pj = json.loads(Path('docs/research-results/q5-speedup-tests-2/projections.json').read_text(encoding='utf-8'))
    row = pj['rows']['+i+g+e2(ME4 2x)']; ratio = row['pzt8_min_h100']/row['pzt8_min_3060']; dft = pj['dft']
    out = dict(h100_over_3060=ratio, ratio_label='PROJECTED (round 2, row +i+g+e2)', sets={})
    tm = res['timing']; build = {r: tm[r]['total_s']-tm[r]['wall_s'] for r in tm}
    for L in CUTS_US:
        prop = {r: tm[r]['time_to_mark_s'][L] for r in ('P1-full', 'P2-half')}; steps = n_me4(L)
        s3060 = sum(prop.values()); dft_ms = dft['pzt8_overhead_ms_h100']
        out['sets'][L] = dict(per_run_propagation_3060_s=prop, set_propagation_3060_min=s3060/60, set_build_3060_min=sum(build[r] for r in prop)/60,
                              label_3060='MEASURED', set_propagation_h100_min=s3060*ratio/60, label_h100='PROJECTED',
                              h100_dft_wave_map_overhead_min=1.5*steps*dft_ms/6e4, label_dft='PROJECTED (j off by default; 8 bins, whole top surface; full + half surface = 1.5 x the 8-PZT estimate, once per ME4 step)')
    return out


def stage_analyze():
    res = analyze(); res['projection'] = timing_projection(res); DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS/'stage_b_analysis.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res['pass_'], indent=1), flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'cut-run': cut_run(int(sys.argv[2]))
    elif a == 'cut-check': sys.exit(0 if cut_check() else 3)
    elif a == 'run': run_plate(sys.argv[2])
    elif a == 'analyze': stage_analyze()
    else: raise SystemExit(__doc__)
