"""Check (b) with real-frequency synthesis and the v4 band (protocol amendment 4, sections 3 and 5).

python -m examples.dataset_step2b_rf v1 [period_us] [workers threads]     # validation V1 on the S1 cases
python -m examples.dataset_step2b_rf incident A0|A1|A2 [workers threads]   # round model, healthy, orders to the rule
python -m examples.dataset_step2b_rf refine3d                              # 3D R0 vs R1s / R2s (and own-source R1/R2, info), W4
python -m examples.dataset_step2b_rf decide                                # decision (amendment 2 rule, W4, source-matched 3D)
python -m examples.dataset_step2b_rf rerun [workers threads]               # check (b) with A3, real-frequency synthesis

Real-frequency synthesis: period P = N dt, N = next_fast_len(ceil(P0/dt)); bins f = k/P with W4(f) > 0; the processed
record is y = irfft(W4 B z U)[0 .. nt-1] (B: exact DTFT of the sampled burst, z = exp(i w dt): record slot k = u^(k+1)).
This is the periodic steady state of the same CD scheme, band-limited; it equals the transient record up to the period
wrap. The time-stepped (3D, round TD) records are processed with band_v4 on the burst-convolved 250 us record.
"""
import json
import math
import sys
import time

import numpy as np
from scipy.fft import irfft, next_fast_len

from examples.dataset_step2_axisym import DOCS, OUT, band_v4, band_weight_v4, bursts, jdump
from examples.dataset_step2_crosscheck import ENV_LIMIT, FREQS, PHASE_LIMIT, RECEIVERS, WIN_END
from examples.dataset_step2b_accuracy import ACC, RED_VAR, VARIANTS, Model, RULE_EXTRA, RULE_TOL, axi_mesh_variant, base_meta, point_loads, receivers
from examples.q5_phase3_strip import burst
from traxis import axisym_fd as fd, axisym_harmonic as ax

PERIOD = 450e-6
V1_ENV, V1_PHASE = 1e-4, 1e-5


class RealSynthesis:
    def __init__(self, dt, nsteps, period=PERIOD):
        self.dt, self.nsteps = dt, nsteps; self.N = next_fast_len(math.ceil(period/dt-1e-9)); self.P = self.N*dt
        k = np.arange(1, self.N//2+1); f = k/self.P; w = band_weight_v4(f); sel = w > 0
        self.k = k[sel]; self.freqs = f[sel]; self.W = w[sel]; self.omegas = 2*np.pi*self.freqs

    def burst_spectrum(self, b):
        b = np.asarray(b, float); kk = np.flatnonzero(b)
        return np.exp(-1j*np.outer(self.omegas, kk*self.dt))@b[kk]

    def records(self, U, B):
        z = np.exp(1j*self.omegas*self.dt); Y = (self.W*z*B).reshape((-1,)+(1,)*(U.ndim-1))*U
        full = np.zeros((self.N//2+1,)+U.shape[1:], complex); full[self.k] = Y
        return irfft(full, n=self.N, axis=0)[:self.nsteps]

    def meta(self):
        return dict(kind='real-frequency', band='v4 (20/30/440/470 kHz)', period_s=self.P, N=self.N, n_freq=len(self.k),
                    f_min_hz=float(self.freqs[0]), f_max_hz=float(self.freqs[-1]))


class ModelRF(Model):
    """Round model on the real-frequency grid (cache: outputs/dataset-step2/acc/<variant>_rf<period us>/)."""

    def __init__(self, variant, pool=None, period=PERIOD):
        self.variant = variant; self.dt, self.steps, probes = base_meta(); self.nt = self.steps
        self.mesh = axi_mesh_variant(*VARIANTS[variant]); self.names, self.rz, self.th = receivers(probes)
        self.nodes, self.Wr = ax.receiver_operator(self.mesh, self.rz); self.gather = np.array([3*j+c for j in self.nodes for c in range(3)])
        self.syn = RealSynthesis(self.dt, self.nt, period); self.Pm, self.Fm = point_loads(); self.pool = pool
        self.dir = ACC/f'{variant}_rf{round(period*1e6)}'; self.dir.mkdir(parents=True, exist_ok=True)
        self.B = {fc: self.syn.burst_spectrum(burst(np.arange(int(5/fc/self.dt)+2)*self.dt, fc)) for fc in FREQS}

    def processed(self, G, fc):
        return self.syn.records(G.reshape(len(G), -1), self.B[fc])


def proc_time(x, dt, fc):
    return band_v4(np.stack([bursts(x[:, j], dt, [fc])[fc] for j in range(x.shape[1])], axis=1), dt)


def pool_from(argv, w=6, t=2):
    return fd.Pool(int(argv[0]) if argv else w, solver=fd.SOLVER, threads=int(argv[1]) if len(argv) > 1 else t)


# -------------------------------------------------------------------------------------------------- V1
def v1(period, argv):
    from traxis.mesh_pass_metrics import compare
    pool = pool_from(argv); m = ModelRF('A0', pool, period); t = np.arange(m.nt)*m.dt+m.dt; keep = t <= WIN_END; rows = []; tick = time.perf_counter()
    print(f'V1: {m.syn.meta()}', flush=True)
    for n in (0, 5, 17):
        td = np.load(OUT/f'b_axi_n{n}.npz')
        for which in ('healthy', 'defect'):
            G = m.order(n, which)
            U = np.einsum('qj,tjc->tqc', m.Wr, td[which])
            u = np.stack([np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], m.th[q], n), axis=1) for q in range(len(m.names))], axis=1)
            x = u[1:m.nt+1].reshape(m.nt, -1)
            for fc in FREQS:
                a = proc_time(x, m.dt, fc); b = m.processed(G, fc); en = np.linalg.norm(a[keep], axis=0).reshape(-1, 3)
                for q in range(len(m.names)):
                    for c in range(3):
                        j = 3*q+c
                        if en[q, c] < .01*en[q].max() or en[q, c] == 0: continue
                        r = compare(t, b[:, j], a[:, j], fc, WIN_END, arrival=False)
                        rows.append(dict(order=n, which=which, frequency_hz=fc, receiver=m.names[q], component='xyz'[c], envelope_relative=r['envelope_relative'],
                                         phase_periods=r['phase_periods'], max_abs_rel=float(abs(a[keep, j]-b[keep, j]).max()/abs(a[keep, j]).max())))
            w = [r for r in rows if r['order'] == n and r['which'] == which]
            print(f'  V1 n={n} {which}: worst envelope {max(r["envelope_relative"] for r in w):.2e}, phase {max(r["phase_periods"] for r in w):.2e}', flush=True)
    pool.close()
    out = dict(limits=dict(envelope=V1_ENV, phase_periods=V1_PHASE), synthesis=m.syn.meta(), rows=rows, wall_s=time.perf_counter()-tick,
               worst_envelope=max(r['envelope_relative'] for r in rows), worst_phase=max(r['phase_periods'] for r in rows), swap_peak=fd.Pool.peak_swap, solver=fd.SOLVER)
    out['passed'] = bool(out['worst_envelope'] <= V1_ENV and out['worst_phase'] <= V1_PHASE)
    jdump(DOCS/f'check_b_v1_rf{round(period*1e6)}.json', out)
    print(f"V1 ({period*1e6:.0f} us) {'PASS' if out['passed'] else 'FAIL'}: worst envelope {out['worst_envelope']:.2e}, phase {out['worst_phase']:.2e}")
    return out


def accepted_period():
    for p in (450, 900):
        f = DOCS/f'check_b_v1_rf{p}.json'
        if f.exists() and json.loads(f.read_text())['passed']: return p*1e-6
    return None


# -------------------------------------------------------------------------------------------------- incident, 3D refinement, decision, re-run
def incident(variant, argv):
    P = accepted_period()
    if P is None: raise RuntimeError('V1 has not passed: real-frequency check (b) not accepted')
    pool = pool_from(argv); m = ModelRF(variant, pool, P); res = m.run_rule('healthy', 'healthy'); pool.close()
    print(f'{variant} incident (real-frequency, W4): N = {res["N"]} (orders run {res["orders_run"]})'); return res


def _cmp(test, ref, dt, nt, label):
    from traxis.mesh_pass_metrics import compare
    t = np.arange(nt)*dt+dt; keep = t <= WIN_END; rows = []
    for fc in FREQS:
        a, b = test[fc], ref[fc]; en = np.linalg.norm(b[keep], axis=0).reshape(-1, 3)
        for q in range(4):
            for c in range(3):
                j = 3*q+c
                if en[q, c] == 0 or en[q, c] < .01*en[q].max(): continue
                r = compare(t, a[:, j], b[:, j], fc, WIN_END, arrival=False)
                rows.append(dict(frequency_hz=fc, receiver=list(RECEIVERS)[q], component='xyz'[c], envelope_relative=r['envelope_relative'], phase_periods=r['phase_periods']))
    out = dict(label=label, rows=rows, worst_envelope=max(r['envelope_relative'] for r in rows), worst_phase=max(r['phase_periods'] for r in rows))
    print(f"  {label}: worst envelope {100*out['worst_envelope']:.4f} %, phase {out['worst_phase']:.5f}", flush=True); return out


def _red(v):
    z = np.load(ACC/f'red_{v}.npz'); d = float(z['dt']); x = np.transpose(z['disp'], (0, 2, 1)).reshape(len(z['disp']), -1)
    return {fc: proc_time(x, d, fc) for fc in FREQS}, (d, len(x))


def refine3d():
    P = {}; red = {}
    for v in ('R0', 'R1', 'R2', 'R1s', 'R2s'):
        if (ACC/f'red_{v}.npz').exists(): P[v], red[v] = _red(v)
    res = {}
    for a, b, role in (('R0', 'R1s', 'decision'), ('R0', 'R2s', 'decision'), ('R0', 'R1', 'information (own source)'), ('R0', 'R2', 'information (own source)'),
                       ('R1', 'R1s', 'information (source effect on R1)')):
        if a in P and b in P: res[f'3D {a} vs {b}'] = dict(role=role, **_cmp(P[a], P[b], *red[b], f'3D {a} vs {b} [{role}]'))
    jdump(DOCS/'check_b_3d_refinement_v4.json', res); return res


FLOOR_V6 = dict(envelope=3e-4, phase=2e-4)      # amendment 6: 10 % of the check (b) limits (0.3 %, 0.002 periods)


def decide(out='check_b_decision_v4.json', floor=None):
    """Fixed rule (amendments 1, 2, 4). floor (amendment 6): if BOTH refinement changes are below it (envelope and phase),
    the step passes whichever model changes more."""
    Pp = accepted_period()
    if Pp is None: raise RuntimeError('V1 has not passed')
    dt, nt, _ = base_meta(); r3 = refine3d(); P = {}
    for v in ('A0', 'A1', 'A2'):
        f = ACC/f'{v}_rf{round(Pp*1e6)}'/'sum_healthy.npz'
        if not f.exists(): raise RuntimeError(f'{v} incident (real-frequency) missing')
        m = ModelRF(v, None, Pp); P[v] = {fc: m.processed(np.load(f)['G'], fc) for fc in FREQS}
    res = dict(refinement=dict(r3), band='v4', synthesis=ModelRF('A0', None, Pp).syn.meta())
    for b in ('A1', 'A2'): res['refinement'][f'round A0 vs {b}'] = dict(role='decision', **_cmp(P['A0'], P[b], dt, nt, f'round A0 vs {b}'))
    c3 = [r for k, r in res['refinement'].items() if k.startswith('3D') and r['role'] == 'decision']
    cr = [r for k, r in res['refinement'].items() if k.startswith('round')]
    if len(c3) != 2: raise RuntimeError('R1s and R2s are required')
    e3, er = max(r['worst_envelope'] for r in c3), max(r['worst_envelope'] for r in cr)
    p3, pr = max(r['worst_phase'] for r in c3), max(r['worst_phase'] for r in cr)
    if abs(e3-er) <= .1*max(e3, er): less = '3D' if p3 > pr else 'round'; basis = 'phase (envelopes tie within 10 %)'
    else: less = '3D' if e3 > er else 'round'; basis = 'envelope'
    res['decision'] = dict(change_3d=dict(envelope=e3, phase=p3), change_round=dict(envelope=er, phase=pr), less_accurate=less, basis=basis)
    if floor is not None:
        below = bool(max(e3, er) < floor['envelope'] and max(p3, pr) < floor['phase'])
        res['decision'].update(floor=floor, below_floor=below, rule='amendment 6: pass if both changes are below the floor; else the fixed rule',
                               outcome='PASS (both refinement changes below the floor)' if below else ('STOP' if less == '3D' else 'round: re-run on A3'))
    jdump(DOCS/out, res)
    print(f"DECISION: less accurate = {less} ({basis}); 3D change {100*e3:.4f} % / {p3:.5f}, round change {100*er:.4f} % / {pr:.5f}")
    return res


def rerun(argv, variant='A3', out_name='check_b_rerun_v4.json'):
    from traxis.mesh_pass_metrics import compare
    Pp = accepted_period()
    if Pp is None: raise RuntimeError('V1 has not passed')
    pool = pool_from(argv); m = ModelRF(variant, pool, Pp); rule = m.run_rule('defect', 'scattered'); N = rule['orders_run']
    Gh = sum(m.order(n, 'healthy') for n in range(N)); Gd = sum(m.order(n, 'defect') for n in range(N)); pool.close()
    dt, nt = m.dt, m.nt; h3, d3 = np.load(OUT/'b3d_healthy.npz'), np.load(OUT/'b3d_defect.npz')
    U3 = {k: np.transpose(v['disp'], (0, 2, 1)).reshape(len(v['disp']), -1)[:nt] for k, v in (('healthy', h3), ('defect', d3))}
    t = np.arange(nt)*dt+dt; keep = t <= WIN_END; rows = []; names = list(RECEIVERS)
    for field in ('scattered', 'total', 'incident'):
        x3 = dict(scattered=U3['defect']-U3['healthy'], total=U3['defect'], incident=U3['healthy'])[field]
        Ga = dict(scattered=Gd-Gh, total=Gd, incident=Gh)[field]
        for fc in FREQS:
            b3 = proc_time(x3, dt, fc); ba = m.processed(Ga, fc); en = np.linalg.norm(b3[keep], axis=0).reshape(4, 3)
            for q, name in enumerate(names):
                for c, comp in enumerate('xyz'):
                    j = 3*q+c
                    if en[q, c] == 0: continue
                    judged = bool(en[q, c] >= .01*en[q].max()); r = compare(t, ba[:, j], b3[:, j], fc, WIN_END, arrival=False)
                    rows.append(dict(field=field, frequency_hz=fc, receiver=name, component=comp, judged=judged, energy_rel=float(en[q, c]/en[q].max()),
                                     envelope_relative=r['envelope_relative'], phase_periods=r['phase_periods'],
                                     pass_=bool(r['envelope_relative'] <= ENV_LIMIT and r['phase_periods'] <= PHASE_LIMIT) if judged else None))
    sc = [r for r in rows if r['field'] == 'scattered' and r['judged']]
    out = dict(variant=variant, band='v4', limits=dict(envelope=ENV_LIMIT, phase_periods=PHASE_LIMIT), N_x=rule['N'], orders_run=N, rows=rows,
               all_pass=all(r['pass_'] for r in sc), worst_envelope=max(r['envelope_relative'] for r in sc),
               worst_phase_periods=max(r['phase_periods'] for r in sc), judged_channels=len(sc), synthesis=m.syn.meta())
    jdump(DOCS/out_name, out)
    print(f"check (b) re-run ({variant}, real-frequency, W4): all pass {out['all_pass']} over {len(sc)} judged scattered channels; worst envelope "
          f"{100*out['worst_envelope']:.3f} %, worst phase {out['worst_phase_periods']:.5f} periods; N_x {rule['N']}")
    return out


if __name__ == '__main__':
    cmd = sys.argv[1]; a = sys.argv[2:]
    if cmd == 'v1': v1(float(a[0])*1e-6 if a else PERIOD, a[1:])
    elif cmd == 'incident': incident(a[0], a[1:])
    elif cmd == 'refine3d': refine3d()
    elif cmd == 'decide': decide()
    elif cmd == 'rerun': rerun(a)
