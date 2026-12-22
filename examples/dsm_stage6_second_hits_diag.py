"""Report-only diagnostics for the Stage 6 second-hits measurement (added AFTER the first results; see the results doc).
The pre-registered guard [0, t2] (t2 at the fastest S0 speed on every leg) holds <= 5 % of the defect - healthy energy for
every pair, so it counted no row (vacuous). Diagnostic guard: second hits whose two PZT legs are A0 or SH0 (most of the
energy) cannot arrive before t2' = legs / 3132 m/s (fastest A0 / SH0 group velocity in the W4 band) + defect -> edge ->
defect round trip / 5350 m/s. Window [0, t2'] (end taper one period), same signal rule, same limits; report only.
Also saves the assembled and direct burst signals (outputs/dsm/stage6/second_hits_<case>_signals.npz).
  python -m examples.dsm_stage6_second_hits_diag <single|two>
"""
import json
import math
import sys

import numpy as np

from examples import dsm_compare as dc, dsm_stage6_second_hits as sh
from examples.dsm_stage1 import PZT8, REC500
from traxis.mesh_pass_metrics import end_window, windowed_errors

C_SLOW = 3132.


def t2_prime(tx, rx, sites):
    P, Q = np.array(PZT8[tx])/1e3, np.array(PZT8[rx])/1e3; C = {s: np.array(REC500[s])/1e3 for s in sites}
    leg = lambda a, b: math.dist(a, b)-sh.R_PZT-sh.R_REC; c = []
    for s in sites: c.append((leg(P, C[s])+leg(Q, C[s]))/C_SLOW+2*(sh.edge_min(C[s])-sh.R_REC)/sh.C_MAX)
    if len(sites) == 2:
        for s, r in ((sites[0], sites[1]), (sites[1], sites[0])):
            mid = min(math.dist(sh._mirror(C[s], e), C[r]) for e in ('x0', 'xL', 'y0', 'yL'))-2*sh.R_REC
            c.append((leg(P, C[s])+leg(Q, C[r]))/C_SLOW+mid/sh.C_MAX)
    return min(c)


def main(name):
    sites, interact, defect = {'single': (['B'], False, 'single'), 'two': (['A', 'B'], True, 'two'), 'two_super': (['A', 'B'], False, 'two')}[name]
    sh.OPEN_MISSING = name == 'two_super'; rows = []; sig = {}
    for tx in ('P1', 'P2'):
        rec = [m for m in PZT8 if m != tx]; o, info, dt = sh.assemble(tx, sites, interact=interact, receivers=rec)
        S, _ = dc.direct_signals(sh.RUNS/f'{defect}_{tx}', sh.RUNS/f'healthy_{tx}_map', rec)
        for m in rec:
            A = sh.da.bursts_of(o[m]['y'], dt, dc.BURSTS)
            for fc in dc.BURSTS:
                s = S[(m, fc)]; y = A[fc][:len(s)]; t = (np.arange(len(s))+1)*dt; E = float(np.sum(s**2)); W = t2_prime(tx, m, sites)
                e = windowed_errors(t, y, s, W, fc); w = end_window(t, W, 1/fc)
                rows.append(dict(tx=tx, rx=m, fc_kHz=fc/1e3, t2p_us=W*1e6, envelope=e['envelope_relative'], phase_periods=e['phase_periods'],
                                 F=float(np.sum((w*s)**2)/E), norm=float(np.linalg.norm(s[t <= W]))))
                sig[f'{tx}_{m}_{int(fc/1e3)}_asm'] = y.astype(np.float32); sig[f'{tx}_{m}_{int(fc/1e3)}_dir'] = s.astype(np.float32)
        sig['dt'] = np.array(dt)
    for tx in ('P1', 'P2'):
        for fc in dc.BURSTS:
            sel = [r for r in rows if r['tx'] == tx and r['fc_kHz'] == fc/1e3]; mx = max(r['norm'] for r in sel)
            for r in sel:
                r['counted'] = bool(r['F'] >= sh.F_CUM and r['norm'] >= sh.REL_RX*mx)
                r['passed'] = bool(r['envelope'] <= sh.ENV_LIM and r['phase_periods'] <= sh.PH_LIM)
    C = [r for r in rows if r['counted']]
    res = dict(test="diagnostic guard [0, t2'] (report only, not pre-registered)", counted=len(C), passed=sum(r['passed'] for r in C),
               worst_envelope=max((r['envelope'] for r in C), default=None), worst_phase=max((r['phase_periods'] for r in C), default=None),
               failed=[r for r in C if not r['passed']], rows=rows)
    sh.jdump(f'{name}_diag_guard.json', res); np.savez_compressed(f'outputs/dsm/stage6/second_hits_{name}_signals.npz', **sig)
    print({k: v for k, v in res.items() if k not in ('rows',)})
    for r in rows: print(f"{r['tx']}->{r['rx']} {r['fc_kHz']:5.0f} t2' {r['t2p_us']:5.0f} F {r['F']:.3f} env {r['envelope']:.2e} ph {r['phase_periods']:.2e} {'C' if r['counted'] else '-'}{'' if r['passed'] else ' X'}")




def residual_onset(name):
    """Report only: envelope of the residual (assembled - direct) vs the signal envelope, before and after the pre-registered
    earliest second-hit arrival t2 (fastest S0 on every leg). 'pre' uses t <= t2; it is meaningful where the signal envelope
    before t2 reaches >= 10 % of the pair's full-record envelope peak (amplitude, not energy)."""
    from traxis.modal_arrival import padded_analytic
    sites = {'single': ['B'], 'two': ['A', 'B'], 'two_super': ['A', 'B']}[name]; sh.OPEN_MISSING = name == 'two_super'
    z = np.load(f'outputs/dsm/stage6/second_hits_{name}_signals.npz'); dt = float(z['dt']); rows = []
    for tx in ('P1', 'P2'):
        for m in [p for p in PZT8 if p != tx]:
            t2 = sh.timing(tx, m, sites)['t2']
            for fc in dc.BURSTS:
                y = z[f'{tx}_{m}_{int(fc/1e3)}_asm'].astype(float); s = z[f'{tx}_{m}_{int(fc/1e3)}_dir'].astype(float); t = (np.arange(len(s))+1)*dt
                es = abs(padded_analytic(s)); er = abs(padded_analytic(y-s)); pre = t <= t2; post = (t > t2) & (t <= 400e-6)
                onset = next((float(tt) for tt, a, b in zip(t, er, es) if tt > 0 and a > .01*es.max()), None)
                rows.append(dict(tx=tx, rx=m, fc_kHz=fc/1e3, t2_us=t2*1e6, pre_signal_rel_peak=float(es[pre].max()/es.max()),
                                 pre_res_over_sig=float(er[pre].max()/es[pre].max()), post_res_over_peak=float(er[post].max()/es.max()),
                                 res_onset_1pct_us=None if onset is None else onset*1e6))
    M = [r for r in rows if r['pre_signal_rel_peak'] >= .1]
    res = dict(test='residual envelope before / after t2 (report only)', rows_meaningful_pre=len(M), of=len(rows),
               worst_pre_res_over_sig=max((r['pre_res_over_sig'] for r in M), default=None),
               onset_before_t2=[r for r in rows if r['res_onset_1pct_us'] is not None and r['res_onset_1pct_us'] < r['t2_us']],
               onset_minus_t2_us=sorted(r['res_onset_1pct_us']-r['t2_us'] for r in rows if r['res_onset_1pct_us'] is not None), rows=rows)
    sh.jdump(f'{name}_residual_onset.json', res)
    print({k: v for k, v in res.items() if k not in ('rows', 'onset_minus_t2_us')}); q = np.array(res['onset_minus_t2_us'])
    print('residual onset (1 pct of peak) - t2, us: min %.1f  p5 %.1f  median %.1f  max %.1f' % (q.min(), np.percentile(q, 5), np.median(q), q.max()))
    return res


if __name__ == '__main__':
    (residual_onset if len(sys.argv) > 2 and sys.argv[2] == 'onset' else main)(sys.argv[1])
