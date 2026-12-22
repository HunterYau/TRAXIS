"""DSM Stage 6 "second hits" measurement (docs/dsm-stage6-second-hits-protocol.md): the method WITHOUT defect -> edge(s)
-> defect paths vs the Stage 3 direct runs on the 500 mm plate, in cumulative windows and time slices, with a timing guard
and negative controls. Uses examples.dsm_stage6 (v2 maps, D4 receiver symmetry) and dsm_assemble_walls (walls off).
  python -m examples.dsm_stage6_second_hits <verify|selftest|single|two|controls|all>
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_compare as dc, dsm_stage6 as s6
from examples.dsm_stage1 import PZT8, REC500
from traxis.mesh_pass_metrics import end_window, windowed_errors
from traxis.modal_arrival import padded_analytic

RES = Path('docs/research-results/dsm/stage6/second_hits'); RUNS = s6.RUNS
ENV_LIM, PH_LIM = 1e-2, 5e-3; F_CUM, F_SLICE = .10, .02; REL_RX = 1e-2
CUM = [150e-6, 200e-6, 250e-6, 300e-6, 350e-6, 400e-6]
SLICES = [(0., 150e-6)]+[(a*1e-6, (a+50)*1e-6) for a in range(150, 400, 50)]
C_MAX = 5350.; R_PZT = 3.5e-3; R_REC = 20e-3; L = .5
VERSION = 'second-hits-1'

# method v2 (amendment 1), as `dsm_stage6 --v2`
da.MAP_V2 = dict(ramp=25e-6, end=400e-6); s6.T_SPLIT = 225e-6


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


# ------------------------------------------------------------------------------------------------------------ data check
def verify():
    """SHA256 of every Stage 3 file used vs the manifest."""
    man = json.load(open('docs/research-results/dsm/stage3/manifest.json'))['runs']; bad = []
    for run in ('healthy_P1_map', 'healthy_P2_map', 'single_P1', 'single_P2', 'two_P1', 'two_P2'):
        for fn, rec in man[run]['files'].items():
            if fn.endswith('.log'): continue
            h = hashlib.sha256()
            with open(RUNS/run/fn, 'rb') as f:
                for blk in iter(lambda: f.read(1 << 24), b''): h.update(blk)
            if h.hexdigest() != rec['sha256']: bad.append(f'{run}/{fn}')
    print('SHA256 check:', 'all match' if not bad else f'MISMATCH {bad}', flush=True)
    if bad: raise SystemExit('STOP: Stage 3 data differ from the manifest')
    return True


# ------------------------------------------------------------------------------------------------------------ geometry
def _mirror(p, e):
    x, y = p; return {'x0': (-x, y), 'xL': (2*L-x, y), 'y0': (x, -y), 'yL': (x, 2*L-y)}[e]


def edge_min(c):
    return min(c[0], L-c[0], c[1], L-c[1])


OPEN_MISSING = False      # results addendum: 'two_super' (no A <-> B interaction) also misses the open-plate A -> B paths


def timing(tx, rx, sites):
    """Arrival times (s) at the fastest speed: first echo of each defect, the second-hit candidates and the earliest."""
    P, Q = np.array(PZT8[tx])/1e3, np.array(PZT8[rx])/1e3; C = {s: np.array(REC500[s])/1e3 for s in sites}
    leg = lambda a, b: math.dist(a, b)-R_PZT-R_REC
    out = {f't1_{s}': (leg(P, C[s])+leg(Q, C[s]))/C_MAX for s in sites}
    for s in sites: out[f't2_self_{s}'] = out[f't1_{s}']+2*(edge_min(C[s])-R_REC)/C_MAX
    if len(sites) == 2:
        for s, r in ((sites[0], sites[1]), (sites[1], sites[0])):
            mid = min(math.dist(_mirror(C[s], e), C[r]) for e in ('x0', 'xL', 'y0', 'yL'))-2*R_REC
            out[f't2_{s}e{r}'] = (leg(P, C[s])+mid+leg(Q, C[r]))/C_MAX
            if OPEN_MISSING: out[f't2_{s}open{r}'] = (leg(P, C[s])+math.dist(C[s], C[r])-2*R_REC+leg(Q, C[r]))/C_MAX
    out['t2'] = min(v for k, v in out.items() if k.startswith('t2_')); return out


def echo_families(tx, rx, site, fc):
    """Arrival (s) of the first echo and of the earliest echo with one edge bounce on either leg, S0 and A0 at fc."""
    from examples.dsm_stage1 import DT0
    kk = aw.wave_k(DT0); B = da.BINS; fm = (B[:-1]+B[1:])/2; out = {}
    P, Q, Cc = np.array(PZT8[tx])/1e3, np.array(PZT8[rx])/1e3, np.array(REC500[site])/1e3
    d0 = math.dist(P, Cc)+math.dist(Cc, Q)
    d1 = min(min(math.dist(_mirror(P, e), Cc)+math.dist(Cc, Q), math.dist(P, Cc)+math.dist(Cc, _mirror(Q, e))) for e in ('x0', 'xL', 'y0', 'yL'))
    for i, nm in ((0, 'S0'), (1, 'A0')):
        cg = float(np.interp(fc, fm, 2*np.pi*np.diff(B)/np.diff(kk[:, i])))
        out[nm] = dict(c_g=cg, first_echo_us=(d0-2*R_PZT-2*R_REC)/cg*1e6, first_edge_echo_us=(d1-2*R_PZT-2*R_REC)/cg*1e6)
    return out


# ------------------------------------------------------------------------------------------------------------ metrics
def slice_weight(t, a, b, fc):
    P = 1/fc; w = end_window(t, b, P)
    return w-end_window(t, a, P) if a > 0 else w


def slice_errors(t, y_asm, y_dir, a, b, fc):
    """windowed_errors generalised to the slice weight (identical to it for a = 0)."""
    w = slice_weight(t, a, b, fc); aa = padded_analytic(np.asarray(y_asm, float)*w); af = padded_analytic(np.asarray(y_dir, float)*w)
    keep = (t < b) & (t >= (a-1/fc if a > 0 else -np.inf)); ea, ef = abs(aa[keep]), abs(af[keep]); ref = np.linalg.norm(af[keep])
    if ref == 0: return dict(envelope=None, phase_periods=None)
    wt = ef**2; dphi = np.angle(aa[keep]*np.conj(af[keep]))
    return dict(envelope=float(np.linalg.norm(ea-ef)/ref), phase_periods=float(np.sqrt(np.sum(wt*dphi**2)/np.sum(wt))/(2*np.pi)))


def rows_for(o, dt, tx, defect, receivers, label, sites):
    S, _ = dc.direct_signals(RUNS/f'{defect}_{tx}', RUNS/f'healthy_{tx}_map', receivers); rows = []
    for m in receivers:
        A = da.bursts_of(o[m]['y'], dt, dc.BURSTS); tm = timing(tx, m, sites)
        for fc in dc.BURSTS:
            s = S[(m, fc)]; y = A[fc][:len(s)]; t = (np.arange(len(s))+1)*dt; E = float(np.sum(s**2))
            r = dict(case=label, tx=tx, rx=m, fc_kHz=fc/1e3, t2_us=tm['t2']*1e6, timing_us={k: v*1e6 for k, v in tm.items()},
                     cum={}, slc={}, after={})
            for W in CUM + [tm['t2']]:
                key = 'guard' if W == tm['t2'] else f'{W*1e6:.0f}'
                e = windowed_errors(t, y, s, W, fc); w = end_window(t, W, 1/fc)
                r['cum'][key] = dict(W_us=W*1e6, envelope=float(e['envelope_relative']) if e['envelope_relative'] is not None else None,
                                     phase_periods=float(e['phase_periods']) if e['phase_periods'] is not None else None,
                                     F=float(np.sum((w*s)**2)/E), norm=float(np.linalg.norm(s[t <= W])))
            for a, b in SLICES:
                e = slice_errors(t, y, s, a, b, fc); w = slice_weight(t, a, b, fc)
                r['slc'][f'{a*1e6:.0f}-{b*1e6:.0f}'] = dict(**e, F=float(np.sum((w*s)**2)/E), norm=float(np.linalg.norm(w*s)))
            for W in CUM: r['after'][f'{W*1e6:.0f}'] = float(np.sum(s[t > W]**2)/E)
            r['echoes'] = {st: echo_families(tx, m, st, fc) for st in sites}
            rows.append(r)
    return rows


def judge(rows):
    """Signal rule + limits per window (in place): 'counted' and 'passed' per cumulative window / slice."""
    for kind, thr in (('cum', F_CUM), ('slc', F_SLICE)):
        keys = sorted({k for r in rows for k in r[kind]})
        for k in keys:
            for tx in {r['tx'] for r in rows}:
                for fc in {r['fc_kHz'] for r in rows}:
                    sel = [r for r in rows if r['tx'] == tx and r['fc_kHz'] == fc and k in r[kind]]
                    mx = max(r[kind][k]['norm'] for r in sel)
                    for r in sel:
                        q = r[kind][k]; q['counted'] = bool(q['F'] >= thr and q['norm'] >= REL_RX*mx and q['envelope'] is not None)
                        q['passed'] = bool(q['envelope'] is not None and q['envelope'] <= ENV_LIM and q['phase_periods'] <= PH_LIM)
    return rows


def summary(rows):
    out = {}
    for k in [f'{W*1e6:.0f}' for W in CUM]:
        C = [r['cum'][k] for r in rows if r['cum'][k]['counted']]
        out[f'cum {k}'] = dict(counted=len(C), of=len(rows), passed=sum(q['passed'] for q in C), all_passed=bool(C) and all(q['passed'] for q in C),
                               worst_envelope=max((q['envelope'] for q in C), default=None), worst_phase=max((q['phase_periods'] for q in C), default=None))
    for k in [f'{a*1e6:.0f}-{b*1e6:.0f}' for a, b in SLICES]:
        C = [r['slc'][k] for r in rows if r['slc'][k]['counted']]
        out[f'slice {k}'] = dict(counted=len(C), passed=sum(q['passed'] for q in C), worst_envelope=max((q['envelope'] for q in C), default=None),
                                 worst_phase=max((q['phase_periods'] for q in C), default=None))
    # guard: [0, t2] and every cumulative W <= t2
    G = []
    for r in rows:
        for k, q in r['cum'].items():
            if q['counted'] and q['W_us'] <= r['t2_us']+1e-9: G.append((r['tx'], r['rx'], r['fc_kHz'], k, q['envelope'], q['phase_periods'], q['passed']))
    out['guard'] = dict(counted=len(G), failed=[g for g in G if not g[6]], vacuous=not G, passed=bool(G) and all(g[6] for g in G))
    ok = [W*1e6 for W in CUM if out[f'cum {W*1e6:.0f}']['all_passed']]
    out['longest_clean_window_us'] = max(ok) if ok else None          # pre-registered: largest listed W with all counted rows passing
    out['clean_windows_us'] = ok
    # onset: first counted slice above the limits vs t2
    on = []
    for r in rows:
        for k, q in r['slc'].items():
            if q['counted'] and not q['passed']:
                a, b = map(float, k.split('-')); on.append(dict(tx=r['tx'], rx=r['rx'], fc=r['fc_kHz'], slice=k, t2_us=r['t2_us'], slice_end_after_t2=b > r['t2_us'])); break
    out['onset'] = dict(rows=on, all_after_t2=all(x['slice_end_after_t2'] for x in on))
    return out


# ------------------------------------------------------------------------------------------------------------ assembly
def truncate_table(T, eps):
    """(results addendum, after the first A + B run diverged) Per bin, zero the orders after the first order whose largest
    3 x 3 entry is below eps x the bin's largest entry. Above that order the table holds its numerical floor (1e-12..1e-13),
    which the Graf translation (Hankel functions of order up to 2 nT at small k d) amplifies without bound."""
    T = T.copy(); nc = []
    for b in range(T.shape[0]):
        mx = np.abs(T[b]).max(axis=(1, 2)); low = np.flatnonzero(mx < eps*mx.max()); n = int(low[0])-1 if len(low) else T.shape[1]-1
        T[b, n+1:] = 0.; nc.append(n)
    return T, nc


def assemble(tx, sites, *, interact, receivers, scale=1., shift_mm=None, t_eps=None):
    """dsm_stage6.assemble with walls off; options for the negative controls (table scale, B shifted by shift_mm) and the
    table-order truncation t_eps (results addendum)."""
    rh = s6.run(f'healthy_{tx}_map'); T, _ = da.load_table(scale=scale); CW = da.W_table(rh['dt'])
    if t_eps is not None: T, _ = truncate_table(T, t_eps)
    sh = np.zeros(2) if shift_mm is None else np.asarray(shift_mm, float); lab = None if shift_mm is None else f'shift{sh[0]:g}_{sh[1]:g}'
    cen = {s: np.array(REC500[s], float)+(sh if s == 'B' else 0.) for s in sites}
    orig = da.fit_position

    def site_fit(m, site, *, charge):
        c0 = np.array(REC500[site], float); c = cen[site]
        if m in ('P1', 'P2'):
            r = s6.run(f'healthy_{m}_map'); g = s6.group_at(r, c0)
            tr = None if lab is None or site != 'B' else (np.eye(2), lambda xy: xy, lab)
            return orig(r, g, c/1e3, charge=charge, t_split=s6.T_SPLIT, transform=tr)
        s, j = s6.source_of(m); r = s6.run(f'healthy_{s}_map'); R = s6.OPS[j][0].astype(float)
        fpt = lambda xy, j=j: (s6.OPS[j][0]@(xy.T*1e3)).T/1e3+np.asarray(s6.OPS[j][1], float)/1e3
        tl = f'g{j}to{site}'+('' if lab is None or site != 'B' else f'_{lab}')
        return orig(r, s6.group_at(r, s6.g_inv(j, c0)), c/1e3, charge=charge, t_split=s6.T_SPLIT, transform=(R, fpt, tl))

    def fp(r, name, centre, *, charge=False, t_split=None, **kw):
        if isinstance(r, dict) and r.get('_sym'): return site_fit(r['_m'], name[0], charge=charge)
        if lab is not None and name[0] == 'B': kw['transform'] = (np.eye(2), lambda xy: xy, lab)
        return orig(r, name, centre, charge=charge, t_split=t_split, **kw)
    rx = {m: dict(_sym=True, _m=m) for m in receivers}; da.fit_position = fp
    try:
        out, info = aw.assemble_walls(rh, rx, [f'{s}0' for s in sites], [cen[s]/1e3 for s in sites], T, CW, plate='val',
                                      t_split=s6.T_SPLIT, steps=len(rh['volt']), receivers=list(receivers), walls=False,
                                      interact=interact, t0=420e-6, wall_sites=list(sites))
    finally:
        da.fit_position = orig
    return out, info, rh['dt']


def case(name, *, scale=1., shift_mm=None, save=True, t_eps=None):
    global OPEN_MISSING
    sites, interact, defect = {'single': (['B'], False, 'single'), 'two': (['A', 'B'], True, 'two'), 'two_super': (['A', 'B'], False, 'two')}[name]
    OPEN_MISSING = name == 'two_super'; rows = []; infos = {}; t0 = time.time()
    for tx in ('P1', 'P2'):
        rec = [m for m in PZT8 if m != tx]
        o, info, dt = assemble(tx, sites, interact=interact, receivers=rec, scale=scale, shift_mm=shift_mm, t_eps=t_eps)
        rows += rows_for(o, dt, tx, defect, rec, name, sites); infos[tx] = info
        print(f'  {name} {tx}: assembled ({time.time()-t0:.0f} s)', flush=True)
    judge(rows); sm = summary(rows)
    sm['coupled_series'] = {tx: dict(iterations=v['iterations'], final_increment=(v['increments'] or [None])[-1],
                                     finite=bool(np.all(np.isfinite(v['increments']))), converged=bool(not v['increments'] or v['increments'][-1] < 1e-8))
                            for tx, v in infos.items()}       # Codex review: flag nonfinite / unconverged interaction series
    res = dict(test=f'second hits ({VERSION}): {name}, no wall correction' + (f', control table x{scale}' if scale != 1 else '')
               + (f', control B shifted {shift_mm} mm' if shift_mm is not None else '') + (f', table orders truncated at {t_eps:g}' if t_eps else ''), limits=dict(envelope=ENV_LIM, phase=PH_LIM,
               F_cum=F_CUM, F_slice=F_SLICE, rel_rx=REL_RX), summary=sm, coupled=infos, rows=rows, t_s=time.time()-t0)
    if save: jdump((f'{name}.json' if scale == 1 and shift_mm is None else f'{name}_control_{"scale" if scale != 1 else "shift"}.json')
                   .replace('.json', f'_teps{t_eps:g}.json' if t_eps else '.json'), res)
    print(json.dumps({k: v for k, v in sm.items() if k != 'onset'}, indent=0, default=str)[:4000], flush=True)
    return res


def controls():
    ref = json.load(open(RES/'single.json'))['rows']
    cnt = {(r['tx'], r['rx'], r['fc_kHz'], k): q['counted'] for r in ref for k, q in r['cum'].items() if k != 'guard'}
    out = {}
    for nm, kw in (('table x 1.1', dict(scale=1.1)), ('B shifted +10 mm in x', dict(shift_mm=(10., 0.)))):
        res = case('single', **kw); bad = []; ratios = []
        for r in res['rows']:
            for k, q in r['cum'].items():
                if k == 'guard' or not cnt[(r['tx'], r['rx'], r['fc_kHz'], k)]: continue
                ratios.append(max(q['envelope']/ENV_LIM, q['phase_periods']/PH_LIM))
                if q['passed']: bad.append((r['tx'], r['rx'], r['fc_kHz'], k, q['envelope'], q['phase_periods']))
        out[nm] = dict(rows=len(ratios), passed_rows=bad, median_ratio=float(np.median(ratios)), min_ratio=float(np.min(ratios)),
                       clearly_fails=not bad)
        print(nm, out[nm], flush=True)
    jdump('controls.json', dict(test='negative controls (single B): every counted row must fail in every cumulative window', results=out,
                                all_clearly_fail=all(v['clearly_fails'] for v in out.values())))
    if not all(v['clearly_fails'] for v in out.values()): print('STOP: a negative control passes'); sys.exit(2)
    return out


def selftest():
    """slice_errors(a = 0) == windowed_errors; slices sum to the 400 us window."""
    rng = np.random.default_rng(1); dt = 5e-8; t = (np.arange(9000)+1)*dt; fc = 1e5
    s = np.sin(2*np.pi*fc*t)*np.exp(-((t-2e-4)/5e-5)**2)+.1*rng.standard_normal(len(t)); y = s*1.01
    a = slice_errors(t, y, s, 0., 3e-4, fc); b = windowed_errors(t, y, s, 3e-4, fc)
    wsum = sum(slice_weight(t, a_, b_, fc) for a_, b_ in SLICES)
    ok = abs(a['envelope']-b['envelope_relative']) < 1e-14 and abs(a['phase_periods']-b['phase_periods']) < 1e-14 and np.abs(wsum-end_window(t, 4e-4, 1/fc)).max() < 1e-12
    print('selftest', 'PASS' if ok else 'FAIL', a, b); return ok


if __name__ == '__main__':
    t0 = time.time(); fns = dict(verify=verify, selftest=selftest, single=lambda: case('single'), two=lambda: case('two'), controls=controls,
               two_super=lambda: case('two_super'), two_teps9=lambda: case('two', t_eps=1e-9), two_teps7=lambda: case('two', t_eps=1e-7), single_teps9=lambda: case('single', t_eps=1e-9))
    for a in (fns if sys.argv[1] == 'all' else sys.argv[1:]):
        print('==', a, flush=True); r = fns[a]()
        if a == 'selftest' and not r: sys.exit('STOP: self-test failed')
        if isinstance(r, dict) and 'summary' in r and r['summary']['guard']['failed']:
            sys.exit(f'STOP: {a}: guard rows fail before the earliest second-hit arrival (Codex review: enforce the registered STOP)')
    print(f'{time.time()-t0:.0f} s')
