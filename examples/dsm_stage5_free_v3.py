"""Amendment 3 tests on the free plate (docs/dsm-stage5-amendment3.md): v3 wall matrices (outputs/dsm/walls3, version
checked), time cut on the scattered-wave coefficients only (pi_mode 'b_only'), v2 maps of amendment 1.
  python -m examples.dsm_stage5_free_v3 checkpi     verify that pi_mode 'b_only' is what the coupled solver does
  python -m examples.dsm_stage5_free_v3 k6          causality of the B->B wall kernels (main, main + corr)
  python -m examples.dsm_stage5_free_v3 k5          B->B iteration increments (main, main + corr)
  python -m examples.dsm_stage5_free_v3 t58b        5.8b: main (pass / fail), main + corr and no wall (report)
Results -> docs/research-results/dsm/stage5/walls3/.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_stage5_free as s5, dsm_walls3_tables as w3

RES = Path('docs/research-results/dsm/stage5/walls3'); T_SPLIT = 150e-6; ENV_LIM, PH_LIM = 1e-2, 5e-3
da.MAP_V2 = dict(ramp=25e-6, end=s5.WIN)                       # amendment 1 maps (as 'python -m examples.dsm_stage5_free t58b --v2')


def jdump(name, obj):
    RES.mkdir(parents=True, exist_ok=True)
    (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


def asm(sites, *, walls, interact=False, variant='main', pi_mode='b_only', receivers=('R', 'S'), maxit=30, tol=1e-8, log=None):
    R = s5.runs(); run = R['T']; T, _ = da.load_table(); CW = da.W_table(run['dt'])
    out, info = aw.assemble_walls(run, R, list(sites), [s5.CENTRE[s] for s in sites], T, CW, plate='free', t_split=T_SPLIT,
                                  steps=len(run['volt']), receivers=list(receivers), walls=walls, interact=interact, t0=300e-6,
                                  wall_loader=w3.wall_loader(variant), pi_mode=pi_mode, maxit=maxit, tol=tol, log=log)
    return out, info, run['dt']


def checkpi():
    """b_only: each coupled iteration applies Pi once per site (to T (M db)); a_and_b: twice. Count the calls and compare the
    first increment with a direct evaluation Pi(T(M db0)) / |db0|."""
    from examples.dataset_step2_axisym import band_weight_v4
    calls = {'n': 0}; orig = aw.Trunc.__call__
    def counted(self, X):
        calls['n'] += 1; return orig(self, X)
    aw.Trunc.__call__ = counted; res = {}
    try:
        for mode in ('b_only', 'a_and_b'):
            calls['n'] = 0; _, info, _ = asm(['B'], walls=True, pi_mode=mode, maxit=2, tol=0.); res[mode] = dict(pi_calls=calls['n'], increments=info['increments'])
    finally:
        aw.Trunc.__call__ = orig
    # direct evaluation of the first increment in b_only mode
    R = s5.runs(); run = R['T']; T, _ = da.load_table(); Pi = aw.Trunc(300e-6); W4 = band_weight_v4(da.BINS)[:, None, None, None]
    inc = da.fit_position(run, 'B', s5.CENTRE['B'], t_split=T_SPLIT); Ml = w3.wall_loader('main')('free', 'B', 'B')
    db0 = Pi(da.scatter(T, (W4*inc['coef'].sum(1))[:, None])[:, 0]); new = Pi(da.scatter(T, aw.apply_op(Ml, db0)[:, None])[:, 0])
    direct = float(np.linalg.norm(new)/np.linalg.norm(db0))
    ok = (res['b_only']['pi_calls'] == res['a_and_b']['pi_calls']-2) and abs(direct-res['b_only']['increments'][0]) <= 1e-12*max(direct, 1e-300)
    out = dict(test='pi_mode check: b_only applies Pi once per iteration and site (a_and_b twice); first increment vs direct Pi(T(M db0))',
               modes=res, direct_first_increment=direct, verified=bool(ok))
    jdump('checkpi.json', out); print(out); return out


def k6():
    """Energy fraction of the W4 band-limited B->B kernels in [-300 us, t_min), t_min = D_min / c_S0,max - 10 us."""
    from examples.dataset_step2_axisym import band_weight_v4
    from examples.dsm_stage1 import DT0
    from scipy.fft import irfft
    B = da.BINS; W4 = band_weight_v4(B); kk = aw.wave_k(DT0)
    cg = 2*np.pi*np.diff(B)/np.diff(kk[:, 0]); band = (W4[:-1] > 0) & (W4[1:] > 0); c_max = float(cg[band].max())
    D_min = 2*(.380-.265); t_min = D_min/c_max-10e-6; N = 4096; t = np.arange(N)*aw.PERIOD/N; ts = np.where(t < aw.PERIOD/2, t, t-aw.PERIOD)
    kidx = np.rint(B*aw.PERIOD).astype(int); out = {}
    for variant in ('main', 'main+corr'):
        Ms = [w3.load_M('free', 'B', 'B', b, variant=variant) for b in range(len(B))]; nmax = max(M.shape[0] for M in Ms)
        E = np.zeros(N)
        for blk in range(nmax):                                    # receiver order m (memory: one order at a time)
            F = np.zeros((N//2+1, nmax, 2, 3, 2, 3), complex)
            for b, M in enumerate(Ms):
                n = M.shape[0]
                if blk < n: F[kidx[b], :n] = np.moveaxis(M[blk], 2, 0)*W4[b]          # (n, fm, a, fn, c) of receiver order blk
            x = irfft(F.reshape(N//2+1, -1), n=N, axis=0); E += (x**2).sum(1)
        pre = (ts >= -300e-6) & (ts < t_min); frac = float(E[pre].sum()/E.sum())
        late = float(E[(ts >= -450e-6) & (ts < -300e-6)].sum()/E.sum())
        out[variant] = dict(fraction_before_t_min=frac, passed=frac <= 1e-4, fraction_in_minus450_minus300=late,
                            peak_time_us=float(ts[np.argmax(E)]*1e6))
    res = dict(test='K6 causality (amendment 3): W4 B->B wall kernels, energy in [-300 us, t_min) / total; limit 1e-4',
               D_min_m=D_min, c_S0_max_m_per_s=c_max, t_min_us=t_min*1e6, results=out, passed=all(v['passed'] for v in out.values()))
    jdump('k6.json', res); print(res); return res


def k5():
    out = {}
    for variant in ('main', 'main+corr'):
        t = time.time(); _, info, _ = asm(['B'], walls=True, variant=variant, log=print); e = info['increments']
        ratio = e[7]/e[0] if len(e) >= 8 else None      # unmeasured ratio = unresolved, never a pass (Codex review)
        falling = all(e[j+1] < e[j] for j in range(7, len(e)-1))
        out[variant] = dict(increments=e, iterations=info['iterations'], e8_over_e1=ratio, falling_after_8=falling,
                            passed=bool(ratio is not None and ratio <= 1e-4 and falling), t_s=time.time()-t)
        print(variant, {k: v for k, v in out[variant].items() if k != 'increments'}, flush=True)
    res = dict(test='K5 B->B iteration (amendment 3): e_8 / e_1 <= 1e-4 and decreasing after; pi_mode b_only', results=out,
               passed=out['main']['passed'])
    jdump('k5.json', res); return res


def t58b():
    rows_all = {}
    o, info, dt = asm(['B'], walls=True, variant='main'); rows, J, we, wp = s5.compare(o, dt, 'free_single_T', 'wall v3 main')
    res = dict(test='5.8b (amendment 3) free edges, single recess B, wall correction v3 (main), pi_mode b_only, v2 maps',
               limit=dict(envelope=ENV_LIM, phase_periods=PH_LIM), worst_envelope=we, worst_phase=wp,
               passed=bool(we <= ENV_LIM and wp <= PH_LIM), coupled=info, rows=rows)
    o2, info2, _ = asm(['B'], walls=True, variant='main+corr'); r2, J2, we2, wp2 = s5.compare(o2, dt, 'free_single_T', 'wall v3 main+corr')
    o3, _, _ = asm(['B'], walls=False); r3, J3, we3, wp3 = s5.compare(o3, dt, 'free_single_T', 'no wall')
    res['report'] = {'main + corr': dict(worst_envelope=we2, worst_phase=wp2, coupled=info2, rows=r2),
                     'no wall (5.8a v2)': dict(worst_envelope=we3, worst_phase=wp3, rows=r3)}
    def per_f(rows):
        out = {}
        for r in rows:
            if r['judged']: q = out.setdefault(r['fc_kHz'], dict(envelope=0., phase_periods=0.)); q['envelope'] = max(q['envelope'], r['envelope']); q['phase_periods'] = max(q['phase_periods'], r['phase_periods'])
        return out
    res['per_burst_frequency'] = {'main': per_f(rows), 'main + corr': per_f(r2), 'no wall': per_f(r3)}
    jdump('t58b_v3.json', res); print({k: v for k, v in res.items() if k not in ('rows', 'report')}); s5.show(rows); return res


if __name__ == '__main__':
    t0 = time.time(); fns = dict(checkpi=checkpi, k5=k5, k6=k6, t58b=t58b)
    for a in sys.argv[1:]:
        print('==', a, flush=True); r = fns[a]()
        if a in ('k5', 'k6') and not (r and r.get('passed')): print(f'STOP: {a} failed (amendment 3)'); sys.exit(2)
    print(f'{time.time()-t0:.0f} s')
