"""Analysis of the PZT-return runs (docs/dsm-stage6-ray-walls-protocol.md, 'PZT-return measurement', registered)."""
import json

import numpy as np

from examples import dsm_assemble as da, dsm_causal_band as cb, dsm_compare as dc
from examples.dsm_pzt_returns import OUT, RES

CG_A0 = {50e3: 2116, 100e3: 2621, 150e3: 2865, 200e3: 2996, 250e3: 3068, 270e3: 3085, 285e3: 3096, 300e3: 3106}


def group_delay(fc, dt):
    ff = np.linspace(.2*fc, 1.8*fc, 801); ph = np.unwrap(np.angle(cb.H_at(ff, dt)))
    from examples.dataset_step2_axisym import band_weight_v4
    S = (np.sinc((ff-fc)/fc*5/2)**2)*band_weight_v4(ff)**2; tg = -np.gradient(ph, 2*np.pi*ff); return float(np.sum(S*tg)/np.sum(S))


def kappa(fc, dt, r1=.0485, r2=.120):
    """[S_D(r1)/S_D(r2)] sqrt(r2/r1): A0->A0 backscatter of the recess table, burst-band averaged."""
    from scipy.special import hankel2
    from examples import dsm_assemble_walls as aw
    from examples.dataset_step2_axisym import band_weight_v4
    T, _ = da.load_table(); k = aw.wave_k(dt)[:, 1]; n = np.arange(T.shape[1]); eps = np.where(n == 0, 1., 2.)
    w = (np.sinc((da.BINS-fc)/fc*5/2)**2)*band_weight_v4(da.BINS)**2; S = {}
    for r in (r1, r2):
        u = np.array([np.sum(eps*(1j**n)*((-1.)**n)*T[b, :, 1, 1]*hankel2(n, k[b]*r)) for b in range(len(da.BINS))])
        S[r] = float(np.sqrt(np.sum(w*np.abs(u)**2)/np.sum(w)))
    return S[r1]/S[r2]*np.sqrt(r2/r1), S


def analyse():
    from scipy.signal import hilbert
    rec = {v: dc.load_records(OUT/v) for v in ('DP', 'D', 'P', 'none')}; dt = rec['DP']['dt']
    n = min(len(r['volt']) for r in rec.values()); t = (np.arange(n)+1)*dt; col = lambda v, k='R': rec[v]['volt'][:n, rec[v]['ids'].index(k)]
    I = (col('DP')-col('D'))-(col('P')-col('none')); S = col('DP')-col('P')
    PI = cb.direct(I, dt, dc.BURSTS); PS = cb.direct(S, dt, dc.BURSTS); rows = []
    for fc in dc.BURSTS:
        eI = np.abs(hilbert(PI[fc])); eS = np.abs(hilbert(PS[fc])); tg = group_delay(fc, dt)
        ts = .290/CG_A0[fc]+5/fc+tg; tend = t[-1]; peakS = float(eS.max())
        floor = float(eI[t < 45e-6].max()); m = t >= ts
        ret = float(eI[m].max()) if m.any() else float('nan'); t_pk = float(t[m][np.argmax(eI[m])]) if m.any() else None
        incon = bool((ts > tend-5/fc) or not m.any() or floor > .3*ret)
        kap, SD = kappa(fc, dt)
        rows.append(dict(fc_kHz=fc/1e3, window_start_us=ts*1e6, group_delay_us=tg*1e6, rho=ret/peakS, noise_floor_rel=floor/peakS,
                         I_peak_time_us=None if t_pk is None else t_pk*1e6, expected_return_us=(.485/CG_A0[fc]+2.5/fc+tg)*1e6,
                         I_energy_window_rel=float(np.sum(PI[fc][m]**2)/np.sum(PS[fc]**2)) if m.any() else None,
                         first_order_I_rel=float(eI[(t > 45e-6) & (t < ts)].max()/peakS) if np.any((t > 45e-6) & (t < ts)) else None,
                         inconclusive=incon, kappa=kap, S_D=SD, rho_closest=ret/peakS*kap))
    judged = [r for r in rows if not r['inconclusive']]
    build = bool(any(r['rho_closest'] > 2e-3 or r['rho'] > 2e-3 for r in judged))
    res = dict(test='PZT returns, step 1 measurement (registered)', rows=rows, judged=[r['fc_kHz'] for r in judged],
               max_rho=max((r['rho'] for r in judged), default=None), max_rho_closest=max((r['rho_closest'] for r in judged), default=None),
               build_table=build)
    (RES/'pzt_returns_step1.json').write_text(json.dumps(res, indent=1, default=float))
    for r in rows: print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k != 'S_D'})
    print('judged', res['judged'], 'max rho', res['max_rho'], 'max rho closest', res['max_rho_closest'], 'BUILD TABLE' if build else 'no table')
    return res
