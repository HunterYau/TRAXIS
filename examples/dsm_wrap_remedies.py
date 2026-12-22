"""Wrap remedies on the 900 us grid (docs/dsm-stage6-ray-walls-protocol.md, user decisions 2026-12-21, third round). NEW module.

(a) budget(): which pieces make the 50 kHz response too long (report only).
    A  causal-filter tail: envelope of burst (x) h_t vs burst alone.
    B  interaction hops: A0 group delay of one A <-> B hop from the plate wavenumbers.
    C  recess dwell: band-limited time spread of the recess scattering (plane-wave backscatter / forward scatter).
    D  per-round pre-arrival content (the R1 measure) of the existing A + B spectra (part1 step 2 npz), for two processings:
       V0 = H_t applied to the bin spectra before the periodic synthesis (P0 as implemented in step 2),
       V1 = raw spectra -> periodic synthesis on the record -> burst -> linear causal convolution with h_t (remedy b).
       V0 - V1 isolates the filter-tail share; V1 round 0 is the map-fit (main term) share; V1 rounds >= 1 the hop share.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, hilbert

from examples import dsm_assemble as da, dsm_assemble_walls as aw, dsm_stage6 as s6, dsm_causal_band as cb, dsm_compare as dc
from examples import dsm_stage6_second_hits as sh
from examples import dsm_interact2 as i2
from examples.dataset_step2_axisym import band_weight_v4, burst

RES = i2.RES; VERSION = 'wrap-remedies-1'


def load_spectra(tx):
    z = np.load(Path('outputs/dsm/stage6')/f'interact2_{tx}_spectra.npz'); rx = [m for m in sh.PZT8 if m != tx]
    return {m: z[f'P_{m}'] for m in rx}, z['Ps'], int(z['Kb']), rx


def burst_spec(f, fc, dt):
    t = np.arange(int(round(6/fc/dt)))*dt; b = burst(t, fc); return np.exp(-2j*np.pi*np.outer(f, t))@b*dt


def end_time(env, t, thr, i0=None):
    """Last time at which env >= thr * max(env) (searching from the peak on)."""
    i0 = int(np.argmax(env)) if i0 is None else i0; pk = env.max(); idx = np.nonzero(env[i0:] >= thr*pk)[0]
    return float(t[i0+idx[-1]]) if len(idx) else float(t[i0])


# ------------------------------------------------------------------------------------------------------------ processing
def process(Pj, Psj, v, dt, steps, variant, freqs):
    """{fc: final processed signal} of one spectrum set (one round) for receiver voltage v."""
    from traxis import dsm_method as dmm
    if variant == 'V0':
        H = cb.H_bins(dt); y, _ = aw.to_time_w(H*Pj, H*Psj, v, dt, steps); return da.bursts_of(y, dt, freqs)
    if variant == 'V5b':
        from examples import dsm_causal_band5 as c5
        c5.check_R(da.BINS); R = c5.R_window(da.BINS); y, _ = aw.to_time_w(R*Pj, R*Psj, v, dt, steps); return c5.direct_b(y, dt, freqs)
    y, _ = aw.to_time_w(Pj, Psj, v, dt, steps)
    if variant == 'V5':
        from examples import dsm_causal_band5 as c5
        return c5.method(y, dt, freqs)
    h = cb.h_t(dt)
    return {fc: fftconvolve(z, h)[:steps] for fc, z in da.bursts_of(y, dt, freqs).items()}


def process_self(Psj, dt, steps, variant, freqs):
    from traxis import dsm_method as dmm
    t = np.arange(steps)*dt
    if variant == 'V0':
        return da.bursts_of(dmm.synth(cb.H_bins(dt)*Psj, da.BINS, da.PERIOD, t, dt), dt, freqs)
    if variant == 'V5b':
        from examples import dsm_causal_band5 as c5
        return c5.direct_b(dmm.synth(c5.R_window(da.BINS)*Psj, da.BINS, da.PERIOD, t, dt), dt, freqs)
    if variant == 'V5':
        from examples import dsm_causal_band5 as c5
        return c5.method(dmm.synth(Psj, da.BINS, da.PERIOD, t, dt), dt, freqs)
    h = cb.h_t(dt); return {fc: fftconvolve(z, h)[:steps] for fc, z in da.bursts_of(dmm.synth(Psj, da.BINS, da.PERIOD, t, dt), dt, freqs).items()}


def round_metrics(tx, variant, rounds=None, freqs=None, log=print):
    """R1-type metrics per receiver (and self term) and burst: per round j, the content before t_min(j) - 10 us and the
    in-window (0-400 us) size, relative to the 0-400 us norm of the all-round signal."""
    freqs = freqs or dc.BURSTS; P, Ps, Kb, rx = load_spectra(tx); rounds = list(range(Kb+1)) if rounds is None else list(rounds)
    rh = s6.run(f'healthy_{tx}_map'); dt = rh['dt']; steps = len(rh['volt']); t = (np.arange(steps)+1)*dt; ts = np.arange(steps)*dt
    cen = i2.centres(['A', 'B']); W = t <= 400e-6; out = {}
    for m in rx+['_self']:
        tot = {fc: np.zeros(steps) for fc in freqs}; pre2 = {fc: [] for fc in freqs}; win2 = {fc: [] for fc in freqs}
        v = None if m == '_self' else rh['volt'][:, rh['ids'].index(m)]
        for j in rounds:
            sig = process_self(Ps[j], dt, steps, variant, freqs) if m == '_self' else process(P[m][j], Ps[j], v, dt, steps, variant, freqs)
            tm = i2.t_min_round(tx, tx if m == '_self' else m, ['A', 'B'], cen, j)-10e-6; tt = ts if m == '_self' else t
            for fc, y in sig.items():
                tot[fc] += y; pre2[fc].append(float(np.linalg.norm(y[tt < tm]))); win2[fc].append(float(np.linalg.norm(y[(tt <= 400e-6)])))
        res = {}
        for fc in freqs:
            tt = ts if m == '_self' else t; ref = float(np.linalg.norm(tot[fc][tt <= 400e-6]))
            pre = [p/ref for p in pre2[fc]]; size = [w/ref for w in win2[fc]]
            res[f'{fc/1e3:g}'] = dict(pre_sum=float(sum(pre)), pre_main=pre[0], pre_rounds=float(sum(pre[1:])), pre=pre, size=size)
        out[m] = res; log(f'{tx} {variant} {m}: ' + ' '.join(f'{k}:{r["pre_sum"]:.1e}' for k, r in res.items()), flush=True)
    return out, Kb


# ------------------------------------------------------------------------------------------------------------ (a) budget
def budget(txs=('P1', 'P2')):
    t0 = time.time(); rh = s6.run('healthy_P1_map'); dt = rh['dt']; steps = len(rh['volt']); t = np.arange(steps)*dt
    h = cb.h_t(dt); out = dict(test='Wrap remedy (a): budget of the response length (report only)', version=VERSION)
    # A: filter tail
    A = {}
    for fc in dc.BURSTS:
        b = burst(t, fc); eb = np.abs(hilbert(b)); ebh = np.abs(hilbert(fftconvolve(b, h)[:steps]))
        A[f'{fc/1e3:g}'] = {f'end_{thr:g}': dict(burst_us=end_time(eb, t, thr)*1e6, burst_h_us=end_time(ebh, t, thr)*1e6)
                            for thr in (1e-2, 1e-3, 1e-4)}
    out['A_filter_tail'] = A
    # B: hop delays (A0 group velocity from the plate wavenumbers)
    k = aw.wave_k(dt); f = da.BINS; cg = 2*np.pi*np.gradient(f)/np.gradient(k[:, 1])
    out['B_hop'] = {f'{f[b]/1e3:.1f}': dict(cg_A0=float(cg[b]), hop_cc_us=float(.192/cg[b]*1e6), hop_rim_us=float(.152/cg[b]*1e6))
                    for b in np.searchsorted(f, [21.2e3, 25e3, 30e3, 40e3, 50e3, 70e3, 100e3])}
    # C: recess dwell (plane A0 wave, scattered field at r = 60 mm, back and forward), band W4 x |burst spectrum|
    T, _ = da.load_table(); from scipy.special import hankel2
    n = np.arange(T.shape[1]); eps = np.where(n == 0, 1., 2.); r = .060; C = {}
    for fc in (50e3, 100e3):
        Bw = band_weight_v4(f)*np.abs(burst_spec(f, fc, dt)); Bw /= Bw.max(); row = {}
        for name, th in (('back', np.pi), ('forward', 0.)):
            for (i, j, lab) in ((1, 1, 'A0A0'), (0, 0, 'S0S0'), (2, 0, 'S0SH0')):
                F = np.array([np.sum(eps*(1j)**n*T[b, :, i, j]*np.cos(n*th)*hankel2(n, k[b, i]*r)) for b in range(len(f))])
                y = i2.coarse(Bw*F); y0 = i2.coarse(Bw*np.ones_like(F)); tc = np.arange(1800)*.5e-6
                e = np.abs(hilbert(y)); e0 = np.abs(hilbert(y0)); ip = int(np.argmax(e)); e = np.roll(e, 900-ip); e0 = np.roll(e0, 900-int(np.argmax(e0)))
                row[f'{lab}_{name}'] = {f'spread_{thr:g}': float((end_time(e, tc, thr, 900)-tc[900])*1e6) for thr in (1e-2, 1e-3)}
                row[f'{lab}_{name}'].update({f'band_only_{thr:g}': float((end_time(e0, tc, thr, 900)-tc[900])*1e6) for thr in (1e-2, 1e-3)})
        C[f'{fc/1e3:g}'] = row
    out['C_recess_dwell'] = C
    print(json.dumps({k: v for k, v in out.items() if k[0] in 'ABC'}, indent=1), flush=True)
    # D: per-round pre-arrival content, V0 vs V1
    out['D'] = {}
    for tx in txs:
        out['D'][tx] = {}
        for var in ('V0', 'V1'):
            res, Kb = round_metrics(tx, var); out['D'][tx][var] = res; out['D'][tx]['K_base'] = Kb
    # summary per burst: worst over receivers (and self)
    summ = {}
    for tx in txs:
        for var in ('V0', 'V1'):
            res = out['D'][tx][var]
            for fc in res['P5' if tx != 'P5' else 'P1']:
                key = f'{tx}_{var}_{fc}'
                summ[key] = dict(pre_sum=max(res[m][fc]['pre_sum'] for m in res), pre_main=max(res[m][fc]['pre_main'] for m in res),
                                 pre_rounds=max(res[m][fc]['pre_rounds'] for m in res),
                                 worst_at=max(res, key=lambda m: res[m][fc]['pre_sum']))
    out['summary'] = summ; out['wall_s'] = time.time()-t0
    i2.jdump('wrap_a_budget.json', out)
    for k_, v_ in summ.items(): print(k_, json.dumps(v_, default=float))
    return out


def r1_b5(tx='P1', variant='V5'):
    """R1 (registered, scope change): candidate (b) with the P1 rule (h5 after reconstruction), bursts 100-300 kHz."""
    from scipy.ndimage import maximum_filter1d
    from examples import dsm_causal_band5 as c5
    rh = s6.run(f'healthy_{tx}_map'); dt = rh['dt']; n = len(rh['volt']); t = np.arange(n)*dt; h = c5.h5b(dt) if variant == 'V5b' else c5.h5(dt); tail = {}
    for fc in c5.BURSTS:
        bh = fftconvolve(burst(t, fc), h)[:n]; e = maximum_filter1d(np.abs(bh), int(round(1/fc/dt))); pk = e.max()
        tail[f'{fc/1e3:g}'] = {f'end_{thr:g}_us': float(t[np.nonzero(e >= thr*pk)[0][-1]]*1e6) for thr in (1e-2, 1e-3, 1e-4)}
    print('h5 tail', json.dumps(tail), flush=True)
    res, Kb = round_metrics(tx, variant, freqs=list(c5.BURSTS))
    worst = {fc: max(res[m][fc]['pre_sum'] for m in res) for fc in res['_self']}
    out = dict(test=f'R1 (registered 6a58efd / f91c01b): candidate (b), {variant}', version=VERSION, filter=c5.VERSION_B if variant == 'V5b' else c5.VERSION,
               tx=tx, K_base=Kb, h5_tail=tail, per=res, worst=worst, worst_at={fc: max(res, key=lambda m: res[m][fc]['pre_sum']) for fc in worst},
               passed=bool(max(worst.values()) <= 1e-3))
    i2.jdump(f'wrap_b5_R1_{tx}.json' if variant == 'V5' else f'wrap_{variant}_R1_{tx}.json', out); print(json.dumps({k: out[k] for k in ('worst', 'worst_at', 'passed')}), flush=True); return out



def r5_b5(tx='P1', variant='V5'):
    """R5 (registered step 3 noise test, scope change): candidate (b) with h5, bursts 100-300 kHz."""
    from examples import dsm_causal_band5 as c5
    T0, _ = da.load_table(); floor = (np.abs(T0) < 1e-11) & (T0 != 0); rx = [m for m in sh.PZT8 if m != tx]
    cen = i2.centres(['A', 'B']); Kb = i2.K_rounds(tx, rx, ['A', 'B'], cen, 50e-6); fr = list(c5.BURSTS)

    def signals(A):
        rh = A['run']; dt = A['dt']; n = len(rh['volt']); Ps = A['Ps'][:Kb+1].sum(0); out = {}
        for m in rx:
            v = rh['volt'][:, rh['ids'].index(m)]
            for fc, z in process(A['P'][m][:Kb+1].sum(0), Ps, v, dt, n, variant, fr).items(): out[(m, fc)] = z
        return out
    A0 = i2.assemble2(tx, rx, K=Kb, T=T0); base = signals(A0); per = []
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed); xi = (rng.standard_normal(T0.shape)+1j*rng.standard_normal(T0.shape))/np.sqrt(2)
        A1 = i2.assemble2(tx, rx, K=Kb, T=T0+np.where(floor, np.abs(T0)*xi, 0.)); sig = signals(A1)
        d = {f'{m}_{fc/1e3:g}': i2.rel_window(sig[(m, fc)], base[(m, fc)], A0['dt']) for (m, fc) in base}
        kk = max(d, key=d.get); per.append(dict(seed=seed, worst=d[kk], at=kk, median=float(np.median(list(d.values()))), all=d))
        print(tx, seed, d[kk], kk, flush=True)
    worst = max(p['worst'] for p in per)
    out = dict(test=f'R5 (registered): noise-floor perturbation, candidate (b) {variant}, 100-300 kHz', version=VERSION, tx=tx, K_base=Kb,
               n_perturbed=int(floor.sum()), per=per, worst=worst, passed=bool(worst <= 1e-3))
    i2.jdump(f'wrap_b5_R5_{tx}.json' if variant == 'V5' else f'wrap_{variant}_R5_{tx}.json', out); print(json.dumps({k: out[k] for k in ('worst', 'passed')}), flush=True); return out


if __name__ == '__main__':
    {'budget': budget, 'r1': lambda: r1_b5(*sys.argv[2:]), 'r5': lambda: r5_b5(*sys.argv[2:])}[sys.argv[1]]()
