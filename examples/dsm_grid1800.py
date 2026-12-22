"""1800 us reference grid for the full-window check R2 (docs/dsm-stage6-ray-walls-protocol.md, user approval 2026-12-21):
recess-table D40_d2 at the 1800 us mid-bins in 25-320 kHz (label _mid1800), and P1 map fits at those bins (never written to the
900 us fit cache: the fit cache tag does not carry the bins). NEW module."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da

LO, HI = 25e3, 320e3; LABEL = '_mid1800'
FITDIR = Path('outputs/dsm/fits_mid1800')
# mid-bin bands: 'a' (R2 band, built first) and 'b' (the rest of the 1800 us grid inside the 900 us bin range)
BANDS_MID = {'a': dict(sel=lambda f: (f >= 25e3) & (f <= 320e3), label='_mid1800', fitdir='outputs/dsm/fits_mid1800'),
             'b': dict(sel=lambda f: ((f < 25e3) | (f > 320e3)) & (f >= 21e3) & (f <= 469e3), label='_mid1800b', fitdir='outputs/dsm/fits_mid1800b')}
_BAND = ['a']


def use_band(key):
    global LABEL, FITDIR
    _BAND[0] = key; LABEL = BANDS_MID[key]['label']; FITDIR = Path(BANDS_MID[key]['fitdir'])


def mid_bins():
    k = np.arange(1, 2*500, 2); f = k/1800e-6; return f[BANDS_MID[_BAND[0]]['sel'](f)]


def build_table(workers=8):
    from examples.dataset_step2_tables_queue import shape_task
    t0 = time.time(); r = shape_task(40, 2., workers, orders=list(range(35)), label=LABEL, freqs=mid_bins())
    print('table done', r, f'{time.time()-t0:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------------------------ inputs at the mid-bins
def _save_fit(name, o):
    FITDIR.mkdir(parents=True, exist_ok=True); np.savez(FITDIR/f'{name}.npz', **o, _freqs=mid_bins())


def _load_fit(name):
    """Cached fit at the mid-bins; the stored frequency vector must equal mid_bins() (Codex: keys must carry the band)."""
    p = FITDIR/f'{name}.npz'
    if not p.exists(): return None
    z = np.load(p)
    if '_freqs' not in z.files or len(z['_freqs']) != len(mid_bins()) or not np.allclose(z['_freqs'], mid_bins(), rtol=0, atol=1e-3):
        raise RuntimeError(f'{p}: stored frequencies missing or different from the current band')
    return {k: z[k] for k in z.files if k != '_freqs'}


def tx_fit_mid(tx, site, charge):
    from examples import dsm_stage6 as s6, dsm_stage6_second_hits as sh
    name = f'{tx}_{site}_{"Q" if charge else "V"}'; o = _load_fit(name)
    if o is None:
        rh = s6.run(f'healthy_{tx}_map'); c0 = np.array(sh.REC500[site], float)
        o = da.fit_position(rh, f'{site}0', c0/1e3, charge=charge, t_split=s6.T_SPLIT, bins=mid_bins(), cache=False); _save_fit(name, o)
    return o


def site_fit_mid(m, site, charge):
    """As dsm_stage6.site_fit, at the mid-bins, uncached in the 900 us fit cache."""
    from examples import dsm_stage6 as s6, dsm_stage6_second_hits as _sh  # noqa: F401  (Stage 6 fit settings)
    name = f'site_{m}_{site}_{"Q" if charge else "V"}'; o = _load_fit(name)
    if o is not None: return o
    c = np.array(s6.REC500[site], float)
    if m in ('P1', 'P2'):
        rh = s6.run(f'healthy_{m}_map'); o = da.fit_position(rh, s6.group_at(rh, c), c/1e3, charge=charge, t_split=s6.T_SPLIT, bins=mid_bins(), cache=False)
    else:
        s, j = s6.source_of(m); rh = s6.run(f'healthy_{s}_map'); src_c = s6.g_inv(j, c); R = s6.OPS[j][0].astype(float)
        fpt = lambda xy, j=j: (s6.OPS[j][0]@(xy.T*1e3)).T/1e3+np.asarray(s6.OPS[j][1], float)/1e3
        o = da.fit_position(rh, s6.group_at(rh, src_c), c/1e3, charge=charge, t_split=s6.T_SPLIT, transform=(R, fpt, f'g{j}to{site}'),
                            bins=mid_bins(), cache=False)
    _save_fit(name, o); return o


def fits(tx='P1'):
    from examples import dsm_stage6_second_hits as sh
    t0 = time.time(); rx = [m for m in sh.PZT8 if m != tx]
    for s in ('A', 'B'):
        for q in (False, True): tx_fit_mid(tx, s, q); print(f'tx fit {s} {q}: {time.time()-t0:.0f} s', flush=True)
        for m in rx: site_fit_mid(m, s, True); print(f'site fit {m} {s}: {time.time()-t0:.0f} s', flush=True)


MID_LABELS = ['_mid1800', '_mid1800b']


def table_mid_label(lab):
    """(freqs, T) of a mid-bin recess table (top convention, (bins, NMAX+1, 3, 3), as dsm_assemble.load_table)."""
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_tables_queue import apply_conv, conv_table, load_T
    st, T1 = load_T(tag(40, 2.)+lab); c, q = conv_table(40, 2., False, lab); Tt = apply_conv(T1, c)
    fr = np.array(st['freqs_hz'])
    T = np.zeros((len(fr), da.NMAX+1, 3, 3), complex)
    for n, Tn in Tt.items():
        if n <= da.NMAX: T[:, n] = np.nan_to_num(Tn[:, :3, :3])
    return fr, T


def table_mid():
    """Top-convention table at the mid-bins (bins, NMAX+1, 3, 3), as dsm_assemble.load_table."""
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_tables_queue import apply_conv, conv_table, load_T
    st, T1 = load_T(tag(40, 2.)+LABEL); c, q = conv_table(40, 2., False, LABEL); Tt = apply_conv(T1, c)
    fr = np.array(st['freqs_hz'])
    if not np.allclose(fr, mid_bins(), rtol=0, atol=1e-3): raise RuntimeError('mid table bins differ')
    T = np.zeros((len(fr), da.NMAX+1, 3, 3), complex)
    for n, Tn in Tt.items():
        if n <= da.NMAX: T[:, n] = np.nan_to_num(Tn[:, :3, :3])
    return T


def W_mid(dt, r=.030):
    from traxis import dsm_method as dmm
    p = FITDIR/f'W_{dt:.6e}_{len(mid_bins())}_{mid_bins()[0]:.0f}.npy'
    if p.exists(): return np.load(p)
    pc = dmm.plate_cells(); f = mid_bins(); out = np.zeros((len(f), da.NMAX+1, 3), complex)
    for b, ff in enumerate(f):
        wv = dmm.Waves(pc, ff, dt)
        for n in range(da.NMAX+1):
            for i in range(3): out[b, n, i] = dmm.c_n(n)*wv.W(n, r, i=i)
    FITDIR.mkdir(parents=True, exist_ok=True); np.save(p, out); return out


def k_mid(dt):
    from traxis import dsm_method as dmm
    p = FITDIR/f'k_{dt:.6e}_{len(mid_bins())}_{mid_bins()[0]:.0f}.npy'
    if p.exists(): return np.load(p)
    pc = dmm.plate_cells(); k = np.array([dmm.Waves(pc, f, dt).k.real for f in mid_bins()]); FITDIR.mkdir(parents=True, exist_ok=True); np.save(p, k)
    return k


# ------------------------------------------------------------------------------------------------------------ assembly on any bin set
def assemble_bins(tx, receivers, K, *, T, CW, k, inc, G, sites=('A', 'B')):
    """assemble2 on an arbitrary bin set (inputs given at those bins): P[m] (K+1, nb), Ps."""
    from examples import dsm_interact2 as i2
    from traxis import dsm_walls as dw
    cen = i2.centres(list(sites)); nb = T.shape[0]; keys = list(receivers)+['_self']; nT = i2.nT_of(T)
    P = {m: np.zeros((K+1, nb), complex) for m in keys}
    for s in sites:
        bsc = da.scatter(T, inc[s])
        for m in keys: P[m][0] += da.pairs_split(CW, bsc, G[m][s])
    for b in range(nb):
        n = nT[b]; d = (n+1)*6; Sb = i2.S_bal(k[b], n).reshape(d); Tm = i2.mat_T(T[b], n); Lb = {}
        for r in sites:
            for s in sites:
                if r == s: continue
                g = dw.direct_translation(cen[r], cen[s], k[b], n); Gm = np.zeros((n+1, 2, 3, n+1, 2, 3), complex)
                for i in range(3): Gm[:, :, i, :, :, i] = g[i]
                Lb[(r, s)] = Sb[:, None]*(Tm@Gm.reshape(d, d))/Sb[None, :]
        for p in (0, 1):
            beta = {s: Sb*(np.einsum('nij,nfj->nfi', T[b, :n+1], inc[s][b, p, :n+1])).reshape(d) for s in sites}
            for j in range(1, K+1):
                beta = {s: sum(Lb[(r, s)]@beta[r] for r in sites if r != s) for s in sites}
                for s in sites:
                    bj = (beta[s]/Sb).reshape(n+1, 2, 3)
                    for m in keys:
                        g = G[m][s][b, 0, :n+1]+(G[m][s][b, 1, :n+1] if p == 0 else 0.)
                        P[m][j, b] += np.einsum('ni,nfi,nfi->', CW[b, :n+1], bj, g)
    return dict(P={m: P[m] for m in receivers}, Ps=P['_self'])


def assemble_mid(tx='P1', K=None):
    from examples import dsm_interact2 as i2, dsm_stage6 as s6, dsm_stage6_second_hits as sh
    rx = [m for m in sh.PZT8 if m != tx]; cen = i2.centres(['A', 'B'])
    K = i2.K_rounds(tx, rx, ['A', 'B'], cen, 50e-6) if K is None else K; dt = s6.run(f'healthy_{tx}_map')['dt']; t0 = time.time()
    inc = {s: tx_fit_mid(tx, s, False)['coef'] for s in 'AB'}
    G = {m: {s: site_fit_mid(m, s, True)['coef'] for s in 'AB'} for m in rx}; G['_self'] = {s: tx_fit_mid(tx, s, True)['coef'] for s in 'AB'}
    A = assemble_bins(tx, rx, K, T=table_mid(), CW=W_mid(dt), k=k_mid(dt), inc=inc, G=G)
    suf = '' if _BAND[0] == 'a' else f'_{_BAND[0]}'
    np.savez(f'outputs/dsm/stage6/grid1800_mid{suf}_{tx}.npz', **{f'P_{m}': A['P'][m] for m in rx}, Ps=A['Ps'], K=K, freqs=mid_bins())
    print(f'mid assembly {tx}: K {K}, {time.time()-t0:.0f} s', flush=True); return A


# ------------------------------------------------------------------------------------------------------------ R2 and length
BANDS = {'b1': ((25e3, 200e3), (100e3, 150e3)), 'b2': ((100e3, 320e3), (150e3, 200e3))}


def band_weight(f, lo, hi, edge=.15):
    f = np.asarray(f, float); w = np.zeros_like(f); L = edge*(hi-lo); m = (f >= lo) & (f <= hi); w[m] = 1.
    a = m & (f < lo+L); w[a] = .5*(1-np.cos(np.pi*(f[a]-lo)/L)); b = m & (f > hi-L); w[b] = .5*(1+np.cos(np.pi*(hi-f[b])/L)); return w


def r2(tx='P1'):
    """R2 (registered 9797470, restated 6a58efd / 8a0b78d) with the Codex additions (review after f232021):
      * fold check (raw synthesis per round, before cropping, burst, filter or self-term convolution):
        x900(t) = x1800(t) + x1800(t + 900 us) for identical band weights and identical spectra at the shared bins;
      * the folded second half x1800(t + 900 us) after processing, in 0-400 us (what the 900 us period adds);
      * R1 of the 1800 us reference: every receiver and the self term (t_min of dsm_interact2, self term on ts with the
        tx -> tx limits), with the band weight in place of R (the reference exists only in the band);
      * R2: 900 us vs 1800 us, same band weight, same processing (synthesis -> bursts -> h5b), every receiver;
      * passed only if R2 < 1e-3 everywhere AND the reference passes R1 (<= 1e-3, finite, complete). A failed reference
        is reported as such, not as a disagreement.
    Also reported (estimate, not registered): the content of the 1800 us reference in [1200, 1600] us after processing,
    i.e. what a 1200 us period would fold into the window (assuming no content beyond 1800 us)."""
    from scipy.signal import fftconvolve
    from examples import dsm_causal_band5 as c5, dsm_interact2 as i2, dsm_stage6 as s6, dsm_wrap_remedies as wr
    from traxis import dsm_method as dmm
    P9, Ps9, K, rx = wr.load_spectra(tx); z = np.load(f'outputs/dsm/stage6/grid1800_mid_{tx}.npz')
    if int(z['K']) != K: raise RuntimeError('K differs')
    Pm = {m: z[f'P_{m}'] for m in rx}; Psm = z['Ps']; rh = s6.run(f'healthy_{tx}_map'); dt = rh['dt']; n = len(rh['volt'])
    t = (np.arange(n)+1)*dt; ts = np.arange(n)*dt; fm = mid_bins(); f9 = da.BINS; cen = i2.centres(['A', 'B']); h = c5.h5b(dt)
    sel9 = (f9 >= LO-1e-6) & (f9 <= HI+1e-6); fu = np.r_[f9[sel9], fm]; o = np.argsort(fu); fu = fu[o]; P2 = 2*da.PERIOD
    U = lambda X9, Xm: np.concatenate([np.asarray(X9)[..., sel9], np.asarray(Xm)], -1)[..., o]
    S9 = lambda X, w, tt: dmm.synth(w*X, f9, da.PERIOD, tt, dt)
    SU = lambda X, w, tt: dmm.synth(w*X, fu, P2, tt, dt)
    proc = lambda y, fc: fftconvolve(da.bursts_of(y, dt, [fc])[fc], h)[:len(y)]
    vv = {m: np.asarray(rh['volt'][:, rh['ids'].index(m)], float) for m in rx}
    out = dict(test='R2 + R1 of the 1800 us reference + fold check (registered; Codex additions)', tx=tx, K=K, band_edge=.15, bands={},
               untested='bursts 250, 270, 285, 300 kHz (outside both bands; checked after the full build)')
    ok_all = True
    for bk, ((lo, hi), fcs) in BANDS.items():
        w9 = band_weight(f9, lo, hi); wu = band_weight(fu, lo, hi); res = {}
        # fold check, raw, per round (P7 receiver main part and the self term)
        fold = []
        for j in range(K+1):
            for X9, Xm, tt in ((P9['P7'][j], Pm['P7'][j], t), (Ps9[j], Psm[j], ts)):
                x9 = S9(X9, w9, tt); x18 = SU(U(X9, Xm), wu, tt)+SU(U(X9, Xm), wu, tt+da.PERIOD)
                fold.append(float(np.abs(x9-x18).max()/max(np.abs(x9).max(), 1e-300)))
        # per-round signals on both grids (receivers: main - self convolution; self term on ts)
        sig9 = {m: [] for m in rx+['_self']}; sigU = {m: [] for m in rx+['_self']}; sigF = {m: [] for m in rx+['_self']}
        for j in range(K+1):
            r9 = S9(Ps9[j], w9, ts); rU = SU(U(Ps9[j], Psm[j]), wu, ts); rF = SU(U(Ps9[j], Psm[j]), wu, ts+da.PERIOD)
            sig9['_self'].append(r9); sigU['_self'].append(rU); sigF['_self'].append(rF)
            for m in rx:
                Xu = U(P9[m][j], Pm[m][j])
                sig9[m].append(S9(P9[m][j], w9, t)-fftconvolve(r9, vv[m])[:n])
                sigU[m].append(SU(Xu, wu, t)-fftconvolve(rU, vv[m])[:n])
                sigF[m].append(SU(Xu, wu, t+da.PERIOD)-fftconvolve(rF, vv[m])[:n])
        for m in rx+['_self']:
            tt = ts if m == '_self' else t; W = tt <= 400e-6
            for fc in fcs:
                a = proc(sum(sig9[m]), fc); bU = proc(sum(sigU[m]), fc); bF = proc(sum(sigF[m]), fc); ref = np.linalg.norm(bU[W])
                pre = 0.
                for j in range(K+1):
                    tm = i2.t_min_round(tx, tx if m == '_self' else m, ['A', 'B'], cen, j)-10e-6
                    pre += np.linalg.norm(proc(sigU[m][j], fc)[tt < tm])/ref
                # 1200 us estimate: reference content in [1200, 1600] us (raw, then processed on that segment's own axis)
                y12 = None
                if m != '_self':
                    tl = t+1200e-6; seg = SU(U(P9[m].sum(0), Pm[m].sum(0)), wu, tl)-fftconvolve(SU(U(Ps9.sum(0), Psm.sum(0)), wu, ts+1200e-6), vv[m])[:n]
                    y12 = float(np.linalg.norm(proc(seg, fc)[W])/ref)
                res[f'{m}_{fc/1e3:g}'] = dict(R2=float(np.linalg.norm((a-bU)[W])/ref), R1_ref=float(pre),
                                             fold_900=float(np.linalg.norm(bF[W])/ref), est_1200=y12)
        r2w = max(v['R2'] for v in res.values()); r1w = max(v['R1_ref'] for v in res.values())
        finite = all(np.isfinite([v['R2'], v['R1_ref']]).all() for v in res.values())
        ref_ok = bool(finite and r1w <= 1e-3); agree = bool(finite and r2w < 1e-3)
        out['bands'][bk] = dict(band=(lo, hi), bursts=list(fcs), fold_check_max=max(fold), R2_worst=r2w, R1_ref_worst=r1w,
                                reference_passes_R1=ref_ok, R2_passes=agree, fold_900_worst=max(v['fold_900'] for v in res.values()),
                                est_1200_worst=max(v['est_1200'] for v in res.values() if v['est_1200'] is not None), rows=res)
        ok_all &= ref_ok and agree
        print(bk, f'fold check {max(fold):.1e}; R2 worst {r2w:.2e}; R1(ref) worst {r1w:.2e}; fold900 worst '
              f'{out["bands"][bk]["fold_900_worst"]:.2e}; est1200 worst {out["bands"][bk]["est_1200_worst"]:.2e}', flush=True)
    out['passed'] = bool(ok_all)
    from examples.dsm_interact2 import jdump
    jdump(f'grid1800_R2_{tx}.json', out); return out


def mid_sets():
    """For dsm_rw_assemble.inputs: per band with a built table, dict(f, load(tx, dt) -> per-bin inputs)."""
    from examples.dataset_step2_fdtables import FDIR
    from examples.dataset_step2_tables import tag
    out = []
    for key, b in BANDS_MID.items():
        if not (FDIR/(tag(40, 2.)+b['label'])/'state.json').exists(): continue
        def load(tx, dt, key=key):
            from examples import dsm_stage6_second_hits as sh
            use_band(key); f = mid_bins(); fr, T = table_mid_label(BANDS_MID[key]['label'])
            if len(fr) != len(f) or np.abs(fr-f).max() > 1e-3: raise RuntimeError(f'band {key}: table bins differ')
            rx = [m for m in sh.PZT8 if m != tx]
            return dict(f=f, T=T, CW=W_mid(dt), k=k_mid(dt), inc=tx_fit_mid(tx, 'B', False)['coef'],
                        G={m: site_fit_mid(m, 'B', True)['coef'] for m in rx}, Gs=tx_fit_mid(tx, 'B', True)['coef'])
        use_band(key); out.append(dict(f=mid_bins(), load=lambda tx, dt, _l=load: _restore(_l, tx, dt)))
    use_band('a'); return out


def _restore(fn, *a):
    k = _BAND[0]
    try: return fn(*a)
    finally: use_band(k)


def r_full(tx='P1'):
    """After the full 1800 us build (protocol 'Grid choice'): on the 807-bin grid with the flat R window (no band-edge
    confound), every receiver and the self term, all bursts 100-300 kHz:
      * R1 of the 1800 us result (registered limit <= 1e-3; per-round pre-arrival content, t_min of dsm_interact2 - 10 us);
      * R2: 900 us vs 1800 us, both with R (limit < 1e-3);
      * reported: the folded half (what 900 us adds) and the [1200, 1600] us content (what 1200 us would add)."""
    from scipy.signal import fftconvolve
    from examples import dsm_causal_band5 as c5, dsm_interact2 as i2, dsm_stage6 as s6, dsm_wrap_remedies as wr
    from traxis import dsm_method as dmm
    P9, Ps9, K, rx = wr.load_spectra(tx); P9 = {m: P9[m][:K+1] for m in rx}; Ps9 = Ps9[:K+1]   # rounds 0..K (the file holds extra R4 rounds)
    parts_f = [np.asarray(da.BINS, float)]; parts_P = {m: [P9[m]] for m in rx}; parts_s = [Ps9]
    for suf, key in (('', 'a'), ('_b', 'b')):
        z = np.load(f'outputs/dsm/stage6/grid1800_mid{suf}_{tx}.npz'); use_band(key); fm = mid_bins(); use_band('a')
        if int(z['K']) != K: raise RuntimeError('K differs')
        if 'freqs' in z.files and np.abs(z['freqs']-fm).max() > 1e-3: raise RuntimeError(f'band {key}: stored bins differ')
        parts_f.append(fm); parts_s.append(z['Ps'])
        for m in rx: parts_P[m].append(z[f'P_{m}'])
    fu = np.concatenate(parts_f); o = np.argsort(fu); fu = fu[o]
    if len(fu) != 807 or np.abs(np.diff(fu)-1/(2*da.PERIOD)).max() > 1e-3: raise RuntimeError('full 1800 us grid incomplete')
    PU = {m: np.concatenate(parts_P[m], -1)[..., o] for m in rx}; PsU = np.concatenate(parts_s, -1)[..., o]
    rh = s6.run(f'healthy_{tx}_map'); dt = rh['dt']; n = len(rh['volt']); t = (np.arange(n)+1)*dt; ts = np.arange(n)*dt
    f9 = np.asarray(da.BINS, float); w9 = c5.R_window(f9); wu = c5.R_window(fu); cen = i2.centres(['A', 'B']); h = c5.h5b(dt)
    S9 = lambda X, tt: dmm.synth(w9*X, f9, da.PERIOD, tt, dt); SU = lambda X, tt: dmm.synth(wu*X, fu, 2*da.PERIOD, tt, dt)
    proc = lambda y, fc: fftconvolve(da.bursts_of(y, dt, [fc])[fc], h)[:len(y)]
    vv = {m: np.asarray(rh['volt'][:, rh['ids'].index(m)], float) for m in rx}
    keys = rx+['_self']; sig9 = {m: [] for m in keys}; sigU = {m: [] for m in keys}; sigF = {m: [] for m in keys}; sig12 = {m: 0. for m in rx}
    r12 = SU(PsU.sum(0), ts+1200e-6)
    for j in range(K+1):
        r9 = S9(Ps9[j], ts); rU = SU(PsU[j], ts); rF = SU(PsU[j], ts+da.PERIOD)
        sig9['_self'].append(r9); sigU['_self'].append(rU); sigF['_self'].append(rF)
        for m in rx:
            sig9[m].append(S9(P9[m][j], t)-fftconvolve(r9, vv[m])[:n]); sigU[m].append(SU(PU[m][j], t)-fftconvolve(rU, vv[m])[:n])
            sigF[m].append(SU(PU[m][j], t+da.PERIOD)-fftconvolve(rF, vv[m])[:n])
    for m in rx: sig12[m] = SU(PU[m].sum(0), t+1200e-6)-fftconvolve(r12, vv[m])[:n]
    res = {}
    for m in keys:
        tt = ts if m == '_self' else t; W = tt <= 400e-6
        for fc in c5.BURSTS:
            a = proc(sum(sig9[m]), fc); bU = proc(sum(sigU[m]), fc); bF = proc(sum(sigF[m]), fc); ref = np.linalg.norm(bU[W])
            pre = [float(np.linalg.norm(proc(sigU[m][j], fc)[tt < i2.t_min_round(tx, tx if m == '_self' else m, ['A', 'B'], cen, j)-10e-6])/ref)
                   for j in range(K+1)]
            res[f'{m}_{fc/1e3:g}'] = dict(R1=float(sum(pre)), R1_rounds=pre, R2=float(np.linalg.norm((a-bU)[W])/ref),
                                          fold_900=float(np.linalg.norm(bF[W])/ref),
                                          est_1200=None if m == '_self' else float(np.linalg.norm(proc(sig12[m], fc)[W])/ref))
    fin = all(np.isfinite([v['R1'], v['R2']]).all() for v in res.values())
    r1w = max(v['R1'] for v in res.values()); r2w = max(v['R2'] for v in res.values())
    by = {f'{fc/1e3:g}': dict(R1=max(v['R1'] for k, v in res.items() if k.endswith(f'_{fc/1e3:g}')),
                              R2=max(v['R2'] for k, v in res.items() if k.endswith(f'_{fc/1e3:g}')),
                              fold_900=max(v['fold_900'] for k, v in res.items() if k.endswith(f'_{fc/1e3:g}'))) for fc in c5.BURSTS}
    out = dict(test='R1 (1800 us, flat R) and R2 (900 vs 1800 us, R) on the full grid, all bursts', tx=tx, K=K, bins=len(fu),
               R1_worst=r1w, R2_worst=r2w, R1_passes=bool(fin and r1w <= 1e-3), R2_passes=bool(fin and r2w < 1e-3), by_burst=by, rows=res)
    out['passed'] = out['R1_passes'] and out['R2_passes']
    print(json.dumps(by, indent=0), f'R1 worst {r1w:.2e}, R2 worst {r2w:.2e}, passed {out["passed"]}', flush=True)
    from examples.dsm_interact2 import jdump
    jdump(f'grid1800_full_{tx}.json', out); return out


if __name__ == '__main__':
    if '--band' in sys.argv:
        i = sys.argv.index('--band'); use_band(sys.argv[i+1]); del sys.argv[i:i+2]
    {'table': lambda: build_table(int(sys.argv[2]) if len(sys.argv) > 2 else 8), 'fits': lambda: fits(*sys.argv[2:]),
     'assemble': lambda: assemble_mid(*sys.argv[2:]), 'r2': lambda: r2(*sys.argv[2:]), 'full': lambda: r_full(*sys.argv[2:])}[sys.argv[1]]()
