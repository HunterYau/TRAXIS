"""1800 us reference grid for the full-window check R2 (docs/dsm-stage6-ray-walls-protocol.md, user approval 2026-12-21):
recess-table D40_d2 at the 1800 us mid-bins in 25-320 kHz (label _mid1800), and P1 map fits at those bins (never written to the
900 us fit cache: the fit cache tag does not carry the bins). NEW module."""
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da

LO, HI = 25e3, 320e3; LABEL = '_mid1800'
FITDIR = Path('outputs/dsm/fits_mid1800')


def mid_bins():
    k = np.arange(1, 2*500, 2); f = k/1800e-6; return f[(f >= LO) & (f <= HI)]


def build_table(workers=8):
    from examples.dataset_step2_tables_queue import shape_task
    t0 = time.time(); r = shape_task(40, 2., workers, orders=list(range(35)), label=LABEL, freqs=mid_bins())
    print('table done', r, f'{time.time()-t0:.0f} s', flush=True)


# ------------------------------------------------------------------------------------------------------------ inputs at the mid-bins
def _save_fit(name, o):
    FITDIR.mkdir(parents=True, exist_ok=True); np.savez(FITDIR/f'{name}.npz', **o)


def _load_fit(name):
    p = FITDIR/f'{name}.npz'
    if p.exists(): z = np.load(p); return {k: z[k] for k in z.files}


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
    p = FITDIR/f'W_{dt:.6e}.npy'
    if p.exists(): return np.load(p)
    pc = dmm.plate_cells(); f = mid_bins(); out = np.zeros((len(f), da.NMAX+1, 3), complex)
    for b, ff in enumerate(f):
        wv = dmm.Waves(pc, ff, dt)
        for n in range(da.NMAX+1):
            for i in range(3): out[b, n, i] = dmm.c_n(n)*wv.W(n, r, i=i)
    FITDIR.mkdir(parents=True, exist_ok=True); np.save(p, out); return out


def k_mid(dt):
    from traxis import dsm_method as dmm
    p = FITDIR/f'k_{dt:.6e}.npy'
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
    np.savez(f'outputs/dsm/stage6/grid1800_mid_{tx}.npz', **{f'P_{m}': A['P'][m] for m in rx}, Ps=A['Ps'], K=K)
    print(f'mid assembly {tx}: K {K}, {time.time()-t0:.0f} s', flush=True); return A


if __name__ == '__main__':
    {'table': lambda: build_table(int(sys.argv[2]) if len(sys.argv) > 2 else 8), 'fits': lambda: fits(*sys.argv[2:]),
     'assemble': lambda: assemble_mid(*sys.argv[2:])}[sys.argv[1]]()
