"""P2: healthy maps on 1 of 4 surface nodes (registration in docs/dsm-stage6-ray-walls-protocol.md, "Dataset preparation").

  python -m examples.dsm_thin_maps sample hold|B   full-fit residual of every patch at the kept points of every shift (temporary)
  python -m examples.dsm_thin_maps solve           thin fits: c_full + pinv(kept points) x residual
  python -m examples.dsm_thin_maps solve2          V2: full ring nodes rebuilt from the kept ones, then L2's own fit
  python -m examples.dsm_thin_maps judge V1|V2     whole method, thin against full
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_fits_fast as ff, dsm_full_method as fm, dsm_holdout4_cmp as hc, dsm_l2_cached as l2, dsm_later_bounces as lb, dsm_plate_run as pr, dsm_rw_walls as rw, dsm_stage6 as s6
from examples.dsm_stage1 import RING_HW, RING_R

OUT = Path('outputs/dsm/thin_maps'); TMP = Path('E:/TRAXIS Project Outputs/tmp-thin-maps'); RES = Path('docs/research-results/dsm/dataset_prep'); LIMIT = 2e-3
GLL = np.array([0., .11747233803526769, .3573842417596774, .6426157582403226, .8825276619647323]); LINES = np.sort(np.r_[GLL, 1+GLL][::2])*2.5      # even node numbers of two elements, mm
SHIFTS = ((0., 0.), (2.5, 0.), (0., 2.5), (2.5, 2.5), (1.55, 1.55), (1.55, 0.), (3.45, 1.55), (.45, 3.45), (4.5, .7)); F = rw.grid_freqs('g1800')


def points(u):
    """Kept nodes of the rings about a defect centre at cell position u (m, relative to the centre)."""
    g = [np.sort(np.concatenate([LINES+5*n for n in range(-9, 9)])-v) for v in u]; x, y = np.meshgrid(*g, indexing='ij'); r = np.hypot(x, y); on = np.zeros(r.shape, bool)
    for q in RING_R: on |= np.abs(r-q*1e3) <= RING_HW*1e3
    return np.c_[x[on], y[on]]/1e3


def _pinv(q):
    from traxis import dsm_method as dmm
    rmax = float(np.load(ff.OUT/'Q.npz')['rmax']); wv = ff.waves(float(F[q])); N = dmm.n_incident_waves(wv, rmax); out = []
    for u in SHIFTS:
        L = []
        for H, Z, keys in ff.basis(wv, points(u), N):
            A = np.concatenate([H, Z]); s = np.linalg.norm(A, axis=0); s[s == 0] = 1.; U, sv, Vh = np.linalg.svd(A/s, full_matrices=False); L.append((((Vh.conj().T/sv)@U.conj().T/s[:, None]).astype(np.complex64), float(sv[0]/sv[-1])))
        out.append(L)
    return out, [np.array([(n, ff.FAM[f], i) for n, f, i in B[2]]) for B in ff.basis(wv, points(SHIFTS[0])[:3], N)]


def fm_json(name, obj):
    RES.mkdir(parents=True, exist_ok=True); (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))


GAP = 1e-3                                                                      # a pattern point farther than this from every recorded node is left out


def near(nodes, u):
    from scipy.spatial import cKDTree
    return cKDTree(nodes).query(points(u))[0] <= GAP


def interp(nodes, pts, skip=False, k=16):
    """Sparse weights pts <- nodes: exact node where the point coincides (unless skip), else local quadratic least squares."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree
    d, j = cKDTree(nodes).query(pts, k=k+1 if skip else k); own = np.zeros(len(pts), bool) if skip else d[:, 0] < 1e-8
    if skip: d, j = d[:, 1:], j[:, 1:]
    W = np.zeros(d.shape); h = d.max(1)*1.05
    for p in range(len(pts)):
        if own[p]: W[p, 0] = 1.; continue
        z = (nodes[j[p]]-pts[p])/h[p]; w = np.exp(-4*(d[p]/h[p])**2); V = np.c_[np.ones(len(z)), z, z[:, 0]**2, z[:, 0]*z[:, 1], z[:, 1]**2]; m = np.linalg.pinv(V*w[:, None])[0]*w
        if np.abs(m).sum() > 12: m = min((np.linalg.pinv(V[:, :c]*w[:, None], rcond=1e-2)[0]*w for c in (6, 3, 1)), key=lambda v: np.abs(v).sum() > 3)       # nearly collinear neighbours
        W[p] = m if d[p, 0] <= GAP else 0.
    return csr_matrix((W.ravel(), (np.repeat(np.arange(len(pts)), k), j.ravel())), (len(pts), len(nodes))), float(own.mean())


def patch(job):
    """Thin fits of one patch at all shifts. job = (run name, group, transform index or None, centre mm, [(charge, c_full file, key)])."""
    from traxis import dsm_method as dmm
    rn, group, j, ctr, items, tag = job; c0 = time.process_time(); run = hc.hrun() if rn == 'hold' else s6.run(f'healthy_{rn}_map')
    y, pts = ff.load_patch(run, group, pr.transform(j)); rel = pts-np.r_[np.asarray(ctr, float)/1e3, 0.]; t, b = ff.pair_nodes(rel); xy = rel[t, :2]; E = ff.spectra_kernel(run, F, s6.T_SPLIT, False, len(y)); rows = ff.parity_rows(y, t, b, len(rel)); del y
    n = len(t); PT = [points(u) for u in SHIFTS]; ex = []; I = []
    for p in PT: a, o = interp(xy, p); I.append(a); ex.append(o)
    ck = np.random.default_rng(1).choice(n, 400, replace=False); Ic, _ = interp(xy, xy[ck], skip=True); Ie = Ic*0; from scipy.sparse import csr_matrix; Ie = csr_matrix((np.ones(400), (np.arange(400), ck)), (400, n)); I2 = I+[Ic, Ie]           # held-out check: interpolated against recorded
    S = ff.Scalar(xy, min(ff.waves(F[0]).k.real)*.98, max(ff.waves(F[-1]).k.real)*1.02); Q = S.Q; IQ = [a@Q for a in I2]; QI = np.concatenate(IQ); at = np.r_[0, np.cumsum([len(x) for x in IQ])]; r = S.r; X = []
    for ch, file, key in items:
        L = []
        for a in I2:
            z = [np.concatenate([(a@v[:, :n].T).T, (a@v[:, n:].T).T], 1).astype(np.float32) for v in (rows[0], rows[2])], [(a@v.T).T.astype(np.float32) for v in (rows[1], rows[3])]
            z = [np.concatenate([z[0][p], z[1][p]], 1) for p in (0, 1)]; z = [ff.to_charge(run, v) for v in z] if ch else z; L.append([(E.real@v+1j*(E.imag@v)).astype(np.complex64) for v in z])
        X.append(L)
    full = [np.load(file)[key] for _, file, key in items]; TMP.mkdir(parents=True, exist_ok=True); off = np.r_[0, np.cumsum([3*len(p) for p in PT])]
    out = [np.lib.format.open_memmap(TMP/f'res_{tag}_{key}.npy', 'w+', np.complex64, (len(F), 2, 2, int(off[-1]))) for _, _, key in items]; num = np.zeros((len(items), len(F))); den = np.zeros_like(num); sig = np.zeros_like(num)
    for q, f in enumerate(F):
        wv = ff.waves(f); N = dmm.n_incident_waves(wv, float(S.rmax)); M = S.matrix(wv, N)
        for p, (A, key) in enumerate(M):
            for e in range(len(items)):
                m = A@full[e][q][:, key[:, 0], key[:, 1], key[:, 2]].T; mx = m.reshape(3, r, 2).transpose(1, 0, 2).reshape(r, 6); mx = np.concatenate([mx.real, mx.imag], 1); g = QI@mx; g = (g[:, :6]+1j*g[:, 6:]).reshape(-1, 3, 2); R = [X[e][a][p][:, q].T-g[at[a]:at[a+1]].transpose(1, 0, 2).reshape(-1, 2) for a in range(len(I2))]
                num[e, q] += (np.abs(R[-2]-R[-1])**2).sum(); den[e, q] += (np.abs(R[-1])**2).sum(); sig[e, q] += (np.abs(X[e][-1][p][:, q])**2).sum()
                out[e][q, p] = np.concatenate(R[:len(SHIFTS)]).T
    B = (F > 7e4) & (F < 3.4e5)
    for o in out: o.flush()
    return dict(patch=f'{rn}:{group}', tag=tag, items=[x[2] for x in items], node_share=ex, residual_rel=[float(np.sqrt(sig_r)) for sig_r in (den[:, B].sum(1)/sig[:, B].sum(1))], heldout_error=[float(np.sqrt(x)) for x in num[:, B].sum(1)/den[:, B].sum(1)], cpu_s=time.process_time()-c0)


def jobs(part):
    J = {}
    if part == 'hold':
        for s in ('S1', 'S2', 'S3'):
            file = str(fm.OUT/('fits_S2.npz' if s == 'S2' else 'fits_S1S3.npz')); c = tuple(hc.SITES[s][0])
            for m in ('P1', 'P3', 'P5', 'P7'): _, j = s6.source_of(m); g = hc.group_at(hc.hrun(), s6.g_inv(j, c)); J[(s, m)] = ('hold', g, j, c, [(ch, file, f'{s}_{m}_{int(ch)}') for ch in ((False, True) if m == 'P1' else (True,))], 'hold')
    else:
        file = 'outputs/dsm/plate_fast/plateB_fits.npz'
        for m in pr.ALL: s, j = s6.source_of(m); g = s6.group_at(s6.run(f'healthy_{s}_map'), s6.g_inv(j, (300, 150))); J[m] = (s, g, j, (300, 150), [(ch, file, f'{m}_{int(ch)}') for ch in ((False, True) if m in ('P1', 'P2') else (True,))], 'B')
    return list(J.values())


def sample(part, workers=2, only=''):
    import multiprocessing as mp
    L = []; t = time.time()
    with mp.get_context('spawn').Pool(int(workers), maxtasksperchild=1) as P:
        for r in P.imap_unordered(patch, [x for x in jobs(part) if not only or f'{x[0]}:{x[1]}' in only.split(',')]): L.append(r); print(json.dumps(r), f'{time.time()-t:.0f} s', flush=True)
    fm_json(f'P2_sample_{part}{"_repair" if only else ""}.json', L)


def residual(n):
    """Memory map of a residual file (its header may hold a numpy integer that np.load refuses)."""
    p = TMP/f'res_{n}.npy'; b = open(p, 'rb').read(10); h = 10+int.from_bytes(b[8:10], 'little'); return np.memmap(p, np.complex64, 'r', h, (len(F), 2, 2, 3*sum(len(points(u)) for u in SHIFTS)))


def all_items(): return [(f'{tag}_{key}', file, key) for part in ('hold', 'B') for *_, items, tag in jobs(part) for _, file, key in items]


_C = {}


def _masked(q, u, p, m):
    """V1 solver of a patch that lacks nodes (cached for the current frequency and shift)."""
    from traxis import dsm_method as dmm
    h = (q, u, m.tobytes())
    if h not in _C:
        if len(_C) > 8: _C.clear()
        wv = ff.waves(float(F[q])); L = []
        for H, Z, _ in ff.basis(wv, points(SHIFTS[u])[m], dmm.n_incident_waves(wv, float(np.load(ff.OUT/'Q.npz')['rmax']))): A = np.concatenate([H, Z]); s = np.linalg.norm(A, axis=0); s[s == 0] = 1.; L.append(np.linalg.pinv(A/s)/s[:, None])
        _C[h] = L
    return _C[h][p]


def _solve(qs):
    its = all_items(); full = {n: np.load(file)[key][qs] for n, file, key in its}; res = {n: residual(n) for n, _, _ in its}; off = np.r_[0, np.cumsum([3*len(points(u)) for u in SHIFTS])]
    out = {n: np.repeat(c[None], len(SHIFTS), 0).copy() for n, c in full.items()}; cond = np.zeros((len(qs), len(SHIFTS), 2)); mk = masks()
    for x, q in enumerate(qs):
        P, keys = _pinv(q); R = {n: np.asarray(v[q]) for n, v in res.items()}
        for u in range(len(SHIFTS)):
            for p in (0, 1):
                k = keys[p]; cond[x, u, p] = P[u][p][1]; Y = np.concatenate([R[n][p][:, off[u]:off[u+1]] for n, _, _ in its]).T; d = (P[u][p][0]@Y).T
                for e, (n, _, _) in enumerate(its): out[n][u, x][:, k[:, 0], k[:, 1], k[:, 2]] += d[2*e:2*e+2] if n not in mk else (_masked(q, u, p, mk[n][u])@Y[np.tile(mk[n][u], 3)][:, 2*e:2*e+2]).T
    return qs, {n: v.astype(np.complex64) for n, v in out.items()}, cond


def solve(workers=3):
    import multiprocessing as mp
    t = time.time(); OUT.mkdir(parents=True, exist_ok=True); B = [np.arange(a, min(a+16, len(F))) for a in range(0, len(F), 16)]; its = all_items(); cond = np.zeros((len(F), len(SHIFTS), 2))
    A = {n: np.zeros((len(SHIFTS), len(F), 2, 65, 2, 3), np.complex64) for n, _, _ in its}
    with mp.get_context('spawn').Pool(workers) as P:
        for i, (qs, o, c) in enumerate(P.imap_unordered(_solve, B)):
            cond[qs] = c
            for n in A: A[n][:, qs] = o[n]
            if i % 10 == 0: print(i, '/', len(B), f'{time.time()-t:.0f} s', flush=True)
    for n, a in A.items(): np.save(OUT/f'thin_{n}.npy', a)
    fm_json('P2_solver.json', dict(pairs=[len(points(u)) for u in SHIFTS], cond_worst=cond.max((0, 2)), cond_worst_100_300kHz=cond[(F > 7e4) & (F < 3.4e5)].max((0, 2)))); print('done', f'{time.time()-t:.0f} s')


def rebuild(kept, full, eps=1e-6):
    """G (full nodes, kept nodes): minimum-norm interpolation of a field with wave numbers up to K."""
    from scipy.spatial.distance import cdist
    from scipy.special import j1
    K = 1.1*max(ff.waves(float(F[-1])).k.real)

    def ker(a, b): z = K*cdist(a, b); return np.where(z > 1e-9, 2*j1(np.maximum(z, 1e-9))/np.maximum(z, 1e-9), 1.)
    from scipy.linalg import cho_factor, cho_solve
    return cho_solve(cho_factor(ker(kept, kept)+eps*np.eye(len(kept))), ker(kept, full)).T


def patch_nodes(job):
    rn, g, j, ctr, *_ = job; run = hc.hrun() if rn == 'hold' else s6.run(f'healthy_{rn}_map'); mn = run['map_nodes']; pts = mn['points'][mn[f'group_{g}']]; T = pr.transform(j)
    if T is not None: pts = np.c_[T[1](pts[:, :2]), pts[:, 2]]
    rel = pts-np.r_[np.asarray(ctr, float)/1e3, 0.]; t, _ = ff.pair_nodes(rel); return rel[t, :2]


def masks():
    """{item: [kept points with a recorded node nearby, per shift]} of the patches that lack nodes."""
    out = {}
    for part in ('hold', 'B'):
        for job in jobs(part):
            m = [near(patch_nodes(job), u) for u in SHIFTS]
            if not all(x.all() for x in m): out.update({f'{job[5]}_{key}': m for _, _, key in job[4]})
    return out


def _gap_rebuild(S, xy, u):
    m = near(xy, u); p = points(u); G = np.zeros((S.r, len(p))); G[:, m] = S.Q.T@rebuild(p[m], xy); return G


def _sets():
    """Per item: Scalar basis of the patch's own nodes and Q^T G of every shift (shared by items of one patch)."""
    out = {}
    for part in ('hold', 'B'):
        for rn, g, j, ctr, items, tag in jobs(part):
            xy = patch_nodes((rn, g, j, ctr)); o = np.lexsort(np.round(xy.T, 8)); xy = xy[o]; h = np.round(xy, 7).tobytes()
            if h not in out: S = ff.Scalar(xy, min(ff.waves(F[0]).k.real)*.98, max(ff.waves(F[-1]).k.real)*1.02); out[h] = [S, [_gap_rebuild(S, xy, u) for u in SHIFTS], []]; S.Q = None
            out[h][2] += [f'{tag}_{key}' for _, _, key in items]
    return list(out.values())


_S = None


def _solve2(qs):
    global _S
    from traxis import dsm_method as dmm
    if _S is None: import pickle; _S = pickle.load(open(OUT/'sets.pkl', 'rb'))
    rmax = float(np.load(ff.OUT/'Q.npz')['rmax']); its = all_items(); full = {n: np.load(file)[key][qs] for n, file, key in its}; off = np.r_[0, np.cumsum([3*len(points(u)) for u in SHIFTS])]; out = {n: np.repeat(c[None], len(SHIFTS), 0).copy() for n, c in full.items()}
    for x, q in enumerate(qs):
        wv = ff.waves(float(F[q])); N0 = dmm.n_incident_waves(wv, max(S.rmax for S, _, _ in _S)); At = [ff.basis(wv, points(u), N0) for u in SHIFTS]
        for S, QG, names in _S:
            M = S.matrix(wv, dmm.n_incident_waves(wv, float(S.rmax))); r = S.r; R = {n: np.asarray(residual(n)[q]) for n in names}
            for p, (A, k) in enumerate(M):
                s = np.linalg.norm(A, axis=0); s[s == 0] = 1.; B = np.linalg.pinv(A/s)/s[:, None]; ix = {(int(a), int(b), int(c)): e for e, (a, b, c) in enumerate(k)}
                for u in range(len(SHIFTS)):
                    H, Z, key = At[u][p]; col = [ix.get((n, ff.FAM[f], i), -1) for n, f, i in key]; use = [e for e, c in enumerate(col) if c >= 0]; At_ = np.concatenate([H, Z])[:, use]; km = k[[col[e] for e in use]]; nt = len(H)//2
                    c = np.concatenate([full[n][x][:, km[:, 0], km[:, 1], km[:, 2]] for n in names]).T; Y = At_@c+np.concatenate([R[n][p][:, off[u]:off[u+1]] for n in names]).T
                    yy = Y.reshape(3, nt, -1).transpose(1, 0, 2).reshape(nt, -1); g = QG[u]@np.concatenate([yy.real, yy.imag], 1); w = yy.shape[1]; z = B@(g[:, :w]+1j*g[:, w:]).reshape(len(g), 3, -1).transpose(1, 0, 2).reshape(3*len(g), -1)     # real product
                    for e, n in enumerate(names): out[n][u, x][:, k[:, 0], k[:, 1], k[:, 2]] = z[:, 2*e:2*e+2].T
    return qs, {n: v.astype(np.complex64) for n, v in out.items()}


def solve2(workers=3):
    import multiprocessing as mp
    import pickle
    t = time.time(); L = _sets(); pickle.dump(L, open(OUT/'sets.pkl', 'wb'), protocol=4); print('node sets', len(L), [len(x[2]) for x in L], f'{time.time()-t:.0f} s', flush=True); B = [np.arange(a, min(a+16, len(F))) for a in range(0, len(F), 16)]
    A = {n: np.zeros((len(SHIFTS), len(F), 2, 65, 2, 3), np.complex64) for n, _, _ in all_items()}
    with mp.get_context('spawn').Pool(workers) as P:
        for i, (qs, o) in enumerate(P.imap_unordered(_solve2, B)):
            for n in A: A[n][:, qs] = o[n]
            if i % 10 == 0: print(i, '/', len(B), f'{time.time()-t:.0f} s', flush=True)
    for n, a in A.items(): np.save(OUT/f'thin2_{n}.npy', a)
    print('done', f'{time.time()-t:.0f} s')


def judge_case(a):
    v, case = a; pre = dict(V1='thin', V2='thin2')[v]; Yb = {}
    sites, tx = fm.CASES[case]; inp = fm.inputs(case); L2 = l2.Method(case, inp=inp); Y0, J0, ok, cs = l2.total(L2); W = L2.W; st = l2.stored(case) if (fm.OUT/f'signals_{case}.npz').exists() else None; r = dict(J=J0, vs_stored_L2=None if st is None else max(l2.rel(Y0, st[0], W).values()), shifts=[])
    z = {}; fkey = (lambda s, m, c: f'{pre}_B_{m}_{int(c)}.npy') if case[0] == 'B' else (lambda s, m, c: f'{pre}_hold_{s}_{m}_{int(c)}.npy')
    for s in sites:
        for m, c in [(tx, False), (tx, True)]+[(m, True) for m in inp['rx']]: z[(s, m, c)] = np.load(OUT/fkey(s, m, c), mmap_mode='r')
    for u in range(len(SHIFTS)):
        M = l2.Method(case, inp=l2.variant(inp, {k: x[u].astype(complex) for k, x in z.items()}), share=L2); Y, J, ok, _ = l2.total(M); d = l2.rel(Y, Y0, W); k = max(d, key=d.get); r['shifts'].append(dict(u=SHIFTS[u], worst=d[k], at=str(k), median=float(np.median(list(d.values()))), J=J)); Yb[u] = Y if case in ('S1', 'S1S3') else None
        print(case, SHIFTS[u], f'worst {d[k]:.2e} at {k} median {r["shifts"][-1]["median"]:.2e} J {J}', flush=True)
    print(case, 'cached walls vs stored L2', r['vs_stored_L2'], flush=True); return case, r, Y0, Yb, W


def judge(v='V1', workers=3):
    import multiprocessing as mp
    res = {}; Yb = {}; ref = {}; Ws = {}
    with mp.get_context('spawn').Pool(int(workers), maxtasksperchild=1) as P:
        for case, r, Y0, Y, W1 in P.imap_unordered(judge_case, [(v, c) for c in ('S1S3', 'S1', 'S2', 'B_P1', 'B_P2')]): res[case] = r; ref[case] = Y0; Ws[case] = W1; Yb.update({(case, u): y for u, y in Y.items()})
    W = Ws['S1']
    D0 = lb.diff(ref['S1S3'], ref['S1']); r = res['(d)-(b)'] = dict(shifts=[])
    for u in range(len(SHIFTS)): d = l2.rel(lb.diff(Yb[('S1S3', u)], Yb[('S1', u)]), D0, W); k = max(d, key=d.get); r['shifts'].append(dict(u=SHIFTS[u], worst=d[k], at=str(k), median=float(np.median(list(d.values()))))); print('(d)-(b)', SHIFTS[u], f'worst {d[k]:.2e} at {k}', flush=True)
    w = {c: max(x['worst'] for x in v['shifts']) for c, v in res.items()}; res['worst_by_case'] = w; res['limit'] = LIMIT; res['passed'] = bool(max(w.values()) < LIMIT); fm_json(f'P2_thin_maps_{v}.json', res); print(json.dumps(w), 'PASSED' if res['passed'] else 'FAILED')


if __name__ == '__main__': dict(sample=sample, solve=solve, solve2=solve2, judge=judge)[sys.argv[1]](*sys.argv[2:])
