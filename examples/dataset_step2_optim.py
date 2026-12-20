"""Scattering-table optimization study (docs/dataset-step2-optimization-protocol.md): verification commands.

  python -m examples.dataset_step2_optim v1 [D d level]      # O1 V1: healthy local vs nominal outside the refined region
  python -m examples.dataset_step2_optim v2 [D d level ref_level_kind]   # O1 V2: local far field vs converged reference
"""
import json
import os
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

from examples import dataset_step2_fillet as fl
from traxis import axisym_fd as fd

RES = fl.DOCS/'optim'; OUT = fl.OUT/'optim'
V1_ORDERS = (0, 1, 2, 5, 10, 15, 20, 27)
V1_QUICK = (15,)


def differing_region(nom_mesh, loc_mesh):
    """r-interval where the two meshes differ: span of the nodes without an exact counterpart (either way), widened to the enclosing nominal columns."""
    Pn, Pl = nom_mesh.points, loc_mesh.points
    used = np.zeros(len(Pl), bool); used[np.asarray(loc_mesh.elements)[np.asarray(loc_mesh.active)].ravel()] = True; act = Pl[used]
    dn = cKDTree(act).query(Pn)[0] > 1e-9; dl = cKDTree(Pn).query(act)[0] > 1e-9
    r = np.r_[Pn[dn, 0], act[dl, 0]]; re = np.asarray(nom_mesh.r_edges)
    return float(re[re <= r.min()+1e-12].max()), float(re[re >= r.max()-1e-12].min())


def v1(D=30, d=1.5, level=1, W=4, Tn=3, kind='local'):
    """Healthy fields of the local mesh vs the nominal sharp mesh at every node outside the region where the meshes differ."""
    RES.mkdir(parents=True, exist_ok=True); t0 = time.perf_counter()
    loc = fl.StudyShape(kind, D, d, level); nom = fl.StudyShape('sharp', D, d, 1)
    lo, hi = differing_region(nom.mesh, loc.mesh)
    P = nom.mesh.points; out_nodes = np.flatnonzero((P[:, 0] < lo-1e-9) | (P[:, 0] > hi+1e-9))
    tree = cKDTree(loc.mesh.points); dist, li = tree.query(P[out_nodes])
    if dist.max() > 1e-9: raise ArithmeticError('nominal node outside the refined region has no local counterpart')
    g_nom = (3*out_nodes[:, None]+np.arange(3)).ravel(); g_loc = (3*li[:, None]+np.arange(3)).ravel()
    pool = fd.Pool(W, 'pardiso', Tn); cl = fl.clamp_radii(D, d, list(V1_ORDERS)); om = 2*np.pi*fl.FREQS_C; rows = {}; worst = 0.
    try:
        for n in V1_ORDERS:
            Fl, Fn = loc.load(n), nom.load(n)
            (xl, ml), (xn, mn) = pool.map_jobs([(loc.spec, n, False, cl[n], fl.DT_FIX, om, Fl, g_loc), (nom.spec, n, False, cl[n], fl.DT_FIX, om, Fn, g_nom)])
            ncol = Fl.shape[1]; used = [c for c in range(ncol) if np.abs(Fn[:, c]).max() > 0]
            den = np.abs(xn).max(axis=1)                                           # (nf, ncol)
            rel = np.abs(xl-xn).max(axis=1)/np.where(den > 0, den, np.inf)         # (nf, ncol)
            rel = rel[:, used]; rows[n] = dict(max=float(rel.max()), per_freq=rel.max(axis=1).tolist(), per_column=rel.max(axis=0).tolist(),
                                              wall_local_s=sum(m_['wall_s'] for m_ in ml), wall_nominal_s=sum(m_['wall_s'] for m_ in mn), residual=max(m_['residual'] for m_ in ml+mn))
            worst = max(worst, rows[n]['max']); print(f'  n={n}: max rel {rows[n]["max"]:.2e} (local {rows[n]["wall_local_s"]:.1f} s, nominal {rows[n]["wall_nominal_s"]:.1f} s CPU-wall sum)', flush=True)
    finally:
        pool.close()
    out = dict(shape=f'{D:g} x {d:g}', kind=kind, level=level, mesh_info={k: v for k, v in loc.mesh.info.items() if 'jacobian' not in k}, differing_region_mm=[lo*1e3, hi*1e3], compared_nodes=int(len(out_nodes)), orders=list(V1_ORDERS),
               limit=1e-6, worst=worst, passed=worst <= 1e-6, rows=rows, run_s=time.perf_counter()-t0,
               metric='max over compared nodes and components |u_local - u_nominal| / max |u_nominal|, per order, frequency and load column')
    fl.jdump(RES/f'v1_{kind}_D{D:g}_d{d:g}_L{level}.json', out); print(f'V1 {D:g} x {d:g} {kind} L{level}: worst {worst:.2e} -> {"PASS" if out["passed"] else "FAIL"}', flush=True)
    return out


def v2(D=30, d=1.5, level=1, kind='local', ref_kind='fillet'):
    """Local-mesh far-field T and receivers vs the converged reference L-infinity of check 1 (judged mask of check 1)."""
    RES.mkdir(parents=True, exist_ok=True)
    T, S = fl.collect(kind, D, d, level)
    out = dict(shape=f'{D:g} x {d:g}', kind=kind, level=level, limit=fl.LIMIT)
    for key, X in (('a_far_field', T), ('b_receivers', S)):
        z = np.load(fl.FDIR/f'{ref_kind}_D{D:g}_d{d:g}_{key}_Linf.npz'); Li, m = z['Linf'], z['mask']
        e = np.abs(X-Li)/np.abs(Li); ax_ = 1 if key == 'a_far_field' else 0
        A = np.abs(Li); fm = np.moveaxis(np.where(m, A, 0), ax_, 0).reshape(len(fl.FREQS_C), -1).max(1)
        fm = np.expand_dims(fm, [i for i in range(A.ndim) if i != ax_])
        out[key] = dict(judged=int(m.sum()), worst=float(e[m].max()), median=float(np.median(e[m])),
                        per_freq=[float(np.nanmax(np.moveaxis(np.where(m, e, np.nan), ax_, 0)[i])) for i in range(len(fl.FREQS_C))],
                        worst_rel_freq_max=float((np.abs(X-Li)/fm)[m].max()))
        print(f'V2 {D:g} x {d:g} {kind} L{level} {key}: worst {100*out[key]["worst"]:.4f} %, median {100*out[key]["median"]:.5f} % ({out[key]["judged"]} judged)', flush=True)
    glob = [json.loads(str(np.load(f)['stats']))['wall_s'] for f in sorted((fl.FDIR/fl.tag('fillet', D, d, level)).glob('n*.npz')) if 'tmp' not in f.name]
    loc = [json.loads(str(np.load(f)['stats']))['wall_s'] for f in sorted((fl.FDIR/fl.tag(kind, D, d, level)).glob('n*.npz')) if 'tmp' not in f.name]
    out['passed'] = out['a_far_field']['worst'] <= fl.LIMIT
    out['speed'] = dict(global_s_per_order=float(np.mean(glob)) if glob else None, local_s_per_order=float(np.mean(loc)),
                        speedup=float(np.mean(glob)/np.mean(loc)) if glob else None, note='10 study frequencies, 4 workers x 3 threads, both fields')
    fl.jdump(RES/f'v2_{kind}_D{D:g}_d{d:g}_L{level}.json', out)
    print(f'V2 {D:g} x {d:g} {kind} L{level}: {"PASS" if out["passed"] else "FAIL"}; {out["speed"]}', flush=True); return out


O2_REF = dict(W=6, Tn=2, ip='', interleave=0)
O2_KIND = ('local_z750_750_w187.5', 2, 30, 1.5)


def o2(W, Tn, ip='', interleave=0, n=8, suffix=''):
    """One 404-bin order (both fields) on the O1 local L2 30 x 1.5 mesh with layout W x Tn, PARDISO iparm override `ip`
    ('k=v,...'), and optionally interleaved frequency chunks; T1/T2/receivers compared with the reference configuration."""
    kind, level, D, d = O2_KIND
    os.environ['TRAXIS_PARDISO_IPARM'] = ip; fl._pardiso_iparm_override()
    nb = len(fl.BINS); c = max(1, W//2); perm = np.concatenate([np.arange(j, nb, c) for j in range(c)]) if interleave else np.arange(nb)
    label = f'_o2_{W}x{Tn}' + (f'_ip{ip.replace("=", "-").replace(",", "_")}' if ip else '') + ('_il' if interleave else '') + suffix
    pool = fd.Pool(W, 'pardiso', Tn); sh = fl.StudyShape(kind, D, d, level, pool, freqs=fl.BINS[perm], label=label)
    cl = fl.clamp_radii(D, d, [n]); p = sh.fdir/f'n{n}.npz'; fresh = not p.exists(); t0 = time.perf_counter()
    try:
        sh.run_order(n, cl[n])
    finally:
        pool.close()
    wall = time.perf_counter()-t0; z = np.load(p); st = json.loads(str(z['stats'])); inv = np.argsort(perm)
    ref = np.load(fl.FDIR/(fl.tag(kind, D, d, level)+'_cost404')/f'n{n}.npz'); diff = {}
    for k in ('T1', 'T2', 'rec_h', 'rec_d'):
        a, b = z[k][inv], ref[k]
        if (np.isnan(a) != np.isnan(b)).any(): diff[k] = float('inf'); continue
        a, b = np.nan_to_num(a), np.nan_to_num(b); den = np.abs(b).reshape(nb, -1).max(1); dd = np.abs(a-b).reshape(nb, -1).max(1)
        per = dd/np.where(den > 0, den, np.inf); hi = fl.BINS >= 50e3
        diff[k] = float(per.max()); diff[k+'_ge50kHz'] = float(per[hi].max()); diff[k+'_vs_table_max'] = float(dd.max()/den.max())
    out = dict(kind=kind, level=level, shape=f'{D:g} x {d:g}', order=n, bins=nb, workers=W, threads=Tn, iparm=ip, interleave=bool(interleave),
               order_wall_s=wall if fresh else st['wall_s'], solve_cpu_s=st['cpu_s'], peak_worker_rss=st['peak_worker_rss'], max_rel_diff_vs_ref=diff,
               reference='6 x 2, default iparm, contiguous chunks (fillet cost run)')
    RES.mkdir(parents=True, exist_ok=True); fl.jdump(RES/f'o2{label}.json', out)
    print(f'O2 {W}x{Tn} ip={ip or "-"} il={interleave}: {out["order_wall_s"]:.1f} s, RSS {st["peak_worker_rss"]/1e9:.2f} GB, max diff vs ref '
          + ' '.join(f'{k} {v:.1e}' for k, v in diff.items() if k.startswith('T')), flush=True)
    return out


O3_KIND = ('local_z750_750_w187.5', 2, 30, 1.5)


def dense(n0, n1, W=12, Tn=1):
    """O3 direct data: 404-bin orders n0..n1 (both fields) on the O1 local L2 30 x 1.5 mesh."""
    kind, level, D, d = O3_KIND
    pool = fd.Pool(W, 'pardiso', Tn); sh = fl.StudyShape(kind, D, d, level, pool, freqs=fl.BINS, label='_dense404'); cl = fl.clamp_radii(D, d, list(range(n0, n1+1)))
    try:
        for n in range(n0, n1+1): sh.run_order(n, cl[n])
    finally:
        pool.close()


def conv_factors(freqs, D=30, d=1.5, level=2, kind='local_z750_750_w187.5'):
    """Top-surface convention factors c (nf, 5) at arbitrary frequencies (as fl.mode_conv) and, per mode, the smallest
    |u_top| / max|u| over the frequencies (a near-zero value would make the convention flip)."""
    from examples.dataset_step2_fdtables import LAB
    from traxis import axisym_waves as aw
    m = fl.study_mesh(kind, D, d, level); cells = {k: aw.cell(5, fl.H, m.z_edges, m.lam, m.mu, m.rho, k) for k in ('lamb', 'sh')}
    c = np.full((len(freqs), 5), np.nan+0j); q = np.full((len(freqs), 5), np.nan)
    for i, f in enumerate(freqs):
        ms = aw.ModeSet(cells, fl.H, float(f), fl.DT_FIX)
        for j, lab in enumerate(ms.labels):
            if lab in LAB:
                comp = 0 if ms.kind[j] == 'lamb' else 1; u = ms.prof[j][-1, comp]; c[i, LAB.index(lab)] = u/abs(u)
                q[i, LAB.index(lab)] = abs(u)/np.abs(ms.prof[j][:, comp]).max()
    return c, q


def _apply_conv(T, c):
    c = np.where(np.isfinite(c), c, 1.); return T*c[..., :, None]/c[..., None, :]


def _runs(ok):
    """Contiguous True runs of a boolean vector -> list of index arrays."""
    idx = np.flatnonzero(ok); 
    if not len(idx): return []
    cut = np.flatnonzero(np.diff(idx) > 1)+1; return np.split(idx, cut)


def interp_freq(fc, Tc, fq, scheme):
    """Interpolate complex series Tc (len fc) at fq within each contiguous finite run of fc; NaN outside runs."""
    from scipy.interpolate import AAA, CubicSpline
    out = np.full(len(fq), np.nan+0j); x = fc/1e6; xq = fq/1e6
    for r in _runs(np.isfinite(Tc)):
        if len(r) < 4: continue
        sel = (xq >= x[r[0]]-1e-15) & (xq <= x[r[-1]]+1e-15)
        if not sel.any(): continue
        if scheme == 'cubic':
            out[sel] = CubicSpline(x[r], Tc[r].real)(xq[sel])+1j*CubicSpline(x[r], Tc[r].imag)(xq[sel])
        else:
            out[sel] = AAA(x[r], Tc[r], rtol=1e-13)(xq[sel])
    return out


def load_dense():
    kind, level, D, d = O3_KIND; fdir = fl.FDIR/(fl.tag(kind, D, d, level)+'_dense404')
    T = np.array([np.load(fdir/f'n{n}.npz')['T1'] for n in range(fl.n_max(D)+1)])      # (orders, 404, 5, 5)
    return T


def judged_mask(T):
    """(orders, nf, 5, 5): entries >= 1e-3 of the largest finite |entry| at the same frequency over ALL orders (the check-1
    rule, fl.judged with the frequency axis 1). Addendum 4: replaces the per-order floor of addendum 3."""
    return fl.judged(T, 1)


def o3f():
    """Frequency interpolation from every m-th bin, validated at the held-out bins (direct solves)."""
    RES.mkdir(parents=True, exist_ok=True); f = fl.BINS; nb = len(f)
    c, q = conv_factors(f); T = _apply_conv(load_dense(), c[None]); J = judged_mask(T)
    from examples.dataset_step2_fdtables import LAB
    out = dict(convention_min_utop_over_umax={lab: float(np.nanmin(q[:, i])) for i, lab in enumerate(LAB)}, schemes={})
    # resonance / minimum tags along frequency per (order, i, j)
    A = np.abs(T); fin = np.isfinite(A); An = np.where(fin, A, np.nan)
    res_tag = np.zeros(T.shape, bool); min_tag = np.zeros(T.shape, bool)
    res_tag[:, 1:-1] = (An[:, 1:-1] > An[:, :-2]) & (An[:, 1:-1] > An[:, 2:]); min_tag[:, 1:-1] = (An[:, 1:-1] < An[:, :-2]) & (An[:, 1:-1] < An[:, 2:])
    for m in (2, 3, 4):
        coarse = np.unique(np.r_[np.arange(0, nb, m), nb-1]); held = np.setdiff1d(np.arange(nb), coarse)
        for scheme in ('cubic', 'aaa'):
            E = np.full((T.shape[0], len(held), 5, 5), np.nan)
            for n in range(T.shape[0]):
                for i in range(5):
                    for j in range(5):
                        y = interp_freq(f[coarse], T[n, coarse, i, j], f[held], scheme)
                        E[n, :, i, j] = np.abs(y-T[n, held, i, j])/np.abs(T[n, held, i, j])
            Jh = J[:, held]; notint = Jh & ~np.isfinite(E); ok = Jh & np.isfinite(E); Ev = np.where(ok, E, 0.)
            hi = (f[held] >= 50e3)[None, :, None, None]; rt = res_tag[:, held] & ok; mt = min_tag[:, held] & ok
            w = np.unravel_index(np.argmax(Ev), Ev.shape)
            row = dict(coarse_bins=len(coarse), held_out_bins=len(held), judged=int(ok.sum()), not_interpolable=int(notint.sum()),
                       worst_all=float(Ev.max()), worst_ge50kHz=float(np.where(hi, Ev, 0).max()), n_over_limit_all=int((Ev > fl.LIMIT).sum()),
                       n_over_limit_ge50kHz=int((np.where(hi, Ev, 0) > fl.LIMIT).sum()),
                       worst_at=dict(order=int(w[0]), f_hz=float(f[held][w[1]]), entry=[LAB[w[2]], LAB[w[3]]], rel_to_bin_max=float(np.abs(T[w[0], held[w[1]], w[2], w[3]])/np.nanmax(A[w[0], held[w[1]]]))),
                       worst_at_resonances=float(np.where(rt, Ev, 0).max()), worst_at_minima=float(np.where(mt, Ev, 0).max()),
                       worst_at_resonances_ge50kHz=float(np.where(rt & hi, Ev, 0).max()), worst_at_minima_ge50kHz=float(np.where(mt & hi, Ev, 0).max()),
                       median=float(np.median(Ev[ok])))
            row['passed_all_bins'] = row['worst_all'] <= fl.LIMIT and row['not_interpolable'] == 0
            out['schemes'][f'{scheme}_m{m}'] = row
            print(f'O3-F {scheme} m={m}: worst {100*row["worst_all"]:.3g} % (>= 50 kHz {100*row["worst_ge50kHz"]:.3g} %), over limit {row["n_over_limit_all"]} '
                  f'({row["n_over_limit_ge50kHz"]} >= 50 kHz), not interpolable {row["not_interpolable"]}, resonances {100*row["worst_at_resonances_ge50kHz"]:.3g} %, '
                  f'minima {100*row["worst_at_minima_ge50kHz"]:.3g} % (>= 50 kHz), worst at {row["worst_at"]}', flush=True)
    fl.jdump(RES/'o3_freq_heldout_bins.json', out); return out


def offgrid_points(k=12):
    """The k sharpest features (>= 50 kHz, judged entries): (order, bin) pairs with the largest |second difference| / |T|,
    distinct (order, bin); the off-grid frequency is the midpoint towards the neighbour with the larger |dT|."""
    f = fl.BINS; c, _ = conv_factors(f); T = _apply_conv(load_dense(), c[None]); J = fl.judged(T, 1)
    S = np.zeros(T.shape); S[:, 1:-1] = np.abs(T[:, :-2]-2*T[:, 1:-1]+T[:, 2:])/np.abs(T[:, 1:-1])
    S = np.where(J & np.isfinite(S) & np.roll(J, 1, axis=1) & np.roll(J, -1, axis=1) & (f >= 50e3)[None, :, None, None], S, 0.)
    best = S.max(axis=(2, 3)); pts = []
    for flat in np.argsort(best.ravel())[::-1]:
        n, b = np.unravel_index(flat, best.shape)
        if best[n, b] == 0 or any(p[0] == n and abs(p[1]-b) <= 1 for p in pts): continue
        i, j = np.unravel_index(np.argmax(S[n, b]), (5, 5))
        side = 1 if abs(T[n, b+1, i, j]-T[n, b, i, j]) >= abs(T[n, b-1, i, j]-T[n, b, i, j]) else -1
        pts.append((int(n), int(b), int(side), float((f[b]+f[b+side])/2), float(best[n, b])))
        if len(pts) == k: break
    return pts


def offgrid_run(W=12, Tn=1):
    kind, level, D, d = O3_KIND; pts = offgrid_points(); byn = {}
    for n, b, side, fq, sh_ in pts: byn.setdefault(n, []).append(fq)
    pool = fd.Pool(W, 'pardiso', Tn); cl = fl.clamp_radii(D, d, sorted(byn))
    try:
        for n, fs in sorted(byn.items()):
            sh = fl.StudyShape(kind, D, d, level, pool, freqs=np.array(sorted(fs)), label=f'_offgrid{n}'); sh.run_order(n, cl[n])
    finally:
        pool.close()
    fl.jdump(RES/'o3_offgrid_points.json', dict(points=[dict(order=p[0], bin=p[1], side=p[2], f_hz=p[3], sharpness=p[4]) for p in pts]))
    return pts


def o3f_offgrid(offsets=(0,)):
    """Interpolants from the coarse bins evaluated at the off-grid direct solves (and, with offsets, coarse grids shifted
    by o bins; the held-out-bin test is repeated for each offset)."""
    kind, level, D, d = O3_KIND; f = fl.BINS; nb = len(f); c, _ = conv_factors(f); T = _apply_conv(load_dense(), c[None]); J = fl.judged(T, 1)
    tmax = np.nanmax(np.where(np.isfinite(T), np.abs(T), np.nan), axis=(0, 2, 3)); pts = offgrid_points(); out = {}
    for m in (2, 3, 4, 5, 6):
        for o in offsets:
            if o >= m: continue
            coarse = np.unique(np.r_[0, np.arange(o, nb, m), nb-1]); held = np.setdiff1d(np.arange(nb), coarse)
            for scheme in ('cubic', 'aaa'):
                worst = dict(offgrid=0., offgrid_ge50=0., heldout_ge50=0., heldout_all=0.); where = None
                for n, b, side, fq, _ in pts:
                    z = np.load(fl.FDIR/(fl.tag(kind, D, d, level)+f'_offgrid{n}')/f'n{n}.npz'); k = int(np.argmin(abs(z['freqs']-fq)))
                    cq, _ = conv_factors([fq]); Tq = _apply_conv(z['T1'][k][None], cq)[0]; floor = 1e-3*min(tmax[b], tmax[b+side])
                    for i in range(5):
                        for j in range(5):
                            if not (np.isfinite(Tq[i, j]) and abs(Tq[i, j]) >= floor): continue
                            y = interp_freq(f[coarse], T[n, coarse, i, j], np.array([fq]), scheme)[0]
                            e = abs(y-Tq[i, j])/abs(Tq[i, j]) if np.isfinite(y) else np.inf
                            if e > worst['offgrid']: worst['offgrid'] = e; where = dict(order=n, f_hz=fq, entry=[i, j])
                if o != 0 or m > 4:      # held-out bins for the additional grids
                    Jh = J[:, held]; E = np.zeros(Jh.shape)
                    for n in range(T.shape[0]):
                        for i in range(5):
                            for j in range(5):
                                if not Jh[n, :, i, j].any(): continue
                                y = interp_freq(f[coarse], T[n, coarse, i, j], f[held], scheme); e = np.abs(y-T[n, held, i, j])/np.abs(T[n, held, i, j])
                                E[n, :, i, j] = np.where(Jh[n, :, i, j], np.where(np.isfinite(e), e, np.inf), 0.)
                    worst['heldout_all'] = float(E.max()); worst['heldout_ge50'] = float(E[:, f[held] >= 50e3].max())
                key = f'{scheme}_m{m}_o{o}'; out[key] = dict(worst, offgrid_where=where)
                print(f'O3-F {key}: off-grid worst {100*worst["offgrid"]:.3g} % at {where}' + (f'; held-out bins worst {100*worst["heldout_all"]:.3g} % (>= 50 kHz {100*worst["heldout_ge50"]:.3g} %)' if (o != 0 or m > 4) else ''), flush=True)
    fl.jdump(RES/'o3_freq_offgrid.json', dict(points=pts, results=out)); return out


RHO_SET = (0.125e-3, 0.1875e-3, 0.25e-3, 0.3125e-3, 0.375e-3)
TAPER = 0.6e-3            # fixed-grid redistribution taper (m); must stay inside the fine-layer zone


def local_fixed_mesh(rho):
    """O3-R: the O3 local mesh built at the anchor radius RHO_F, with the corner-zone nodes redistributed along the wall and
    the floor to the radius rho (as benchmark fixed_grid_mesh, on the zone's fine edges), then mapped by fillet_map. The
    undeformed grid (healthy problem) is identical for every rho."""
    from examples.dataset_step2_localmesh import local_edges, parse_kind
    kind, level, D, d = O3_KIND; anchor = fl.RHO_F
    if not .5*anchor-1e-15 <= rho <= 1.5*anchor+1e-15: raise ValueError('fixed grid supports 0.125-0.375 mm')
    m = fl.study_mesh(kind, D, d, level); pk = parse_kind(kind)
    g = local_edges(D, d, anchor, level, fl.T_PLATE, pk.get('trans_width'), pk.get('zone')); R, dd = g['R'], g['dd']
    mapped = m.points.copy()
    for axis, corner, edges in ((0, R, g['re']), (1, dd, g['z_lo'])):
        shoulder = edges[edges < corner-anchor-1e-12][-1]; knots = [shoulder, corner-anchor, corner]; values = [shoulder, corner-rho, corner]
        if values[1] <= shoulder: raise ValueError('radius overlaps the fixed transition')
        orig = m.points[:, axis]; inside = (orig >= shoulder) & (orig <= corner)
        tr = abs(m.points[inside, 1-axis]-(dd if axis == 0 else R)); tp = np.minimum(tr/TAPER, 1); w = (1-tp)**3*(1+3*tp)
        mapped[inside, axis] += w*(np.interp(orig[inside], knots, values)-orig[inside])
    m.points_def = fl.fillet_map(mapped, R, dd, rho); mv = np.linalg.norm(m.points_def-m.points, axis=1) > 0
    m.moved_el = mv[m.elements].any(axis=1) & ~m.recess_el & m.active
    if (m.moved_el & ~np.r_[np.zeros(m.n_base, bool), np.ones(len(m.elements)-m.n_base, bool)]).any(): raise ArithmeticError('fixed-grid map reaches a base element')
    zr = m.info['zone_r_mm']; far = mv & ((m.points[:, 0] < zr[0]*1e-3+1e-12) | (m.points[:, 0] > zr[1]*1e-3-1e-12))
    if far.any(): raise ArithmeticError('fixed-grid map moves nodes on the zone boundary')
    m._cache = {k: v for k, v in m._cache.items() if k is False}    # the defect operator depends on rho
    m.info = dict(m.info, rho_m=rho, fixed_grid_anchor_m=anchor, taper_m=TAPER); return m


def o3r_run(W=12, Tn=1):
    """Fixed-grid radius family: per order ONE healthy solve (shared; identical operator) + one defect solve per radius."""
    kind, level, D, d = O3_KIND; spec = lambda r: ('examples.dataset_step2_optim:local_fixed_mesh', (float(r),))
    pool = fd.Pool(W, 'pardiso', Tn); sh = fl.StudyShape(kind, D, d, level, pool, label='_fixedgrid', mesh=local_fixed_mesh(fl.RHO_F))
    nf = len(sh.gfit); om = 2*np.pi*sh.freqs; N = fl.n_max(D); cl = fl.clamp_radii(D, d, list(range(N+1))); t0 = time.perf_counter(); check = None
    try:
        for n in range(N+1):
            p = sh.fdir/f'radii_n{n}.npz'
            if p.exists(): continue
            F = sh.load(n); jobs = [(spec(fl.RHO_F), n, False, cl[n], sh.dt, om, F, sh.gather)]+[(spec(r), n, True, cl[n], sh.dt, om, F, sh.gather) for r in RHO_SET]
            if n == 5: jobs.append((spec(RHO_SET[0]), n, False, cl[n], sh.dt, om, F, sh.gather))     # healthy-reuse check
            t = time.perf_counter(); res = pool.map_jobs(jobs); Xh = res[0][0][:, :nf, :6]
            if n == 5: check = bool(np.array_equal(res[0][0], res[-1][0]))
            T1 = np.array([sh.split_fd(n, {'healthy': Xh, 'defect': res[k+1][0][:, :nf, :6]}, sh.dt)['T1'] for k in range(len(RHO_SET))])
            fd.atomic_savez(p, T1=T1, radii=np.array(RHO_SET), wall_s=time.perf_counter()-t, residual=max(m['residual'] for _, ms in res for m in ms))
            print(f'  radii n={n}: {time.perf_counter()-t:.1f} s', flush=True)
    finally:
        pool.close()
    fl.jdump(RES/'o3_radius_run.json', dict(run_s=time.perf_counter()-t0, healthy_reuse_bit_identical_n5=check, radii_mm=[r*1e3 for r in RHO_SET], taper_m=TAPER))
    print('healthy (rho 0.125 grid) == shared healthy (anchor):', check, flush=True)


def _lagrange(xs, ys, x):
    out = 0.
    for i, xi in enumerate(xs):
        L = 1.
        for j, xj in enumerate(xs):
            if j != i: L *= (x-xj)/(xi-xj)
        out = out+L*ys[i]
    return out


def o3r():
    kind, level, D, d = O3_KIND; fdir = fl.FDIR/(fl.tag(kind, D, d, level)+'_fixedgrid'); N = fl.n_max(D)
    T = np.array([np.load(fdir/f'radii_n{n}.npz')['T1'] for n in range(N+1)])        # (orders, radii, nf, 5, 5)
    c, _ = conv_factors(fl.FREQS_C); T = _apply_conv(T, c[None, None]); rr = np.array(RHO_SET); out = {}
    from examples.dataset_step2_fdtables import LAB
    tests = {'R-cubic': ([0, 1, 3, 4], [2]), 'R-quad': ([0, 2, 4], [1, 3])}
    for name, (build, held) in tests.items():
        for h in held:
            Td = T[:, h]; J = fl.judged(Td, 1); Ti = _lagrange(rr[build], [T[:, b] for b in build], rr[h])
            E = np.where(J, np.abs(Ti-Td)/np.abs(Td), 0.); w = np.unravel_index(np.argmax(E), E.shape)
            # change across the radius range, for scale
            span = np.where(J, np.abs(T[:, 4]-T[:, 0])/np.abs(Td), 0.)
            row = dict(held_out_mm=rr[h]*1e3, judged=int(J.sum()), worst=float(E.max()), median=float(np.median(E[J])), n_over=int((E > fl.LIMIT).sum()),
                       worst_at=dict(order=int(w[0]), f_hz=float(fl.FREQS_C[w[1]]), entry=[LAB[w[2]], LAB[w[3]]]),
                       median_change_0p125_to_0p375=float(np.median(span[J])), max_change=float(span.max()), passed=bool(E.max() <= fl.LIMIT))
            out[f'{name}@{rr[h]*1e3:g}mm'] = row
            print(f'O3-R {name} held-out {rr[h]*1e3:g} mm: worst {100*row["worst"]:.4f} %, median {100*row["median"]:.2e} %, over {row["n_over"]} of {row["judged"]} '
                  f'(T changes by median {100*row["median_change_0p125_to_0p375"]:.2f} %, max {100*row["max_change"]:.1f} % over 0.125-0.375 mm); worst at {row["worst_at"]}', flush=True)
    fl.jdump(RES/'o3_radius.json', out); return out


def cost_after(kind='fillet', level=1, W=6, Tn=2, D=30, d=1.5, n=8):
    """404-bin order n with the O2b residual (new label; the fillet-study cost record is left untouched); T1/T2/receivers
    compared bitwise with the fillet-study cost order (same layout)."""
    pool = fd.Pool(W, 'pardiso', Tn); sh = fl.StudyShape(kind, D, d, level, pool, freqs=fl.BINS, label='_cost404_o2b'); cl = fl.clamp_radii(D, d, [n])
    p = sh.fdir/f'n{n}.npz'; t0 = time.perf_counter()
    try:
        sh.run_order(n, cl[n])
    finally:
        pool.close()
    wall = time.perf_counter()-t0; z = np.load(p); ref = np.load(fl.FDIR/(fl.tag(kind, D, d, level)+'_cost404')/f'n{n}.npz')
    same = all(np.array_equal(np.nan_to_num(z[k]), np.nan_to_num(ref[k])) for k in ('T1', 'T2', 'rec_h', 'rec_d'))
    out = dict(kind=kind, level=level, shape=f'{D:g} x {d:g}', order=n, workers=W, threads=Tn, order_wall_s=wall, bit_identical_to_fillet_cost_order=same,
               before_s=json.loads((fl.DOCS/'fillet'/f'cost_L{level}.json').read_text())['order_wall_s'] if kind == 'fillet' else None)
    fl.jdump(RES/f'cost_after_{kind}_L{level}.json', out); print(out, flush=True); return out


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'v1': v1(*(float(x) for x in a[1:3]), int(a[3]), 4, 3, *a[4:5])
    elif a[0] == 'o2': o2(int(a[1]), int(a[2]), a[3] if len(a) > 3 and a[3] != '-' else '', int(a[4]) if len(a) > 4 else 0, 8, a[5] if len(a) > 5 else '')
    elif a[0] == 'dense': dense(int(a[1]), int(a[2]))
    elif a[0] == 'o3f': o3f()
    elif a[0] == 'offgrid': offgrid_run()
    elif a[0] == 'o3f_off': o3f_offgrid(tuple(int(x) for x in a[1:]) or (0,))
    elif a[0] == 'o3r_run': o3r_run()
    elif a[0] == 'o3r': o3r()
    elif a[0] == 'cost_after': cost_after()
    elif a[0] == 'v2': v2(*(float(x) for x in a[1:3]), int(a[3]), *a[4:6])
