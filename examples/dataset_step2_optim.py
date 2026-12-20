"""Scattering-table optimization study (docs/dataset-step2-optimization-protocol.md): verification commands.

  python -m examples.dataset_step2_optim v1 [D d level]      # O1 V1: healthy local vs nominal outside the refined region
  python -m examples.dataset_step2_optim v2 [D d level ref_level_kind]   # O1 V2: local far field vs converged reference
"""
import json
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


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'v1': v1(*(float(x) for x in a[1:3]), int(a[3]), 4, 3, *a[4:5])
    elif a[0] == 'v2': v2(*(float(x) for x in a[1:3]), int(a[3]), *a[4:6])
