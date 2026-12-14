"""8-PZT full plate, Stage A: build + checks only (no full-plate time stepping).

python -m examples.q5_plate8_stage_a <symmetry|match|half|gpu|gpu-half|record|summary>

  symmetry  the symmetric healthy mesh maps onto itself under the 8 symmetries of the square about (250, 250) mm:
            node coordinates (1e-9 m), element connectivity (every element maps onto an element), the PZT patches (patch
            nodes and elements), the PZT bodies (body nodes, bonded host nodes, operators) and the bond. PZT permutation
            table per symmetry. PASS/FAIL, nothing forced.
  match     defect vs healthy on the shared mesh (the C-D/C-H D1 checks and component hashes), and the shared mesh vs the
            symmetric healthy mesh outside the recess patch. Node, element and DOF counts.
  half      P2 half model (mirror x = 250 mm): the half mesh is exactly the x <= 250 mm part of the full mesh; no element
            crosses x = 250; the diagonal mirror (P1) is not an element-face plane.
  gpu       healthy full plate, transmitter P1, adopted solver defaults: host system, CoupledSolver, the condensed ME4 engine,
            stable steps and the run's buffers allocated, no time step taken. VRAM, RAM, DOFs, time projections.
  gpu-half  the same for the P2 half model.
  record    record-length analysis (computation only), fixed rule (below).
  summary   one JSON with every Stage A result.

Record-length definitions (fixed before any result):
  group velocities: docs/research-results/defect-spatial-accuracy/analytical-reference.csv (S0, A0; 3.175 mm); 270 and 285 kHz
  are not in the CSV: traxis.dispersion.mode_velocity, the CSV's own generator (checked to reproduce the CSV rows);
  SH0: c_T = sqrt(G / rho) (non-dispersive). Frequencies: 50, 100, 150, 200, 250, 270, 285, 300 kHz.
  burst: 5-cycle Hann starting at t = 0, length 5/f. The burst response = impulse response convolved with the burst, valid
  up to the record length, so a packet counts only if it has FULLY arrived by L.
  direct packet fully arrived: t = (d_cc + 2 R_pzt) / c_g + 5/f (d_cc centre distance; + 2 R_pzt: far rim to far rim).
  single scattered tx -> defect -> rx (28 unordered pairs; both orders for mode conversion): the test recess
  (R_def 15 mm) at every allowed centre on a 2.5 mm grid: edge clearance >= 20 mm from the plate edges (centre in
  [35, 465] mm) and from every PZT edge (|c - P| >= 15 + 20 + 3.5 = 38.5 mm).
  t = (|tx - c| + R_pzt + R_def) / c1 + (|c - rx| + R_def + R_pzt) / c2 + 5/f, (c1, c2) over S0/A0 x S0/A0; a sample
  (pair, f, position) fits only if all four combinations fit (SH0 conversions reported only).
  RULE (as given): 350 us is too short if ANY pair x f x mode (S0 or A0) direct packet does not fit, OR < 90 % of the
  single-scattered samples fit. Then L = the shortest of {400, 450, 500, 600} us with 100 % direct S0 and A0 AND >= 90 %
  single scattered; if none, 600 us and report what is missing. SH0 reported, does not drive the choice.
"""
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

warnings.filterwarnings('ignore')
OUT = Path('outputs/q5-8pzt'); DOCS = Path('docs/research-results/q5-8pzt')
TOL = 1e-9
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3)
LENGTHS_US = (350, 400, 450, 500, 600)
ME4_CHECK_FRACTION = .9                          # check 3a: dt <= 0.9 x ME4 stable limit (fixed 2026-12-13, before the build)
DT0_CDCH = 4.6118600513066685e-09                  # C-D/C-H common dt0 (outputs/q5-fullplate/plan.json)
MS_PER_DT0_MEASURED = 13.356799601e-3/2*1e3         # C-D-best / C-H-best mean ME4 step / 2 (fullplate_compare.json), recomputed below


def _progress(name):
    from examples.q5_fullplate_runs import Progress
    OUT.mkdir(parents=True, exist_ok=True); p = OUT/name; p.mkdir(exist_ok=True)
    (p/'result.json').unlink(missing_ok=True); (p/'progress.log').unlink(missing_ok=True)
    return Progress(p/'progress.log', name, 1, 1.), p


def _save(name, res):
    DOCS.mkdir(parents=True, exist_ok=True); (OUT/name).mkdir(parents=True, exist_ok=True)
    import psutil
    res = dict(res, process_peak_wset_bytes=int(psutil.Process().memory_info().peak_wset))
    txt = json.dumps(res, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (float(o) if isinstance(o, np.floating) else str(o)))
    (DOCS/f'{name}.json').write_text(txt, encoding='utf-8'); (OUT/name/'result.json').write_text(json.dumps(dict(completed=True)), encoding='utf-8')


def _free_ram_gb():
    import psutil
    return psutil.virtual_memory().available/1e9


def node_map(P, Q, tol=TOL):
    """j(i) with Q[j] = P[i] (3-D, matched per z level in 2-D); returns (map, max distance, bijective)."""
    zp = np.rint(P[:, 2]*1e10).astype(np.int64); zq = np.rint(Q[:, 2]*1e10).astype(np.int64)
    out = np.full(len(P), -1, np.int64); dmax = 0.
    for z in np.unique(zp):
        ip = np.flatnonzero(zp == z); iq = np.flatnonzero(zq == z)
        if not len(iq): return out, math.inf, False
        d, j = cKDTree(Q[iq, :2]).query(P[ip, :2]); out[ip] = iq[j]; dmax = max(dmax, float(d.max()))
    return out, dmax, bool(len(np.unique(out)) == len(out))


def _rows_equal(A, B):
    """Two element lists equal as multisets of node sets."""
    if A.shape != B.shape: return False
    a = np.sort(A, axis=1); b = np.sort(B, axis=1)
    a = a[np.lexsort(a.T[::-1])]; b = b[np.lexsort(b.T[::-1])]
    return bool(np.array_equal(a, b))


def _cycles(perm):
    seen, out = set(), []
    for k in perm:
        if k in seen: continue
        c = [k]; seen.add(k); j = perm[k]
        while j != k: c.append(j); seen.add(j); j = perm[j]
        if len(c) > 1: out.append('(' + ' '.join(c) + ')')
    return ' '.join(out) or 'identity'


# ------------------------------------------------------------------------------------------------------------ symmetry
def _local_body_symmetry(mesh, patch, pm):
    """The assembled body (before the bond) is invariant under the 8 local symmetries: node map of the body points and
    Q K Q' = K, Q M Q' = M, Q B Pi' = B, Pi D Pi' = D (Q: node permutation x in-plane rotation of (u_x, u_y))."""
    from scipy import sparse
    from traxis.pzt_aniso import assemble
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import ORDER, conforming_disk
    from traxis.q5_plate8 import RPZT, SYMMETRIES, TPZT
    bm = conforming_disk(mesh, dict(patch, c=(0., 0.)), DiskGeometry((0., 0.), RPZT, TPZT, 'top', 1), 'full', 3)
    a = assemble(bm, pm, ORDER, 3); X = bm.points_m; n = len(X); out = {}
    for name, A in SYMMETRIES.items():
        A = np.array(A, float); Y = np.c_[X[:, :2]@A.T, X[:, 2]]
        pi, dmax, bij = node_map(Y, X)
        rows, cols, vals = [], [], []
        for c in (0, 1):
            for c2 in (0, 1):
                if A[c2, c]: rows.append(c2*n+pi); cols.append(c*n+np.arange(n)); vals.append(np.full(n, A[c2, c]))
        rows.append(2*n+pi); cols.append(2*n+np.arange(n)); vals.append(np.ones(n))
        Q = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3*n, 3*n))
        Pi = sparse.csr_matrix((np.ones(n), (pi, np.arange(n))), shape=(n, n))
        rel = lambda R, S: float(abs(R-S).max()/abs(S).max())
        out[name] = dict(node_max_distance_m=dmax, bijective=bij, K_rel=rel(Q@a.stiffness@Q.T, a.stiffness), M_rel=rel(Q@a.mass@Q.T, a.mass),
                         B_rel=rel(Q@a.coupling@Pi.T, a.coupling), D_rel=rel(Pi@a.dielectric@Pi.T, a.dielectric))
    return dict(nodes=n, ops=out)


def stage_symmetry():
    from traxis.q5_plate8 import IDS, PZT_CENTERS, RPZT, SYMMETRIES, TPZT, build_cpu, pzt_permutation, symmetry_map
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import conforming_disk
    prog, _ = _progress('symmetry'); t0 = time.perf_counter()
    prog.event('building', extra=dict(free_ram_gb=_free_ram_gb()))
    b = build_cpu('healthy', 'full', 'P1'); mesh = b.mesh; P = mesh.points; E = mesh.elements; T = mesh.thickness
    res = dict(mesh=dict(nodes=len(P), elements=len(E), build_s=time.perf_counter()-t0), tolerance_m=TOL, ops={}, permutations={})
    prog.event('checking', extra=dict(detail='mesh built'))
    pat = {p['id']: p for p in mesh.patches}; Ppatch = pat['P1']['P']
    box = {k: np.flatnonzero((abs(P[:, 0]-c[0]) <= Ppatch+TOL) & (abs(P[:, 1]-c[1]) <= Ppatch+TOL)) for k, c in PZT_CENTERS.items()}
    cen = mesh.X[:, :, :2].mean(axis=1)
    ebox = {k: np.flatnonzero((abs(cen[:, 0]-c[0]) < Ppatch) & (abs(cen[:, 1]-c[1]) < Ppatch)) for k, c in PZT_CENTERS.items()}
    tops = np.flatnonzero(abs(P[:, 2]-T) < 1e-12); ttree = cKDTree(P[tops, :2])
    bodypts, bonded = {}, {}
    for k in IDS:                                                    # body nodes (global) and the bonded host nodes
        bm = conforming_disk(mesh, pat[k], DiskGeometry(tuple(PZT_CENTERS[k]), RPZT, TPZT, 'top', 1), 'full', 3)
        X = bm.points_m.copy(); X[:, :2] += PZT_CENTERS[k]; X[:, 2] += T; bodypts[k] = X
        low = X[abs(X[:, 2]-T) < 1e-9*TPZT]; d, j = ttree.query(low[:, :2])
        if d.max() > TOL: raise ValueError(f'{k}: body face does not match host nodes')
        bonded[k] = np.sort(tops[j])
    # body operators: all 8 identical (translation copies); bond: one parameter set, equal bonded areas
    ref = b.bodies[0]; same = {}
    for k, x in zip(b.ids, b.bodies):
        eq = all((getattr(x, f) is None and getattr(ref, f) is None) or (getattr(x, f).shape == getattr(ref, f).shape and (getattr(x, f) != getattr(ref, f)).nnz == 0)
                 for f in ('K', 'M', 'B', 'D', 'C'))
        same[k] = dict(operators_bitwise_equal_to_P1=bool(eq and np.array_equal(x.g, ref.g) and x.cap == ref.cap),
                       bonded_face_area_m2=float(x.report['bond']['bonded_face_area_m2']), capacitance_f=float(x.cap), electrical=x.electrical)
    res['bodies'] = same
    res['bond'] = dict(parameters={k: v for k, v in vars(b.bond).items() if k != 'used'}, one_parameter_set_for_all_8=True,
                       equal_bonded_areas=len({v['bonded_face_area_m2'] for v in same.values()}) == 1)
    prog.event('checking', extra=dict(detail='local body symmetry'))
    res['body_local_symmetry'] = _local_body_symmetry(mesh, pat['P1'], b.pm)
    fails = []
    for name in SYMMETRIES:
        prog.event('checking', extra=dict(detail=name)); t1 = time.perf_counter()
        perm = pzt_permutation(name); res['permutations'][name] = dict(map=perm, cycles=_cycles(perm))
        Y = np.c_[symmetry_map(name, P[:, :2]), P[:, 2]]
        nm, dmax, bij = node_map(Y, P); el = _rows_equal(nm[E], E)
        pz = {}
        for k in IDS:
            j = perm[k]; Bk = np.c_[symmetry_map(name, bodypts[k][:, :2]), bodypts[k][:, 2]]
            _, bd, bb = node_map(Bk, bodypts[j])
            pz[k] = dict(image=j, patch_nodes=bool(np.array_equal(np.sort(nm[box[k]]), box[j])),
                         patch_elements=_rows_equal(nm[E[ebox[k]]], E[ebox[j]]), patch_element_count=int(len(ebox[k])),
                         body_nodes_max_distance_m=bd, body_nodes_bijective=bb and len(Bk) == len(bodypts[j]),
                         bonded_host_nodes=bool(np.array_equal(np.sort(nm[bonded[k]]), bonded[j])), bonded_node_count=int(len(bonded[k])))
        ok_p = all(v['patch_nodes'] and v['patch_elements'] and v['body_nodes_max_distance_m'] <= TOL and v['body_nodes_bijective'] and v['bonded_host_nodes']
                   for v in pz.values())
        loc = res['body_local_symmetry']['ops'][name]
        ok_b = loc['node_max_distance_m'] <= TOL and loc['bijective'] and max(loc[k] for k in ('K_rel', 'M_rel', 'B_rel', 'D_rel')) < 1e-12
        ok = bool(dmax <= TOL and bij and el and ok_p and ok_b)
        res['ops'][name] = dict(pass_=ok, node_max_distance_m=dmax, nodes_bijective=bij, elements_map_onto_elements=el, pzt=pz,
                                body_operator_invariance=ok_b, s=time.perf_counter()-t1)
        if not ok: fails.append(name)
        print(name, 'PASS' if ok else 'FAIL', f'node max dist {dmax:.2e} m, bijective {bij}, elements {el}, PZT {ok_p}, body {ok_b}', perm, flush=True)
    res['all_bodies_identical'] = all(v['operators_bitwise_equal_to_P1'] for v in same.values())
    res['pass_'] = not fails and res['all_bodies_identical'] and res['bond']['equal_bonded_areas']; res['failures'] = fails
    res['wall_s'] = time.perf_counter()-t0; _save('symmetry', res); prog.event('done', extra=dict(detail='PASS' if res['pass_'] else 'FAIL')); prog.fh.close()
    print('SYMMETRY', 'PASS' if res['pass_'] else 'FAIL', fails, flush=True)


# ------------------------------------------------------------------------------------------------------------ mesh match
def _diff(tag, a, b, out):
    if a.shape != b.shape: out.append(f'{tag}: shape {a.shape} vs {b.shape}'); return
    if not np.array_equal(a, b): out.append(f'{tag}: {int((a != b).sum())} entries differ')


def _recess_check(b):
    from traxis.q5_plate8 import RECESS_TEST
    from traxis.recess_slab import geometry
    c = np.array(RECESS_TEST['center_m']); R = RECESS_TEST['radius_m']; dep = RECESS_TEST['depth_m']
    X = b.mesh.X; cen = X.mean(axis=1); geo = (np.hypot(cen[:, 0]-c[0], cen[:, 1]-c[1]) < R) & (cen[:, 2] < dep)
    rec = b.mesh.recess_elements; Xr = X[rec]; rn = np.hypot(Xr[:, :, 0]-c[0], Xr[:, :, 1]-c[1])
    _, vol, *_ = geometry(b.mesh, rec); cyl = math.pi*R**2*dep
    return dict(count=int(rec.sum()), equals_geometric_centroid_test=bool(np.array_equal(geo, rec)),
                all_nodes_inside=bool(rn.max() <= R*(1+1e-9) and Xr[:, :, 2].max() <= dep*(1+1e-12)),
                removed_volume_m3=float(vol.sum()), cylinder_volume_m3=cyl, volume_rel_error=float(vol.sum()/cyl-1),
                max_node_radius_m=float(rn.max()), max_node_z_m=float(Xr[:, :, 2].max()))


def _counts(b):
    ns = len(b.mesh.points); body = int(sum(x.nfree for x in b.bodies))
    return dict(nodes=ns, elements=int(len(b.mesh.elements)), elements_kept=int(b.keep.sum()), plate_dofs=3*ns, body_dofs=body,
                total_dofs=3*ns+body, fixed_dofs=int(b.fixed.sum()), free_dofs=3*ns+body-int(b.fixed.sum()), inert_nodes=int(b.inert.sum()))


def stage_match():
    from examples.q5_fullplate_runs import _cmp_bodies
    from traxis.q5_plate8 import RECESS_TEST, build_cpu, build_mesh, hashes
    prog, _ = _progress('match'); t0 = time.perf_counter(); res = {}
    prog.event('building', extra=dict(free_ram_gb=_free_ram_gb(), detail='defect (independent build)'))
    D = build_cpu('defect', 'full', 'P1')
    prog.event('building', extra=dict(detail='healthy on the shared mesh (independent build)'))
    H = build_cpu('healthy-shared', 'full', 'P1'); diffs = []
    _diff('node coordinates/numbering', D.mesh.points, H.mesh.points, diffs)
    _diff('element list (all elements, connectivity)', D.mesh.elements, H.mesh.elements, diffs)
    _diff('recess-element flags', D.mesh.recess_elements, H.mesh.recess_elements, diffs)
    if (~H.keep).any(): diffs.append(f'healthy drops {int((~H.keep).sum())} elements')
    if not np.array_equal(np.flatnonzero(~D.keep), np.flatnonzero(D.mesh.recess_elements)): diffs.append('defect drops elements other than the recess elements')
    rc = _recess_check(D)
    if not (rc['equals_geometric_centroid_test'] and rc['all_nodes_inside'] and abs(rc['volume_rel_error']) < 1e-6): diffs.append(f'recess element set check: {rc}')
    cdiff = np.flatnonzero(D.fixed != H.fixed); ns = len(D.mesh.points)
    only_inert = bool(np.all(D.inert[cdiff % ns])) and not H.inert.any()
    if not only_inert: diffs.append('constraints differ outside the inert nodes of the dropped elements')
    _cmp_bodies(D.bodies, H.bodies, diffs, 'PZT')
    if vars(D.bond) != vars(H.bond): diffs.append('bond differs')
    hd, hh = hashes(D), hashes(H)
    same_keys = ('material', 'source_physical', 'source_discrete', 'damping', 'pzt_bodies', 'mesh_nodes', 'all_elements', 'recess_elements', 'bond')
    for k in same_keys:
        if hd[k] != hh[k]: diffs.append(f'{k} hash differs')
    ck = sorted(k for k in set(D.cfg) | set(H.cfg) if D.cfg.get(k) != H.cfg.get(k))
    if set(ck) - {'variant', 'defect'}: diffs.append(f'config differs in {ck}')
    res['defect_vs_healthy_shared'] = dict(pass_=not diffs, differences=diffs, recess_elements=rc, config_keys_differing=ck,
                                           constraint_dofs_differing=int(len(cdiff)), constraint_differences_only_on_inert_nodes=only_inert,
                                           hashes=dict(defect=hd, healthy_shared=hh), hashes_compared=list(same_keys),
                                           counts=dict(defect=_counts(D), healthy_shared=_counts(H)))
    print('defect vs healthy (shared mesh):', 'PASS' if not diffs else 'FAIL', diffs, '| recess elements', rc['count'], flush=True)
    # shared mesh vs the symmetric healthy mesh: identical outside the recess patch square
    prog.event('checking', extra=dict(detail='shared vs symmetric healthy mesh'))
    H = None; gc.collect(); S = build_mesh('healthy', 'full'); M = D.mesh
    c = np.array(RECESS_TEST['center_m']); Pr = M.recess['P']; lo, hi = c-Pr, c+Pr
    inside = lambda xy, strict: (np.all(xy > lo+TOL, axis=1) & np.all(xy < hi-TOL, axis=1)) if strict else (np.all(xy >= lo-TOL, axis=1) & np.all(xy <= hi+TOL, axis=1))
    out_S = ~inside(S.points[:, :2], True); out_M = ~inside(M.points[:, :2], True)          # outside or on the patch square
    iS, iM = np.flatnonzero(out_S), np.flatnonzero(out_M)
    mp, dmax, bij = node_map(S.points[iS], M.points[iM]); same_n = len(iS) == len(iM) and bij and dmax <= 1e-12
    bitwise_nodes = bool(same_n and np.array_equal(S.points[iS], M.points[iM][mp]))
    on_sq = inside(S.points[iS, :2], False); dev = np.linalg.norm(S.points[iS]-M.points[iM][mp], axis=1)
    strict = dict(nodes=int((~on_sq).sum()), bitwise=bool(not dev[~on_sq].any()), max_deviation_m=float(dev[~on_sq].max()))
    border = dict(nodes=int(on_sq.sum()), bitwise=bool(not dev[on_sq].any()), max_deviation_m=float(dev[on_sq].max()),
                  note='nodes on the patch square: recess-patch arithmetic in the shared mesh, grid arithmetic in the symmetric mesh')
    eS = ~inside(S.X[:, :, :2].mean(axis=1), False); eM = ~inside(M.X[:, :, :2].mean(axis=1), False)
    full = np.full(len(S.points), -1, np.int64); full[iS] = iM[mp]
    els_ok = bool(eS.sum() == eM.sum() and not (full[S.elements[eS]] < 0).any() and _rows_equal(full[S.elements[eS]], M.elements[eM]))
    xdev = 0.
    if els_ok:                                                        # element geometry outside the square, bitwise?
        oS = np.argsort(S.X[eS].mean(axis=1) @ np.array([1., 1e3, 1e6])); oM = np.argsort(M.X[eM].mean(axis=1) @ np.array([1., 1e3, 1e6]))
        xdev = float(abs(np.sort(S.X[eS][oS].reshape(int(eS.sum()), -1), axis=1)-np.sort(M.X[eM][oM].reshape(int(eM.sum()), -1), axis=1)).max())
    res['shared_vs_symmetric_healthy'] = dict(
        pass_=bool(same_n and els_ok), patch_square_m=[lo.tolist(), hi.tolist()], nodes_outside_or_on_square=dict(symmetric=int(len(iS)), shared=int(len(iM))),
        node_max_distance_m=dmax, nodes_bitwise=bitwise_nodes, nodes_strictly_outside=strict, nodes_on_square=border, elements_outside_square=dict(symmetric=int(eS.sum()), shared=int(eM.sum())),
        elements_identical=els_ok, element_coordinate_max_deviation_m=xdev,
        inside_square=dict(symmetric_elements=int((~eS).sum()), shared_elements=int((~eM).sum()),
                           symmetric_nodes=int((~out_S).sum()), shared_nodes=int((~out_M).sum())),
        counts=dict(symmetric=dict(nodes=len(S.points), elements=len(S.elements), plate_dofs=3*len(S.points))))
    print('shared vs symmetric healthy outside the recess square:', 'PASS' if res['shared_vs_symmetric_healthy']['pass_'] else 'FAIL',
          f'nodes {len(iS)}/{len(iM)} max dist {dmax:.1e} bitwise {bitwise_nodes}, elements {int(eS.sum())}/{int(eM.sum())} same {els_ok}', flush=True)
    res['pass_'] = res['defect_vs_healthy_shared']['pass_'] and res['shared_vs_symmetric_healthy']['pass_']; res['wall_s'] = time.perf_counter()-t0
    _save('match', res); prog.event('done', extra=dict(detail='PASS' if res['pass_'] else 'FAIL')); prog.fh.close()


# ------------------------------------------------------------------------------------------------------------ half model
def stage_half():
    from traxis import q5_plate8 as Q
    from traxis.q5_plate8 import build_cpu, build_mesh, plate_xy
    prog, _ = _progress('half'); xm = Q.LX/2; c1 = Q.PZT_CENTERS['P1']; Pp = Q.MESH['pzt']['P']; t0 = time.perf_counter(); res = {}
    prog.event('building', extra=dict(free_ram_gb=_free_ram_gb()))
    S = build_mesh('healthy', 'full'); P = S.points; E = S.elements; Xs = S.X
    xmin, xmax = Xs[:, :, 0].min(axis=1), Xs[:, :, 0].max(axis=1)
    cross_x = int(((xmin < xm-TOL) & (xmax > xm+TOL)).sum())
    dmin, dmax_ = (Xs[:, :, 0]-Xs[:, :, 1]).min(axis=1), (Xs[:, :, 0]-Xs[:, :, 1]).max(axis=1)
    cross_d = (dmin < -TOL) & (dmax_ > TOL); cen = Xs[:, :, :2].mean(axis=1)
    near_p1 = (abs(cen[:, 0]-c1[0]) < Pp) & (abs(cen[:, 1]-c1[1]) < Pp)
    res['mirror_x250'] = dict(elements_crossing=cross_x, element_face_plane=cross_x == 0)
    res['diagonal_y_eq_x'] = dict(elements_crossing=int(cross_d.sum()), elements_crossing_inside_P1_patch=int((cross_d & near_p1).sum()),
                                  element_face_plane=bool(cross_d.sum() == 0))
    prog.event('building', extra=dict(detail='half model'))
    H = build_cpu('healthy', 'half-x250', 'P2'); hm = H.mesh
    Q = np.c_[plate_xy(hm.points[:, :2], 'half-x250'), hm.points[:, 2]]
    sel = np.flatnonzero(P[:, 0] <= xm+TOL); mp, dmax, bij = node_map(Q, P[sel])
    full = np.full(len(hm.points), -1, np.int64); full[:] = sel[mp]
    esel = np.flatnonzero(xmax <= xm+TOL)
    els_ok = bool(len(esel) == len(hm.elements) and _rows_equal(full[hm.elements], E[esel]))
    on_plane = np.flatnonzero(abs(P[sel, 0]-xm) < TOL)
    res['half_model'] = dict(pass_=bool(bij and dmax <= TOL and len(Q) == len(sel) and els_ok and cross_x == 0),
                             frame=H.cfg['frame_note'], nodes=len(hm.points), full_nodes_with_x_le_250=int(len(sel)), node_max_distance_m=dmax,
                             nodes_bijective=bij, elements=len(hm.elements), full_elements_with_x_le_250=int(len(esel)), elements_identical=els_ok,
                             nodes_on_mirror=int(len(on_plane)), pzts=H.cfg['pzts'], counts=_counts(H),
                             body_dofs={k: int(x.nfree) for k, x in zip(H.ids, H.bodies)})
    res['full_model_counts_P1'] = dict(nodes=len(P), elements=len(E), plate_dofs=3*len(P))
    res['diagonal_note'] = ('the healthy mesh maps onto itself under the diagonal mirror (symmetry stage), but the diagonal is not an element-face '
                            'plane: the Cartesian background cells and the PZT core cells are cut by it, so a half model about y = x would need '
                            'a different mesh (and a diagonally cut half body). P1 (and P3, P5, P7) need the full plate with this mesh.')
    res['wall_s'] = time.perf_counter()-t0; _save('half', res); prog.event('done', extra=dict(detail='PASS' if res['half_model']['pass_'] else 'FAIL')); prog.fh.close()
    print(json.dumps({k: v for k, v in res['half_model'].items() if k != 'pzts'}, default=str), res['mirror_x250'], res['diagonal_y_eq_x'], flush=True)


# ------------------------------------------------------------------------------------------------------------ GPU build
def stage_gpu(frame='full', transmitter='P1'):
    import cupy as cp
    from traxis.peak_monitor import PeakMonitor
    from traxis.q5_engine import Engine
    from traxis.q5_plate8 import build_cpu, engine_receivers, hashes, host_and_solver
    from traxis.q5_solver import ME4_MARGIN, SolverConfig, gpu_info
    from traxis.time_step import coupled_step
    name = 'gpu' if frame == 'full' else 'gpu-half'; prog, _ = _progress(name); t0 = time.perf_counter()
    free0, total = cp.cuda.runtime.memGetInfo(); base_used = total-free0; cfg = SolverConfig(); res = dict(frame=frame, transmitter=transmitter)
    prog.event('building', extra=dict(free_ram_gb=_free_ram_gb(), detail=f'device in use before: {base_used/1e9:.2f} GB'))
    with PeakMonitor(interval_s=.05) as mon:
        b = build_cpu('healthy', frame, transmitter, body_mass=cfg.body_mass); hs = hashes(b); counts = _counts(b); t_cpu = time.perf_counter()-t0
        prog.event('building', extra=dict(detail='host system + solver (GPU)'))
        solver, info = host_and_solver(b, cfg); t_gpu = time.perf_counter()-t0
        act = b.ids.index(transmitter); rec, rec_ids = engine_receivers(b); others = [i for i in range(len(b.ids)) if i != act]
        prog.event('building', extra=dict(detail='engine + stable steps'))
        eng = Engine(solver.slab, solver.bodies, actuators=(act,), condensed=cfg.condensed_potential, scheme=cfg.time_scheme, receivers_open=True)
        _, own = coupled_step(solver.slab, None, log=None); st = dict(coupled_cd_s=own['stable_dt_s'])
        st['engine_cd_s'] = min(eng.stable_dt(200), eng.stable_dt(400)); cd = min(st.values()); st['me4_limit_s'] = ME4_MARGIN*math.sqrt(3)*cd
        t_stab = time.perf_counter()-t0
        # allocate the run's buffers exactly as Engine.run does (no probes, no DFT), at the longest record considered (600 us), no step taken
        steps = math.ceil(600e-6/(2*DT0_CDCH)); n = eng.n
        g_ = eng.g; damped = g_.C is not None
        if damped: g_.set_damping_dt(2*DT0_CDCH)     # as Engine.run (sets it_c and the damping operators for the ME4 dt)
        bufs = dict(c=cp.asarray(solver.slab.eta*0.), sig=cp.zeros(steps+1), disp=cp.zeros(steps*3), volt=cp.zeros(steps*eng.nbody),
                    state=[cp.zeros((1, n)) for _ in range(4)], S=cp.zeros((1, 2*(g_.it_c if damped else g_.it_m)+4)))
        cp.cuda.Device().synchronize(); dev = eng.device_bytes(); time.sleep(.3)
        free1, _ = cp.cuda.runtime.memGetInfo(); used_after = total-free1
    pk = mon.peaks()
    res.update(dofs=dict(solver_n=int(solver.n), **counts), host=info, hashes=hs, config=b.cfg, solver=cfg.as_dict(), gpu=gpu_info(cp),
               plate_precision=dict(used=solver.precision, reason=solver.precision_reason), stable_steps_s=st,
               engine_device_bytes=dev, run_buffer_steps_600us=steps,
               memory=dict(device_in_use_before_bytes=int(base_used), device_used_after_build_and_buffers_bytes=int(used_after),
                           model_device_bytes=int(used_after-base_used), peak_device_used_bytes=pk['peak_device_used_bytes'],
                           peak_model_device_bytes=int(pk['peak_device_used_bytes']-base_used), peak_cupy_pool_bytes=pk.get('peak_cupy_pool_bytes'),
                           peak_rss_bytes=pk['peak_rss_bytes'], process_lifetime_peak_bytes=pk['process_lifetime_peak_bytes'], total_device_bytes=int(total)),
               timing=dict(cpu_build_s=t_cpu, gpu_build_s=t_gpu-t_cpu, stable_steps_s=t_stab-t_gpu, total_s=time.perf_counter()-t0),
               receivers_engine_order=rec_ids, channel_order='P1..P8 (reorder the engine volt columns by receivers_engine_order)')
    g = dict(dt0_cdch_s=DT0_CDCH, me4_dt_at_cdch_dt0_s=2*DT0_CDCH, me4_limit_s=st['me4_limit_s'])
    g['cdch_dt0_allowed'] = bool(2*DT0_CDCH <= st['me4_limit_s']); g['max_dt0_for_me4x2_s'] = st['me4_limit_s']/2
    # Check 3a (fixed before the run): ME4 stable step limit = sqrt(3) x the coupled CD stable step (no margin);
    # the ME4 step dt = 2 x dt0(C-D/C-H) = 9.2237 ns must be <= ME4_CHECK_FRACTION x that limit.
    lim = math.sqrt(3)*cd
    g['check_3a'] = dict(me4_stability_limit_s=lim, fraction=ME4_CHECK_FRACTION, allowed_dt_s=ME4_CHECK_FRACTION*lim, dt_s=2*DT0_CDCH,
                         dt_over_limit=2*DT0_CDCH/lim, passed=bool(2*DT0_CDCH <= ME4_CHECK_FRACTION*lim),
                         solver_guard_s=st['me4_limit_s'], solver_guard_passed=g['cdch_dt0_allowed'])
    res['dt0'] = g
    print(json.dumps(dict(dofs=res['dofs'], stable=st, dt0=g, memory=res['memory'], timing=res['timing']), indent=1, default=str), flush=True)
    del bufs, eng, solver; gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    _save(name, res); prog.event('done', extra=dict(detail='built')); prog.fh.close()


# ------------------------------------------------------------------------------------------------------------ record length
def _velocities():
    import csv
    from traxis.config import Material
    from traxis.dispersion import mode_velocity
    from traxis.material_config import plate_material
    from traxis.mesh_pass_metrics import REFERENCE_CSV
    rows = list(csv.DictReader(open(REFERENCE_CSV, encoding='utf-8'))); TH = .003175
    csvv = {(float(r['frequency_hz']), r['mode']): float(r['group_speed_m_s']) for r in rows if abs(float(r['thickness_m'])-TH) < 1e-9}
    hm, _ = plate_material(); mat = Material(young_pa=hm.young_pa, poisson=hm.poisson, density_kg_m3=hm.density_kg_m3)
    check = max(abs(mode_velocity(f, TH, m, mat).group_m_s/v-1) for (f, m), v in csvv.items())
    cg, src = {}, {}
    for f in FREQS:
        for m in ('S0', 'A0'):
            if (f, m) in csvv: cg[(f, m)] = csvv[(f, m)]; src[(f, m)] = 'analytical-reference.csv'
            else: cg[(f, m)] = mode_velocity(f, TH, m, mat).group_m_s; src[(f, m)] = 'traxis.dispersion.mode_velocity (CSV generator)'
    G = hm.young_pa/(2*(1+hm.poisson)); cT = math.sqrt(G/hm.density_kg_m3)
    for f in FREQS: cg[(f, 'SH0')] = cT; src[(f, 'SH0')] = 'c_T = sqrt(G/rho)'
    # sensitivity only: slowest group velocity inside the burst's -6 dB band
    band = {}
    for f in FREQS:
        fs = 200*f; t = np.arange(int(round(5/f*fs)))/fs; s = np.sin(2*np.pi*f*t)*np.sin(np.pi*t/(5/f))**2
        F = np.fft.rfftfreq(1 << 16, 1/fs); A = abs(np.fft.rfft(s, 1 << 16)); A /= A.max(); inb = F[A >= .5]; band[f] = (float(inb.min()), float(inb.max()))
    slow = {}
    for f in FREQS:
        fl, fh = band[f]; grid = np.linspace(fl, fh, 9)
        for m in ('S0', 'A0'): slow[(f, m)] = min(mode_velocity(x, TH, m, mat).group_m_s for x in grid)
    return cg, src, cT, check, band, slow


def stage_record():
    from traxis.q5_plate8 import IDS, PZT_CENTERS, RECESS_TEST, RPZT
    prog, _ = _progress('record'); t0 = time.perf_counter()
    cg, src, cT, check, band, slow = _velocities(); Rd = RECESS_TEST['radius_m']
    C = {k: np.array(v) for k, v in PZT_CENTERS.items()}; pairs = [(a, b) for i, a in enumerate(IDS) for b in IDS[i+1:]]
    L = np.array(LENGTHS_US)*1e-6
    # direct
    direct = []
    for a, b in pairs:
        d = float(np.linalg.norm(C[a]-C[b]))
        for f in FREQS:
            row = dict(pair=f'{a}-{b}', distance_m=d, f_khz=f/1e3, burst_s=5/f)
            for m in ('S0', 'A0', 'SH0'): row[f't_full_{m}_s'] = (d+2*RPZT)/cg[(f, m)]+5/f
            for m in ('S0', 'A0'): row[f't_full_{m}_band_slowest_s'] = (d+2*RPZT)/slow[(f, m)]+5/f
            direct.append(row)
    # single scattered: allowed recess centres (2.5 mm grid)
    g = np.arange(.035, .465+1e-12, .0025); XX, YY = np.meshgrid(g, g, indexing='ij'); pos = np.c_[XX.ravel(), YY.ravel()]
    ok = np.ones(len(pos), bool)
    for c in C.values(): ok &= np.linalg.norm(pos-c, axis=1) >= Rd+.020+RPZT-1e-12
    pos = pos[ok]; dist = {k: np.linalg.norm(pos-c, axis=1) for k, c in C.items()}
    combos = [('S0', 'S0'), ('S0', 'A0'), ('A0', 'S0'), ('A0', 'A0')]
    scat_rows = []; frac_all = np.zeros(len(L)); frac_A0 = np.zeros(len(L)); frac_S0 = np.zeros(len(L)); nsamp = 0
    tmax_all = []
    for a, b in pairs:
        l1 = dist[a]+RPZT+Rd; l2 = dist[b]+Rd+RPZT
        for f in FREQS:
            tc = {cm: l1/cg[(f, cm[0])]+l2/cg[(f, cm[1])]+5/f for cm in combos}
            t_all = np.max([tc[cm] for cm in combos], axis=0)
            sh = {f'{x}-SH0': l1/cg[(f, x)]+l2/cT+5/f for x in ('S0', 'A0')}
            frac_all += (t_all[None, :] <= L[:, None]).sum(axis=1); frac_A0 += (tc[('A0', 'A0')][None, :] <= L[:, None]).sum(axis=1)
            frac_S0 += (tc[('S0', 'S0')][None, :] <= L[:, None]).sum(axis=1); nsamp += len(pos)
            scat_rows.append(dict(pair=f'{a}-{b}', f_khz=f/1e3, worst_s=float(t_all.max()), p50_s=float(np.percentile(t_all, 50)),
                                  p90_s=float(np.percentile(t_all, 90)), S0S0_worst_s=float(tc[('S0', 'S0')].max()),
                                  SH0_conversion_worst_s=float(max(v.max() for v in sh.values()))))
            tmax_all.append(t_all.max())
    frac_all /= nsamp; frac_A0 /= nsamp; frac_S0 /= nsamp
    table = []
    for i, Lx in enumerate(L):
        dS0 = np.mean([r['t_full_S0_s'] <= Lx for r in direct]); dA0 = np.mean([r['t_full_A0_s'] <= Lx for r in direct])
        dSH = np.mean([r['t_full_SH0_s'] <= Lx for r in direct]); dboth = np.mean([max(r['t_full_S0_s'], r['t_full_A0_s']) <= Lx for r in direct])
        dband = np.mean([max(r['t_full_S0_band_slowest_s'], r['t_full_A0_band_slowest_s']) <= Lx for r in direct])
        table.append(dict(L_us=LENGTHS_US[i], direct_S0=dS0, direct_A0=dA0, direct_S0_and_A0=dboth, direct_SH0=dSH, scattered_all_S0_A0=frac_all[i],
                          scattered_A0A0=frac_A0[i], scattered_S0S0=frac_S0[i], sensitivity_direct_S0_A0_band_slowest=dband,
                          missing_direct=[f"{r['pair']} {r['f_khz']:.0f} kHz {m} ({r[f't_full_{m}_s']*1e6:.1f} us)" for r in direct for m in ('S0', 'A0')
                                          if r[f't_full_{m}_s'] > Lx]))
    t350 = table[0]; too_short = bool(t350['direct_S0_and_A0'] < 1 or t350['scattered_all_S0_A0'] < .9)
    if too_short:
        cand = [t for t in table[1:] if t['direct_S0_and_A0'] >= 1 and t['scattered_all_S0_A0'] >= .9]
        chosen = cand[0]['L_us'] if cand else 600; missing = None if cand else table[-1]
    else: chosen, missing = 350, None
    res = dict(definitions=__doc__.split('Record-length definitions')[1], velocities={f'{m} {f/1e3:.0f} kHz': dict(c_g_m_s=v, source=src[(f, m)]) for (f, m), v in cg.items()},
               generator_reproduces_csv_max_rel=check, burst_band_minus6db_hz={f'{f/1e3:.0f} kHz': band[f] for f in FREQS},
               band_slowest_c_g={f'{m} {f/1e3:.0f} kHz': v for (f, m), v in slow.items()},
               pairs=len(pairs), frequencies_khz=[f/1e3 for f in FREQS], defect_positions=int(len(pos)), defect_grid_m=.0025,
               scattered_samples=int(nsamp), direct=direct, scattered=scat_rows, table=table,
               rule=dict(too_short_350=too_short, chosen_L_us=chosen, missing_at_600=missing))
    _save('record', res)
    print('L table:'); [print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in t.items() if k != 'missing_direct'}, len(t['missing_direct']), 'direct missing') for t in table]
    print('350 too short:', too_short, '| chosen L =', chosen, 'us', flush=True); prog.event('done', extra=dict(detail=f'L = {chosen} us')); prog.fh.close()


# Run-time projection (fixed before the GPU build): calibrated to the measured adopted 2-PZT full plate (6.678 ms per dt0,
# 16.78M DOFs). Round-2 projections (docs/research-results/q5-speedup-tests-2/projections.json, row +i+g+e2):
# 2-PZT full 5.603 ms/dt0, 8-PZT 18.36 ms/dt0 (33.86M DOFs); +i+g split of the 8-PZT step: plate 0.442, bodies 0.558.
#   ms/dt0 = 6.678 x (18.36 / 5.603) x [0.442 x N_total / 33.86M + 0.558 x body_factor]
# body_factor = full-body equivalents / 8 (half bodies count 1/2). Lower bound: pure DOF scaling 6.678 x N_total / 16.78M.
PROJ = dict(ms_per_dt0_measured=MS_PER_DT0_MEASURED, dofs_measured=16.78e6, e2_full_ms=5.603, e2_8pzt_ms=18.36, n_8pzt_proj=33.86e6,
            plate_fraction=.442, body_fraction=.558)
STAGE_B_L_US = 450; CUTS_US = (350, 400, 450)          # user 2026-12-13: run Stage B at 450 us, evaluate cuts at 350/400/450 us


def projection(n_total, body_factor, dt0):
    k = PROJ['ms_per_dt0_measured']*PROJ['e2_8pzt_ms']/PROJ['e2_full_ms']
    ms = k*(PROJ['plate_fraction']*n_total/PROJ['n_8pzt_proj']+PROJ['body_fraction']*body_factor)
    lo = PROJ['ms_per_dt0_measured']*n_total/PROJ['dofs_measured']
    rows = [dict(L_us=L, dt0_steps=math.ceil(L*1e-6/dt0-1e-9), me4_steps=math.ceil(math.ceil(L*1e-6/dt0-1e-9)/2-1e-9),
                 minutes=math.ceil(L*1e-6/dt0-1e-9)*ms/6e4, minutes_lower_bound=math.ceil(L*1e-6/dt0-1e-9)*lo/6e4) for L in LENGTHS_US]
    return dict(ms_per_dt0=ms, ms_per_dt0_lower_bound=lo, dt0_s=dt0, rows=rows)


def stage_summary():
    """Collect Stage A results and the run-time projections (needs gpu.json / gpu-half.json for the GPU part)."""
    out = {}
    for n in ('symmetry', 'match', 'half', 'record', 'gpu', 'gpu-half', 'sm412_body'):
        f = DOCS/f'{n}.json'
        out[n] = json.loads(f.read_text(encoding='utf-8')) if f.exists() else None
    proj = {}
    for n, bf in (('gpu', 1.), ('gpu-half', .5)):
        g = out[n]
        if g is None: continue
        ok = g['dt0']['check_3a']['passed']
        proj[n] = dict(check_3a_passed=ok, dofs=g['dofs']['total_dofs'], body_factor=bf,
                       note=None if ok else 'check 3a FAILED: dt0 not set; projection shown at the C-D/C-H dt0 for reference only',
                       **projection(g['dofs']['total_dofs'], bf, DT0_CDCH))
    summ = dict(stage_b_record_us=STAGE_B_L_US, cuts_us=CUTS_US, recommended_L_us=out['record']['rule']['chosen_L_us'] if out['record'] else None,
                projection_model=PROJ, projections=proj,
                passes=dict(symmetry=(out['symmetry'] or {}).get('pass_'), match=(out['match'] or {}).get('pass_'),
                            half=((out['half'] or {}).get('half_model') or {}).get('pass_'), sm412_body=(out['sm412_body'] or {}).get('passed')),
                check_3a={n: out[n]['dt0']['check_3a'] for n in ('gpu', 'gpu-half') if out[n]})
    _save('summary', summ); print(json.dumps(summ, indent=1, default=str)[:6000], flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'symmetry': stage_symmetry()
    elif a == 'match': stage_match()
    elif a == 'half': stage_half()
    elif a == 'gpu': stage_gpu('full', 'P1')
    elif a == 'gpu-half': stage_gpu('half-x250', 'P2')
    elif a == 'record': stage_record()
    elif a == 'summary': stage_summary()
    else: raise SystemExit(__doc__)
