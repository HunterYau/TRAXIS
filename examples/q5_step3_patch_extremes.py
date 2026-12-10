"""Step 3: C2 rim patch quality at the extreme PZT position (+/-0.5 mm) and contact-radius (+/-10 %) combinations.

The patch square stays grid aligned; the rim circle (and the conforming body) follows the PZT (rim_patch disk_offset).
Criteria, fixed before the extremes were evaluated:
  valid            every GLL Jacobian > 0; the body's bonded face matches host top nodes (build_body succeeds)
  quality          min scaled Jacobian >= 0.5
  time step        host stable dt >= 0.8 x the nominal C2 patch's
If any extreme fails, the patch grows from P = 5 mm to 7.5 mm and all cases are re-evaluated. (Outcome: growing did
not help, so a third variant adapts the outer ring count: traxis.randomizer.adaptive_n_out.)
python -m examples.q5_step3_patch_extremes
"""
import itertools
import json
import time
from pathlib import Path

import numpy as np

from traxis.tensor_hex import line_rule

DOCS = Path('docs/research-results/q5-step3'); L, H, TH = .02, .0025, .003175; C = (.01, .01)
R0, OFF = .0035, .0005; SJ_MIN, DT_FRAC = .5, .8


def quality(mesh):
    p = 5; q = p+1; _, _, D, *_ = line_rule(p); X = mesh.X.reshape(-1, q, q, q, 3)
    d = [np.einsum('il,eljkc->eijkc', D, X), np.einsum('jl,eilkc->eijkc', D, X), np.einsum('kl,eijlc->eijkc', D, X)]
    J = np.stack(d, axis=-1).reshape(len(X), q**3, 3, 3); det = np.linalg.det(J)
    sj = det/np.prod(np.linalg.norm(J, axis=2), axis=-1)
    corners = X[:, [0, -1]][:, :, [0, -1]][:, :, :, [0, -1]].reshape(len(X), 8, 3)
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    emin = min(float(np.linalg.norm(corners[:, i]-corners[:, j], axis=1).min()) for i, j in edges)
    gll = np.diff(X[..., 0], axis=1); gll = np.sqrt(np.diff(X[..., 0], axis=1)**2+np.diff(X[..., 1], axis=1)**2)
    gll2 = np.sqrt(np.diff(X[..., 0], axis=2)**2+np.diff(X[..., 1], axis=2)**2)
    return dict(min_det=float(det.min()), valid=bool(det.min() > 0), min_scaled_jacobian=float(sj.min()),
                max_det_ratio=float((det.max(axis=1)/det.min(axis=1)).max()), min_edge_m=emin,
                min_inplane_gll_spacing_m=float(min(gll.min(), gll2.min())))


def case(P, R, off, pm, adapt=False):
    from traxis.config import Material
    from traxis.conforming_bond import load_bond
    from traxis.pzt_receiver import DiskGeometry
    from traxis.rim_patch import build_mesh, host_system
    from traxis.sparse_pzt import SparseCoupledSlab, build_body
    from traxis.randomizer import adaptive_n_out
    patch = dict(c=C, R=R, P=P, n_in=2, n_out=2, grade=1.5, disk_offset=None if off == (0., 0.) else off)
    if adapt: patch['n_out'] = adaptive_n_out(patch)
    mesh = build_mesh(L, H, TH, [patch]); out = dict(P_m=P, R_m=R, offset_m=list(off), n_out=patch['n_out'], **quality(mesh))
    if not out['valid']: return out
    geom = DiskGeometry((C[0]+off[0], C[1]+off[1]), R, .0002, 'top', 1); n = 3*len(mesh.points); fixed = np.zeros(n, bool)
    try:
        b = build_body(mesh, patch, geom, 'full', pm, z_order=3, electrical='open', fixed=fixed, first_dof=n)
        bb = build_body(mesh, patch, geom, 'full', pm, z_order=3, electrical='open', fixed=fixed, first_dof=n, bond=load_bond(log=None))
        out['body_builds'] = True; out['bonded_face_area_rel'] = bb.report['bond']['bonded_face_area_m2']/(np.pi*R*R)
    except ValueError as e:
        out['body_builds'] = False; out['body_error'] = str(e); return out
    base, _, info = host_system(mesh, Material(), power_iterations=200); out['host_dt_s'] = info['host_dt_s']
    slab = SparseCoupledSlab(base, fixed, [b], np.zeros(n), iterations=(50, 64)); out['coupled_dt_s'] = slab.stable_dt(200)
    return out


def main():
    """Fixed C2 layout at P = 5 and 7.5 mm, then the adaptive outer-ring rule at P = 5 mm. Every dt is judged against
    the NOMINAL C2 patch (P = 5 mm, R = 3.5 mm, centred)."""
    from traxis.material_config import pzt_material
    pm = pzt_material()[0]; DOCS.mkdir(parents=True, exist_ok=True); res = dict(criteria=dict(min_scaled_jacobian=SJ_MIN, dt_fraction=DT_FRAC))
    offsets = [(sx*OFF, sy*OFF) for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1))]
    c2 = case(.005, R0, (0., 0.), pm); res['nominal_C2'] = c2; ref = c2['host_dt_s']
    for label, P, adapt in (('fixed P=5mm', .005, False), ('fixed P=7.5mm', .0075, False), ('adaptive n_out, P=5mm', .005, True)):
        t0 = time.perf_counter(); nominal = case(P, R0, (0., 0.), pm, adapt); rows = []
        for R, off in itertools.product((.9*R0, 1.1*R0), offsets):
            r = case(P, R, off, pm, adapt); r['dt_over_C2_nominal'] = r.get('host_dt_s', 0)/ref
            r['pass'] = bool(r['valid'] and r.get('body_builds') and r['min_scaled_jacobian'] >= SJ_MIN and r['dt_over_C2_nominal'] >= DT_FRAC)
            rows.append(r); print(label, R, off, {k: r.get(k) for k in ('n_out', 'min_scaled_jacobian', 'min_edge_m', 'host_dt_s', 'dt_over_C2_nominal', 'pass')}, flush=True)
        nominal['dt_over_C2_nominal'] = nominal['host_dt_s']/ref
        res[label] = dict(nominal=nominal, extremes=rows, all_pass=all(r['pass'] for r in rows), wall_s=time.perf_counter()-t0)
        print(label, 'nominal', {k: nominal.get(k) for k in ('n_out', 'min_scaled_jacobian', 'min_edge_m', 'host_dt_s', 'dt_over_C2_nominal')}, 'all pass', res[label]['all_pass'], flush=True)
    (DOCS/'patch_extremes.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
