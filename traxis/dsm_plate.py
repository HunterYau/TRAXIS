"""Dataset-method (DSM) test plate: square aluminium plate with SM412 PZTs and any number of identical round bottom recesses
on ONE shared mesh (NEW research module; nothing in the production path imports it).

It generalises traxis.q5_plate8 (unchanged) from the fixed 500 mm / 8-PZT / one-recess layout to:
  - any square plate side L (a multiple of h), all edges free;
  - any PZT set (same model as q5_plate8: SM412-fitted v2 disk R 3.5 mm x 0.2 mm on the top face, Q5 x Q3 conforming
    body on the rim-aligned C2 patch P 5 mm / n_in 2 / n_out 2 / grade 1.5, 30 um salol spring bond, eta 0.02 at 175 kHz);
  - several recess patches (recess_slab O-grid, conforming circle), all present in the shared mesh;
  - a flat layer interface at the recess floor everywhere (as q5_plate8: interface z = recess depth).
The physics is that of q5_plate8 / Stage A-B (same builders: rim_patch, recess_slab, sparse_pzt.build_body,
conforming_bond, material_config); only the geometry parameters differ.

Variants on one mesh (`build_mesh(..., recesses=[...])`):
  healthy   every element kept (`removed=()`)
  defect    the elements of the recesses in `removed` dropped (their private nodes inert and fixed), as q5_plate8 'defect'.
The symmetric healthy mesh (no recess patches) is `build_mesh(..., recesses=[])`.
"""
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from traxis.q5_plate8 import BOND, ORDER, PZT_MATERIAL, RPZT, TH, TPZT

H = .0025
PZT_PATCH = dict(P=.005, n_in=2, n_out=2, grade=1.5)


def _gll():
    from traxis.layout_slab import _gll
    return _gll()


def _aligned(c, P, h, name):
    s = int(round(2*P/h))
    if abs(s*h-2*P) > 1e-12 or s % 2: raise ValueError(f'{name}: patch side must be an even number of grid cells')
    for k in (0, 1):
        v = c[k]-P
        if abs(round(v/h)*h-v) > 1e-12: raise ValueError(f'{name}: patch not grid aligned')
    return s


def build_mesh(L, pzts, recesses=(), *, h=H, interface_z, T=TH):
    """pzts: dict id -> (x, y) [m]; recesses: list of dict(id, c=(x, y), R, depth, P, n_in, n_out[, a_frac]) (identical
    depth = interface_z). Returns a namespace like q5_plate8.build_mesh (frame 'full') plus recess_flags {id: bool per
    element} and recess_elements (all False until select_defect)."""
    from traxis import recess_slab, rim_patch
    g = _gll(); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij'))
    Lx, Ly = (float(L), float(L)) if np.isscalar(L) else (float(L[0]), float(L[1]))      # rectangle: Stage 5 test plates
    n, ny = int(round(Lx/h)), int(round(Ly/h))
    if abs(n*h-Lx) > 1e-12 or abs(ny*h-Ly) > 1e-12: raise ValueError('plate sides must be multiples of h')
    quads, boxes, patches, recs = [], [], [], []

    def add(qs, c, P):
        lo, hi = np.asarray(c, float)-P, np.asarray(c, float)+P; boxes.append((lo, hi))
        if lo.min() < -1e-12 or hi[0] > Lx+1e-12 or hi[1] > Ly+1e-12: raise ValueError('patch outside the plate')
        quads.extend(qs)
    for k, c in pzts.items():
        p = dict(c=(float(c[0]), float(c[1])), R=RPZT, **PZT_PATCH); s = _aligned(p['c'], p['P'], h, k)
        add(rim_patch.patch_quads(p['c'], p['R'], p['P'], s, p['n_in'], p['n_out'], p.get('grade', 1.)), p['c'], p['P']); patches.append(dict(p, id=k))
    for r in recesses:
        if abs(r['depth']-interface_z) > 1e-15: raise ValueError('flat interface must be at the recess floor (identical recesses)')
        rec = dict(r, c=(float(r['c'][0]), float(r['c'][1]))); s = _aligned(rec['c'], rec['P'], h, f"recess {r['id']}")
        add(recess_slab.patch_quads(rec['c'], rec['R'], rec['P'], s, rec['n_in'], rec['n_out'], ORDER, rec.get('a_frac', .55)), rec['c'], rec['P'])
        recs.append(rec)
    for a in range(len(boxes)):
        for b in range(a+1, len(boxes)):
            if np.all(boxes[a][0] < boxes[b][1]) and np.all(boxes[b][0] < boxes[a][1]): raise ValueError('patches overlap')
    blo = np.array([b[0] for b in boxes]).reshape(-1, 2); bhi = np.array([b[1] for b in boxes]).reshape(-1, 2)
    for i in range(n):
        for j in range(ny):
            mm = np.array([(i+.5)*h, (j+.5)*h])
            if len(blo) and np.any(np.all(mm > blo, axis=1) & np.all(mm < bhi, axis=1)): continue
            quads.append(np.c_[i*h+h*U, j*h+h*V])
    quads = np.array(quads); zi = float(interface_z)
    X = np.empty((2*len(quads), len(U)*len(g), 3)); layer = np.tile([0, 1], len(quads))
    for e, q in enumerate(quads):
        for k, (lo, hi) in enumerate(((0., zi), (zi, T))):
            z = lo+(hi-lo)*g; X[2*e+k] = np.c_[np.repeat(q, len(z), axis=0), np.tile(z, len(q))]
    del quads
    key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); del key
    points = X.reshape(-1, 3)[first]; elements = inv.reshape(len(X), -1).astype(np.int64); del inv, first
    if len(cKDTree(points).query_pairs(1e-9)): raise ArithmeticError('near-duplicate nodes: mesh not conforming')
    cen = X[:, :, :2].mean(axis=1); flags = {}
    for r in recs: flags[r['id']] = (layer == 0) & (np.linalg.norm(cen-np.asarray(r['c']), axis=1) < r['R'])
    return SimpleNamespace(points=points, elements=elements, X=X, h=h, thickness=T, Lx=Lx, Ly=Ly, order=ORDER, layer=layer, interface_z=zi,
                           recesses=recs, recess_flags=flags, recess_elements=np.zeros(len(X), bool), patches=patches, full_width=True,
                           frame='full', variant='shared' if recs else 'healthy', origin=(0., 0.), pzt_centers=dict(pzts))


def select_defect(mesh, removed):
    """Set mesh.recess_elements to the union of the removed recesses' elements (in place); returns it."""
    f = np.zeros(len(mesh.elements), bool)
    for k in removed: f |= mesh.recess_flags[k]
    mesh.recess_elements = f; mesh.removed = tuple(removed); return f


def config(mesh, transmitter, removed=(), material=PZT_MATERIAL, body_mass='lumped', bond_m=None):
    ids = list(mesh.pzt_centers)
    if transmitter not in ids: raise ValueError(f'{transmitter} is not a PZT of this plate')
    own = {} if bond_m is None else dict(bond_thickness_m={k: float(bond_m[k]) for k in ids})          # only written when given: the old config stays as it was
    return dict(model='dsm-plate', removed=list(removed), defect=bool(removed),
                plate=dict(L_m=mesh.Lx, **({} if mesh.Ly == mesh.Lx else dict(Ly_m=mesh.Ly)), thickness_m=mesh.thickness, edges='free', material_file='configs/materials/aluminum-plate.json'),
                pzts=[dict(id=k, plate_center_m=list(mesh.pzt_centers[k]), model_center_m=list(mesh.pzt_centers[k]), quadrant='full',
                           radius_m=RPZT, thickness_m=TPZT, face='top', poling_sign=1, electrical='voltage' if k == transmitter else 'open')
                      for k in ids],
                pzt_id_to_position_m={k: list(v) for k, v in mesh.pzt_centers.items()}, channel_order=ids, transmitter=transmitter,
                pzt_material=material, pzt_body_mass=body_mass, pzt_body=dict(order_xy=ORDER, z_order=3), bond=BOND, **own,
                recesses=[dict(id=r['id'], center_m=list(r['c']), radius_m=r['R'], depth_m=r['depth'], face='bottom', patch=dict(P=r['P'], n_in=r['n_in'],
                          n_out=r['n_out'], a_frac=r.get('a_frac', .55)), built='nominal') for r in mesh.recesses],
                interface_z_m=mesh.interface_z, mesh_parameters=dict(h_m=mesh.h, pzt_patch=PZT_PATCH, order=ORDER),
                source=dict(actuator=transmitter, waveform='unit impulse (1 V) at step 0, t = 0', amplitude_v=1.))


def frame_eta4(points, L, width, cmax=5400.):
    """L: side or (Lx, Ly)."""
    """Mass-proportional absorbing frame on all four edges (Stage 5 test plates only; the validation plate has free edges):
    eta = eta_max s^3, eta_max = 9 cmax 4 / width (the layout_slab.frame_eta profile)."""
    Lx, Ly = (L, L) if np.isscalar(L) else L
    p = points; d = np.maximum.reduce([width-p[:, 0], p[:, 0]-(Lx-width), width-p[:, 1], p[:, 1]-(Ly-width)])
    s = np.clip(d/width, 0, 1); return np.tile(9*cmax*4/width*s**3, 3)


def build_cpu(mesh, transmitter, removed=(), material=PZT_MATERIAL, body_mass='lumped', frame=None, bond_m=None):
    """Element subset, constraints and PZT bodies (in mesh.pzt_centers order) on the CPU, as q5_plate8.build_cpu (frame full).
    bond_m: None (30 um under every PZT) or {id: glue thickness in m} for every PZT; everything else of the bond is unchanged."""
    from traxis.conforming_bond import load_bond
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.sparse_pzt import build_body
    if bond_m is not None and set(bond_m) != set(mesh.pzt_centers): raise ValueError('bond_m needs one thickness for every PZT')
    select_defect(mesh, removed); cfg = config(mesh, transmitter, removed, material, body_mass, bond_m)
    keep = ~mesh.recess_elements; ns = len(mesh.points)
    used = np.zeros(ns, bool); used[mesh.elements[keep].ravel()] = True; inert = ~used
    fixed = np.zeros(3*ns, bool); fixed[np.tile(inert, 3)] = True
    hm, hlog = plate_material(); pm, plog = pzt_material(material); bond = load_bond(log=None, **BOND)
    out = SimpleNamespace(name=f'{"+".join(removed) or "healthy"}/{transmitter}', cfg=cfg, mesh=mesh, keep=keep, fixed=fixed, inert=inert, hm=hm,
                          hlog=hlog, pm=pm, plog=plog, bond=bond, bodies=[], ids=[p['id'] for p in cfg['pzts']],
                          eta=np.zeros(3*ns) if frame is None else frame_eta4(mesh.points, (mesh.Lx, mesh.Ly), frame))
    if frame is not None: cfg['plate']['edges'] = f'absorbing frame {frame*1e3:g} mm (test plate)'
    first = 3*ns; pat = {p['id']: p for p in mesh.patches}
    for p in cfg['pzts']:
        b = build_body(mesh, pat[p['id']], DiskGeometry(tuple(p['model_center_m']), RPZT, TPZT, 'top', 1), 'full', pm, z_order=3,
                       electrical=p['electrical'], fixed=fixed, first_dof=first, body_mass=body_mass,
                       bond=bond if bond_m is None else load_bond(log=None, **dict(BOND, thickness_m=float(bond_m[p['id']]))))
        out.bodies.append(b); first = b.next_dof
    return out


def host_and_solver(b, solver_config):
    """GPU host operator (deterministic, no symmetry plane) + CoupledSolver, as q5_plate8.host_and_solver.
    Host-memory only difference: CuPy's pinned staging pool is disabled for the process (cupy otherwise keeps pinned host
    blocks as large as the largest host-to-device copy: ~3-5 GB of resident RAM on the 500 mm plate). Copies stay bitwise
    identical; the computed values are unchanged."""
    import gc
    import cupy as cp
    cp.cuda.set_pinned_memory_allocator(None)
    from traxis.layout_slab import host_system
    from traxis.q5_solver import CoupledSolver
    base, fixed, info = host_system(b.mesh, b.hm, defect=bool(b.cfg['removed']), deterministic=True, symmetry_y0=False)
    if not np.array_equal(fixed, b.fixed): raise RuntimeError(f'{b.name}: host_system constraints differ from the builder\'s')
    solver = CoupledSolver(solver_config, base, fixed, b.bodies, b.eta, mesh=b.mesh, material=b.hm, defect=bool(b.cfg['removed']))
    gc.collect(); cp.get_default_memory_pool().free_all_blocks(); cp.get_default_pinned_memory_pool().free_all_blocks()
    return solver, info


def surface_ring_nodes(mesh, centre, radii, half_width):
    """Plate nodes on the top (z = T) and bottom (z = 0) faces with | |xy - centre| - rho | <= half_width for any rho in radii,
    outside every recess circle (healthy maps are recorded where the plate is intact in every variant)."""
    p = mesh.points; T = mesh.thickness; r = np.linalg.norm(p[:, :2]-np.asarray(centre, float), axis=1)
    face = (abs(p[:, 2]-T) < 1e-12) | (abs(p[:, 2]) < 1e-12)
    band = np.zeros(len(p), bool)
    for rho in radii: band |= abs(r-rho) <= half_width
    for rc in mesh.recesses: band &= np.linalg.norm(p[:, :2]-np.asarray(rc['c']), axis=1) > rc['R']+1e-9
    return np.flatnonzero(face & band)
