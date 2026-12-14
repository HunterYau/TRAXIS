"""8-PZT full-plate Q5 model (healthy, shared-mesh defect variant, and the P2 half model).

Plate: aluminium 500 x 500 x 3.175 mm, all edges free (configs/materials/aluminum-plate.json, as C-D/C-H).
PZTs (plate coordinates, mm): P1 (40, 40), P2 (250, 40), P3 (460, 40), P4 (460, 250), P5 (460, 460), P6 (250, 460),
P7 (40, 460), P8 (40, 250). Each one as in C-D/C-H: disk R 3.5 mm x 0.2 mm on the top face, Q5 x Q3 conforming body on
the rim-aligned C2 patch (P 5 mm, n_in 2, n_out 2, grade 1.5), 30 um salol spring bond (eta 0.02 centred dashpot at
175 kHz). PZT material: SM412-fitted v2 by default (`material=`; C-D/C-H used NCE51).
Mesh: coarse h 2.5 mm Q5, 2 Q5 elements through the thickness with a flat interface at z = 1.5 mm in every variant
(the C-D/C-H interface: the recess floor), so the symmetric healthy mesh and the shared defect mesh agree outside the
recess patch.

Variants
  'healthy'         symmetric mesh, no recess patch (maps onto itself under the 8 symmetries of the square).
  'healthy-shared'  the defect's mesh (recess patch at the test recess), all elements kept.
  'defect'          the same mesh, recess elements dropped (their private nodes inert and fixed), as C-D.
Frames
  'full'            model coordinates = plate coordinates; no symmetry constraint.
  'half-x250'       half model about the plate's x = 250 mm mirror, built in a rotated frame so that the mirror is the
                    model's y = 0 plane (the plane the existing half bodies and host constraint use):
                    model (x', y') = (y, 250 mm - x), proper rotation; kept y' > 0, i.e. plate x < 250 mm.
                    P2 and P6 are half bodies on the plane; P1, P7, P8 are full bodies; P3, P4, P5 are mirror images.
Channels are always reported in P1..P8 order (`ids` gives the body order, which is P order).
"""
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

LX = LY = .500
TH = .003175
PZT_CENTERS = {'P1': (.040, .040), 'P2': (.250, .040), 'P3': (.460, .040), 'P4': (.460, .250),
               'P5': (.460, .460), 'P6': (.250, .460), 'P7': (.040, .460), 'P8': (.040, .250)}
IDS = tuple(PZT_CENTERS)
RPZT, TPZT = .0035, .0002
INTERFACE_Z = .0015
MESH = dict(h=.0025, pzt=dict(P=.005, n_in=2, n_out=2, grade=1.5), recess=dict(P=.0175, n_in=3, n_out=4))   # coarse, as C-D/C-H
RECESS_TEST = dict(center_m=(.180, .300), radius_m=.015, depth_m=.0015, face='bottom',
                   tolerance=dict(depth_m=1e-4, diameter_m=1e-4, status='provisional (configs/randomizer.json)', built='nominal'))
BOND = dict(thickness_m=30e-6, loss_factor=.02, damper=True, reference_frequency_hz=175e3)
PZT_MATERIAL = 'sm412-fitted'
ORDER = 5
FRAMES = ('full', 'half-x250')
VARIANTS = ('healthy', 'healthy-shared', 'defect')
CENTER = np.array([LX/2, LY/2])
# the 8 symmetries of the square about (250, 250) mm: p' = C + A (p - C)
SYMMETRIES = {'identity': ((1, 0), (0, 1)), 'rot90': ((0, -1), (1, 0)), 'rot180': ((-1, 0), (0, -1)), 'rot270': ((0, 1), (-1, 0)),
              'mirror x=250': ((-1, 0), (0, 1)), 'mirror y=250': ((1, 0), (0, -1)), 'mirror diagonal y=x': ((0, 1), (1, 0)),
              'mirror anti-diagonal': ((0, -1), (-1, 0))}


def model_xy(p, frame):
    p = np.asarray(p, float)
    if frame == 'full': return p.copy()
    if frame == 'half-x250': return np.stack([p[..., 1], LX/2-p[..., 0]], axis=-1)
    raise ValueError(frame)


def plate_xy(q, frame):
    q = np.asarray(q, float)
    if frame == 'full': return q.copy()
    if frame == 'half-x250': return np.stack([LX/2-q[..., 1], q[..., 0]], axis=-1)
    raise ValueError(frame)


def symmetry_map(name, p):
    A = np.array(SYMMETRIES[name], float); p = np.asarray(p, float)
    return CENTER+(p-CENTER)@A.T


def pzt_permutation(name):
    """PZT id -> image id under the symmetry (exact on the layout)."""
    out = {}
    for k, c in PZT_CENTERS.items():
        q = symmetry_map(name, c); hit = [j for j, d in PZT_CENTERS.items() if np.allclose(d, q, atol=1e-12)]
        if len(hit) != 1: raise ValueError(f'{name}: {k} has no image PZT')
        out[k] = hit[0]
    return out


def layout(frame='full'):
    """PZTs in the model, in P order: id, plate centre, model centre, body quadrant."""
    rows = []
    for k, c in PZT_CENTERS.items():
        m = model_xy(c, frame)
        if frame == 'half-x250':
            if m[1] < -1e-12: continue
            quad = 'half' if abs(m[1]) < 1e-12 else 'full'
            if quad == 'half': m[1] = 0.
        else: quad = 'full'
        rows.append(dict(id=k, plate_center_m=list(c), model_center_m=[float(m[0]), float(m[1])], quadrant=quad))
    return rows


def _gll():
    from traxis.layout_slab import _gll
    return _gll()


def _aligned(c, P, h, origin, name):
    s = int(round(2*P/h))
    if abs(s*h-2*P) > 1e-12 or s % 2: raise ValueError(f'{name}: patch side must be an even number of grid cells')
    for k in (0, 1):
        v = c[k]-P-origin[k]
        if abs(round(v/h)*h-v) > 1e-12: raise ValueError(f'{name}: patch not grid aligned')
    return s


def build_mesh(variant='healthy', frame='full', m=None, recess=None, interface_z=None):
    """Mesh namespace (points, elements, X, layer, recess_elements, patches, ...) as traxis.layout_slab.build_mesh, for
    the whole plate ('full') or the half model ('half-x250', model frame). Recess patch only for 'healthy-shared' and
    'defect' (the same mesh)."""
    from traxis import recess_slab, rim_patch
    m = MESH if m is None else m; recess = RECESS_TEST if recess is None else recess
    interface_z = INTERFACE_Z if interface_z is None else interface_z
    if variant not in VARIANTS or frame not in FRAMES: raise ValueError((variant, frame))
    with_recess = variant != 'healthy'
    if with_recess and frame != 'full': raise ValueError('the half model is for the healthy plate only')
    h = m['h']; g = _gll(); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij'))
    origin = (0., 0.) if frame == 'full' else (0., -LX/2); Lx, Ly = (LX, LY) if frame == 'full' else (LY, LX)
    keep = (lambda xy: True) if frame == 'full' else (lambda xy: xy[1] > 0)
    nx, ny = int(round(Lx/h)), int(round(Ly/h))
    if abs(nx*h-Lx) > 1e-12 or abs(ny*h-Ly) > 1e-12: raise ValueError('domain must be a multiple of h')
    quads, boxes, patches = [], [], []

    def add(qs, c, P):
        lo, hi = np.asarray(c, float)-P, np.asarray(c, float)+P; boxes.append((lo, hi))
        if lo[0] < origin[0]-1e-12 or lo[1] < origin[1]-1e-12 or hi[0] > origin[0]+Lx+1e-12 or hi[1] > origin[1]+Ly+1e-12:
            raise ValueError('patch outside the domain')
        for q in qs:
            if keep(q.mean(axis=0)): quads.append(q)
    for k, c in PZT_CENTERS.items():                           # all 8 patches (the half model keeps the y' > 0 quads)
        c = model_xy(c, frame); p = dict(c=(float(c[0]), float(c[1])), R=RPZT, **m['pzt']); s = _aligned(p['c'], p['P'], h, origin, k)
        add(rim_patch.patch_quads(p['c'], p['R'], p['P'], s, p['n_in'], p['n_out'], p.get('grade', 1.)), p['c'], p['P']); patches.append(dict(p, id=k))
    rec = None
    if with_recess:
        c = model_xy(recess['center_m'], frame); rec = dict(c=(float(c[0]), float(c[1])), R=recess['radius_m'], depth=recess['depth_m'], **m['recess'])
        s = _aligned(rec['c'], rec['P'], h, origin, 'recess patch')
        add(recess_slab.patch_quads(rec['c'], rec['R'], rec['P'], s, rec['n_in'], rec['n_out'], ORDER, rec.get('a_frac', .55)), rec['c'], rec['P'])
    for a in range(len(boxes)):
        for b in range(a+1, len(boxes)):
            if np.all(boxes[a][0] < boxes[b][1]) and np.all(boxes[b][0] < boxes[a][1]): raise ValueError('patches overlap')
    blo = np.array([b[0] for b in boxes]); bhi = np.array([b[1] for b in boxes])
    for i in range(nx):
        for j in range(ny):
            mm = np.array([origin[0]+(i+.5)*h, origin[1]+(j+.5)*h])
            if np.any(np.all(mm > blo, axis=1) & np.all(mm < bhi, axis=1)) or not keep(mm): continue
            quads.append(np.c_[origin[0]+i*h+h*U, origin[1]+j*h+h*V])
    quads = np.array(quads); T = TH; zi = float(interface_z)
    if rec is not None and abs(zi-rec['depth']) > 1e-15: raise ValueError('flat interface must be at the recess floor')
    X = np.empty((2*len(quads), len(U)*len(g), 3)); layer = np.tile([0, 1], len(quads))
    for e, q in enumerate(quads):
        for k, (lo, hi) in enumerate(((0., zi), (zi, T))):
            z = lo+(hi-lo)*g; X[2*e+k] = np.c_[np.repeat(q, len(z), axis=0), np.tile(z, len(q))]
    del quads
    key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); del key
    points = X.reshape(-1, 3)[first]; elements = inv.reshape(len(X), -1).astype(np.int64); del inv, first
    if len(cKDTree(points).query_pairs(1e-9)): raise ArithmeticError('near-duplicate nodes: mesh not conforming')
    rflag = np.zeros(len(X), bool)
    if rec is not None:
        cen = X[:, :, :2].mean(axis=1); rflag = (layer == 0) & (np.linalg.norm(cen-np.asarray(rec['c']), axis=1) < rec['R'])
    return SimpleNamespace(points=points, elements=elements, X=X, h=h, thickness=T, Lx=Lx, Ly=Ly, order=ORDER, layer=layer,
                           interface_z=zi, recess=rec, recess_elements=rflag, patches=patches, full_width=frame == 'full',
                           frame=frame, variant=variant, origin=origin)


def config(variant='healthy', frame='full', transmitter='P1', material=PZT_MATERIAL, body_mass='lumped'):
    lay = layout(frame)
    if transmitter not in [r['id'] for r in lay]: raise ValueError(f'{transmitter} is not in the {frame} model')
    defect = variant == 'defect'
    return dict(model='q5-8pzt', variant=variant, defect=defect, frame=frame,
                plate=dict(Lx_m=LX, Ly_m=LY, thickness_m=TH, edges='free', material_file='configs/materials/aluminum-plate.json'),
                frame_note=('model = plate coordinates' if frame == 'full' else
                            "half model about plate x = 250 mm: model (x', y') = (y, 0.25 m - x), kept y' > 0 (plate x < 250 mm), "
                            "u_y' = 0 on y' = 0 (u_x = 0 on the mirror)"),
                pzts=[dict(r, radius_m=RPZT, thickness_m=TPZT, face='top', poling_sign=1, electrical='voltage' if r['id'] == transmitter else 'open')
                      for r in lay],
                pzt_id_to_position_m={k: list(v) for k, v in PZT_CENTERS.items()}, channel_order=list(IDS),
                transmitter=transmitter, pzt_material=material, pzt_body_mass=body_mass, pzt_body=dict(order_xy=ORDER, z_order=3),
                bond=BOND, pzt_damper=None, frame_absorber=None,
                recess=(dict(RECESS_TEST, center_m=list(RECESS_TEST['center_m'])) if variant != 'healthy' else None),
                interface_z_m=INTERFACE_Z,
                mesh_parameters=dict(h_m=MESH['h'], pzt_patch=MESH['pzt'], recess_patch=MESH['recess'] if variant != 'healthy' else None, order=ORDER),
                source=dict(actuator=transmitter, waveform='unit impulse (1 V) at step 0, t = 0', amplitude_v=1.))


def build_cpu(variant='healthy', frame='full', transmitter='P1', material=PZT_MATERIAL, body_mass='lumped', mesh=None, bodies=True):
    """Mesh, element subset, constraints, PZT bodies (P order) on the CPU. mesh= reuses a mesh of the same variant/frame."""
    from traxis.conforming_bond import load_bond
    from traxis.material_config import plate_material, pzt_material
    from traxis.pzt_receiver import DiskGeometry
    from traxis.sparse_pzt import build_body
    cfg = config(variant, frame, transmitter, material, body_mass)
    if mesh is None: mesh = build_mesh('healthy-shared' if variant == 'defect' else variant, frame)
    elif (mesh.variant, mesh.frame) != ('healthy-shared' if variant == 'defect' else variant, frame): raise ValueError('mesh of another variant/frame')
    keep = ~mesh.recess_elements if cfg['defect'] else np.ones(len(mesh.elements), bool); ns = len(mesh.points)
    used = np.zeros(ns, bool); used[mesh.elements[keep].ravel()] = True; inert = ~used
    fixed = np.zeros(3*ns, bool); fixed[np.tile(inert, 3)] = True
    if frame != 'full': fixed[ns+np.flatnonzero(abs(mesh.points[:, 1]) < 1e-12)] = True
    hm, hlog = plate_material(); pm, plog = pzt_material(material); bond = load_bond(log=None, **BOND)
    out = SimpleNamespace(name=f'{variant}/{frame}/{transmitter}', cfg=cfg, mesh=mesh, keep=keep, fixed=fixed, inert=inert, hm=hm, hlog=hlog,
                          pm=pm, plog=plog, bond=bond, bodies=[], ids=[p['id'] for p in cfg['pzts']], eta=np.zeros(3*ns))
    if not bodies: return out
    first = 3*ns; pat = {p['id']: p for p in mesh.patches}
    for p in cfg['pzts']:
        b = build_body(mesh, pat[p['id']], DiskGeometry(tuple(p['model_center_m']), RPZT, TPZT, 'top', 1), p['quadrant'], pm, z_order=3,
                       electrical=p['electrical'], fixed=fixed, first_dof=first, bond=bond, body_mass=body_mass)
        out.bodies.append(b); first = b.next_dof
    return out


def _sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        if isinstance(a, (dict, list, tuple, str, int, float, bool)) or a is None: h.update(json.dumps(a, sort_keys=True, default=str).encode())
        else: a = np.ascontiguousarray(a); h.update(str((a.dtype.str, a.shape)).encode()); h.update(a.tobytes())
    return h.hexdigest()


def hashes(b):
    """Component hashes (the C-D/C-H D-report set)."""
    body = []
    for x in b.bodies:
        for A in (x.K, x.M, x.B, x.D, x.C):
            body += ['none'] if A is None else [A.data, A.indices, A.indptr, list(A.shape)]
        body += [np.asarray(x.g), np.array([x.cap]), np.asarray(x.gmap), np.asarray(x.tied), x.electrical]
    pm = b.pm; c = b.cfg
    return dict(mesh_nodes=_sha(b.mesh.points), all_elements=_sha(b.mesh.elements), elements_kept=_sha(b.mesh.elements[b.keep], b.keep),
                recess_elements=_sha(b.mesh.recess_elements), constraints=_sha(b.fixed), pzt_bodies=_sha(*body), bond=_sha(vars(b.bond)),
                material=_sha(b.hlog['young_pa'], b.hlog['poisson'], b.hlog['density_kg_m3'], pm.compliance_E_m2_n, pm.d_c_n,
                              pm.permittivity_T_f_m, pm.density_kg_m3),
                source_physical=_sha(c['transmitter'], [p['electrical'] for p in c['pzts']], c['source'], PZT_CENTERS[c['transmitter']], RPZT, TPZT),
                source_discrete=_sha(b.bodies[b.ids.index(c['transmitter'])].g) if b.bodies else None,
                damping=_sha(b.eta), config=_sha(c))


def host_and_solver(b, solver_config=None):
    """GPU: layout_slab.host_system (deterministic, no symmetry plane on the full plate) + traxis.q5_solver.CoupledSolver
    with the adopted defaults. Returns (solver, host info)."""
    import gc
    import cupy as cp
    from traxis.layout_slab import host_system
    from traxis.q5_solver import CoupledSolver, SolverConfig
    cfg = solver_config or SolverConfig()
    base, fixed, info = host_system(b.mesh, b.hm, defect=b.cfg['defect'], deterministic=True, symmetry_y0=b.cfg['frame'] != 'full')
    if not np.array_equal(fixed, b.fixed): raise RuntimeError(f'{b.name}: host_system constraints differ from the builder\'s')
    solver = CoupledSolver(cfg, base, fixed, b.bodies, b.eta, mesh=b.mesh, material=b.hm, defect=b.cfg['defect'])
    gc.collect(); cp.get_default_memory_pool().free_all_blocks()
    return solver, info


def engine_receivers(b):
    """Receiver order the engine needs (non-actuators, then the actuator) and the map to P1..P8 order."""
    act = b.ids.index(b.cfg['transmitter']); rec = [i for i in range(len(b.ids)) if i != act]+[act]
    return rec, [b.ids[i] for i in rec]
