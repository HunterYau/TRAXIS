"""Reduced 3-D PZT -> recess -> PZT layout slab (new module, Step 5).

Half symmetry about y = 0: domain [0, Lx] x [0, Ly] x [0, T], u_y = 0 on y = 0, all other faces free (an absorbing
frame is the caller's eta). In-plane: uniform h grid of Q5 cells, except
  * PZT rim patches (traxis.rim_patch.patch_quads: disk-in-square O-grid, rim circle on element edges), centred on
    y = 0, so the PZT bodies are 'half' bodies built by traxis.sparse_pzt.build_body unchanged;
  * one recess patch (traxis.recess_slab.patch_quads: quintic circle r = R on element edges), centred on y = 0.
Every patch square is grid aligned with an even number of cells per side, so its boundary nodes are the grid's GLL nodes.
Through the thickness: 2 Q5 elements with a FLAT layer interface at z = interface_z (default: the recess depth, as in
Steps 1b/3: the recess floor is an element face; the recess is on the bottom face, 0 <= z <= depth).
Healthy and defect plates share this mesh: `recess_elements` marks the bottom-layer elements inside the circle; the
defect operator drops them (their private nodes become inert and fixed), the healthy one keeps them as aluminium.
The mesh namespace carries points, elements, X, h, thickness (what rim_patch / sparse_pzt need).
"""
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

ORDER = 5


def _gll():
    from traxis.tensor_hex import line_rule
    return (line_rule(ORDER)[0]+1)/2


def _aligned(c, P, h, name):
    s = int(round(2*P/h))
    if abs(s*h-2*P) > 1e-12 or s % 2: raise ValueError(f'{name}: patch side must be an even number of grid cells')
    for k in (0, 1):
        if abs(round((c[k]-P)/h)*h-(c[k]-P)) > 1e-12: raise ValueError(f'{name}: patch not grid aligned')
    if abs(c[1]) > 1e-15: raise ValueError(f'{name}: patch must be centred on the symmetry plane y = 0')
    return s


def build_mesh(Lx, Ly, h, thickness, *, pzt_patches=(), recess=None, interface_z=None):
    """pzt_patches: rim-patch dicts (c=(x, 0), R, P, n_in, n_out, grade); recess: dict(c=(x, 0), R, depth, P, n_in, n_out
    [, a_frac]) or None. interface_z: flat layer interface height (default recess depth, or T/2 without a recess)."""
    from traxis import recess_slab, rim_patch
    g = _gll(); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij'))
    nx, ny = int(round(Lx/h)), int(round(Ly/h))
    if abs(nx*h-Lx) > 1e-12 or abs(ny*h-Ly) > 1e-12: raise ValueError('domain must be a multiple of h')
    quads, boxes = [], []

    def add(qs, c, P):
        boxes.append((np.asarray(c, float)-P, np.asarray(c, float)+P))
        if boxes[-1][0][0] < 0 or boxes[-1][1][0] > Lx or boxes[-1][1][1] > Ly: raise ValueError('patch outside the domain')
        for q in qs:
            m = q.mean(axis=0)
            if m[1] > 0: quads.append(q)
    for p in pzt_patches:
        s = _aligned(p['c'], p['P'], h, 'PZT patch')
        add(rim_patch.patch_quads(p['c'], p['R'], p['P'], s, p['n_in'], p['n_out'], p.get('grade', 1.), disk_offset=p.get('disk_offset')), p['c'], p['P'])
    if recess is not None:
        s = _aligned(recess['c'], recess['P'], h, 'recess patch')
        add(recess_slab.patch_quads(recess['c'], recess['R'], recess['P'], s, recess['n_in'], recess['n_out'], ORDER, recess.get('a_frac', .55)),
            recess['c'], recess['P'])
    for a in range(len(boxes)):
        for b in range(a+1, len(boxes)):
            if np.all(boxes[a][0] < boxes[b][1]) and np.all(boxes[b][0] < boxes[a][1]): raise ValueError('patches overlap')
    for i in range(nx):
        for j in range(ny):
            m = np.array([(i+.5)*h, (j+.5)*h])
            if any(np.all(m > lo) and np.all(m < hi) for lo, hi in boxes): continue
            quads.append(np.c_[i*h+h*U, j*h+h*V])
    quads = np.array(quads); T = thickness
    zi = float(interface_z if interface_z is not None else (recess['depth'] if recess is not None else T/2))
    if recess is not None and abs(zi-recess['depth']) > 1e-15: raise ValueError('flat interface must be at the recess floor')
    if not 0 < zi < T: raise ValueError('interface inside the plate required')
    X, layer = [], []
    for q in quads:
        for k, (lo, hi) in enumerate(((0., zi), (zi, T))):
            z = lo+(hi-lo)*g; X.append(np.c_[np.repeat(q, len(z), axis=0), np.tile(z, len(q))]); layer.append(k)
    X = np.array(X); layer = np.array(layer)
    key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    points = X.reshape(-1, 3)[first]; elements = inv.reshape(len(X), -1).astype(np.int64)
    if len(cKDTree(points).query_pairs(1e-9)): raise ArithmeticError('near-duplicate nodes: mesh not conforming')
    rec = np.zeros(len(X), bool)
    if recess is not None:
        cen = X[:, :, :2].mean(axis=1); rec = (layer == 0) & (np.linalg.norm(cen-np.asarray(recess['c']), axis=1) < recess['R'])
    return SimpleNamespace(points=points, elements=elements, X=X, h=h, thickness=T, Lx=Lx, Ly=Ly, order=ORDER, layer=layer,
                           interface_z=zi, recess=recess, recess_elements=rec, patches=list(pzt_patches), full_width=False)


def host_system(mesh, material, *, defect=False, power_iterations=150, device_id=0, deterministic=False, symmetry_y0=True):
    """Host operator on the shared mesh: all elements (healthy) or without the recess elements (defect).
    deterministic=True (default False): fixed-order summation kernel (traxis.deterministic_mapped), bitwise
    reproducible, so defect - healthy carries no run-to-run atomic-ordering roundoff.
    Returns (base, fixed, info) in the form traxis.sparse_pzt.SparseCoupledSlab expects (as rim_patch.host_system).
    Fixed: u_y on y = 0 and every DOF of inert nodes (nodes of dropped elements only).
    symmetry_y0=False (default True): no symmetry plane, for full-plate meshes (traxis.q5_plate8): only the inert nodes."""
    import cupy as cp
    from traxis.gpu_mapped_tensor import MappedTensorStorage
    from traxis.recess_slab import geometry
    keep = ~mesh.recess_elements if defect else np.ones(len(mesh.elements), bool)
    inv, vol, detmin, hmin, ratio = geometry(mesh, keep); ns = len(mesh.points); els = mesh.elements[keep]; ne = len(els)
    mass = np.zeros(ns); np.add.at(mass, els, material.density_kg_m3*vol); inert = mass == 0.; mass[inert] = 1.; mass3 = np.tile(mass, 3)
    sysns = SimpleNamespace(mesh=SimpleNamespace(order=ORDER, element_nodes=els), inverse_jacobians=inv, volume_weights_m3=vol, material=material)
    screen = dict(scalar_dofs=ns, elements=ne, local_scalar_dofs=(ORDER+1)**3, kernel_threads=256)
    if deterministic:
        from traxis.deterministic_mapped import DeterministicMappedStorage
        st = DeterministicMappedStorage(cp, sysns, ns)
    else: st = MappedTensorStorage(cp, sysns, screen, device_id, None)
    del inv
    fixed = np.zeros(3*ns, bool); fixed[np.tile(inert, 3)] = True
    if symmetry_y0: fixed[ns+np.flatnonzero(abs(mesh.points[:, 1]) < 1e-12)] = True      # u_y = 0 on y = 0
    free = cp.asarray(~fixed); s = cp.asarray(1/np.sqrt(mass3)); v = cp.asarray(np.random.default_rng(0).random(3*ns)-.5)*free
    w = cp.empty(3*ns); lam = 0.
    for _ in range(power_iterations):
        st._launch(s*v, w, 1.); w *= s*free; lam = float(cp.sqrt((w*w).sum())/cp.sqrt((v*v).sum())); v = w/cp.sqrt((w*w).sum())
    dt = 2/math.sqrt(1.02*lam)
    base = SimpleNamespace(stiffness=SimpleNamespace(storage=st), mass_diagonal=mass3, stable_dt_s=dt,
                           screen=dict(vector_dofs=3*ns), layout=None, device=None)
    return base, fixed, dict(scalar_nodes=ns, vector_dofs=3*ns, elements=ne, dropped_elements=int((~keep).sum()), inert_nodes=int(inert.sum()),
                             min_gll_det=detmin, min_edge_m=hmin, max_det_ratio=ratio, host_dt_s=dt, mass_kg=float(mass[~inert].sum()), defect=defect,
                             deterministic=deterministic)


def frame_eta(points, Lx, Ly, width, cmax=5400.):
    """Mass-proportional absorbing frame eta = eta_max s^3 on x = 0, x = Lx and y = Ly (not on the symmetry plane),
    eta_max = 9 cmax 4 / width (as in the qualification slabs); returns the per-DOF array (3 x nodes)."""
    p = points; d = np.maximum.reduce([width-p[:, 0], p[:, 0]-(Lx-width), p[:, 1]-(Ly-width)])
    s = np.clip(d/width, 0, 1); return np.tile(9*cmax*4/width*s**3, 3)
