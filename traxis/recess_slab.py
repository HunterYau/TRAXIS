"""Rectangular Qp GLL hex slabs (p = 4 or 5) with a conforming curved recess patch (new module).

* In-plane: uniform h grid on [0, Lx] x [y0, Ly] (y0 = 0: half symmetry about y = 0, or -Ly: full
  width), except a square patch [c-P, c+P]^2 meshed as a disk-in-square O-grid: core square,
  ``n_in`` rings to the recess circle r = R, ``n_out`` rings to the patch square. Element edges
  lie on the circle (isoparametric order p). The patch boundary nodes coincide with the grid's.
* Through the thickness: 2 elements. Outside the patch the interface is the mid-plane T/2; inside
  the circle it is the recess floor z = depth (recess on the BOTTOM face, 0 <= z <= depth, so the
  floor is ONE element); between circle and patch square it blends with a smoothstep in r.
* ``recess`` (bool per element): bottom-layer elements inside the circle. One shared mesh: the
  healthy plate keeps them as aluminium, the defect plate drops their stiffness and mass (their
  private nodes become inert, fixed).
* ``HostOperator``: the existing mapped-GLL CUDA kernel (gpu_mapped_tensor) on an element subset,
  GLL diagonal mass, symmetry mask, power-iteration stable step.
* ``PointLocator``: Newton inversion of the isoparametric map -> (node ids, basis weights).
* ``run``: central difference with mass-proportional absorbing frame, impulse source, probes.
"""
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from traxis.tensor_hex import line_rule


def _gll(order):
    return (line_rule(order)[0]+1)/2


def _smoothstep(s):
    s = np.clip(s, 0., 1.); return s*s*(3-2*s)


def patch_quads(c, R, P, s, n_in, n_out, order, a_frac=.55):
    g = _gll(order); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij')); a = a_frac*R; c = np.asarray(c, float)
    if a*math.sqrt(2) >= R: raise ValueError('core square must lie inside the circle')
    quads = []; e = np.linspace(-a, a, s+1)
    for i in range(s):
        for j in range(s):
            quads.append(np.c_[e[i]+(e[i+1]-e[i])*U, e[j]+(e[j+1]-e[j])*V]+c)
    for side in range(4):
        co, si = math.cos(side*math.pi/2), math.sin(side*math.pi/2); rot = np.array([[co, -si], [si, co]])
        for j in range(s):
            v = -1+2*(j+V)/s; th = np.pi*v/4
            core = np.c_[np.full_like(v, a), a*v]; circ = R*np.c_[np.cos(th), np.sin(th)]; sq = np.c_[np.full_like(v, P), P*v]
            for i in range(n_in):
                u = (i+U)/n_in; quads.append(((1-u)[:, None]*core+u[:, None]*circ)@rot.T+c)
            for i in range(n_out):
                u = (i+U)/n_out; quads.append(((1-u)[:, None]*circ+u[:, None]*sq)@rot.T+c)
    return quads


def build_mesh(Lx, Ly, h, thickness, order, *, recess=None, full_width=False, interface_z=None):
    """recess: dict(c=(xc, 0.), R, depth, P, n_in, n_out[, a_frac]) or None (plain grid).
    interface_z: None (default) = warped interface (T/2 outside the patch, recess floor inside); a value =
    flat layer interface at that height everywhere (use the recess depth: exact constant-strain patch test)."""
    g = _gll(order); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij')); y0 = -Ly if full_width else 0.
    nx, ny = int(round(Lx/h)), int(round((Ly-y0)/h))
    if abs(nx*h-Lx) > 1e-12 or abs(ny*h-(Ly-y0)) > 1e-12: raise ValueError('domain must be a multiple of h')
    quads = []; box = None
    if recess is not None:
        c, P = np.asarray(recess['c'], float), recess['P']; s = int(round(2*P/h))
        if abs(s*h-2*P) > 1e-12 or s % 2: raise ValueError('patch side must be an even number of grid cells')
        for k in (0, 1):
            if abs(round((c[k]-P-y0*k)/h)*h-(c[k]-P-y0*k)) > 1e-12: raise ValueError('patch not grid aligned')
        box = (c-P, c+P)
        for q in patch_quads(c, recess['R'], P, s, recess['n_in'], recess['n_out'], order, recess.get('a_frac', .55)):
            m = q.mean(axis=0)
            if 0 < m[0] < Lx and y0 < m[1] < Ly: quads.append(q)
    for i in range(nx):
        for j in range(ny):
            m = np.array([(i+.5)*h, y0+(j+.5)*h])
            if box is not None and np.all(m > box[0]) and np.all(m < box[1]): continue
            quads.append(np.c_[i*h+h*U, y0+j*h+h*V])
    quads = np.array(quads)                                                   # (nq, q*q, 2)
    T = thickness
    if interface_z is not None:
        zi = np.full(quads.shape[:2], float(interface_z))
        if recess is not None and abs(interface_z-recess['depth']) > 1e-15: raise ValueError('flat interface must be at the recess floor')
    elif recess is None: zi = np.full(quads.shape[:2], T/2)
    else:
        r = np.linalg.norm(quads-recess['c'], axis=2)
        zi = recess['depth']+(T/2-recess['depth'])*_smoothstep((r-recess['R'])/(recess['P']-recess['R']))
    X = []; layer = []
    for q, z in zip(quads, zi):
        for k in range(2):
            lo, hi = (np.zeros_like(z), z) if k == 0 else (z, np.full_like(z, T))
            zz = lo[:, None]+(hi-lo)[:, None]*g[None, :]                         # (q*q, q)
            X.append(np.c_[np.repeat(q, len(g), axis=0), zz.ravel()]); layer.append(k)
    X = np.array(X); layer = np.array(layer)
    key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    points = X.reshape(-1, 3)[first]; elements = inv.reshape(len(X), -1).astype(np.int64)
    if len(cKDTree(points).query_pairs(1e-9)): raise ArithmeticError('near-duplicate nodes: mesh not conforming')
    rec = np.zeros(len(X), bool)
    if recess is not None:
        cen = X[:, :, :2].mean(axis=1); rec = (layer == 0) & (np.linalg.norm(cen-recess['c'], axis=1) < recess['R'])
    return SimpleNamespace(points=points, elements=elements, X=X, order=order, Lx=Lx, Ly=Ly, y0=y0, h=h,
                           thickness=T, recess=recess, recess_elements=rec, full_width=full_width, interface_z=interface_z)


def geometry(mesh, subset=None, chunk=2000):
    """Inverse Jacobians (ne, n, 3, 3), GLL volume weights (ne, n), min det, min edge length and the largest
    per-element det ratio. Computed in element chunks (bounded host memory; identical values)."""
    p = mesh.order; _, w, D, *_ = line_rule(p); q = p+1
    Xall = mesh.X if subset is None else mesh.X[subset]; ne = len(Xall)
    weights = np.einsum('i,j,k->ijk', w, w, w).ravel()
    inv = np.empty((ne, q**3, 3, 3)); vol = np.empty((ne, q**3)); detmin = np.inf; ratio = 0.; hmin = np.inf
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    for a in range(0, ne, chunk):
        X = Xall[a:a+chunk].reshape(-1, q, q, q, 3)
        d = [np.einsum('il,eljkc->eijkc', D, X), np.einsum('jl,eilkc->eijkc', D, X), np.einsum('kl,eijlc->eijkc', D, X)]
        jac = np.stack(d, axis=-1).reshape(len(X), q**3, 3, 3); del d; det = np.linalg.det(jac)
        if np.any(det <= 0): raise ValueError('inverted element')
        inv[a:a+chunk] = np.linalg.inv(jac); vol[a:a+chunk] = weights*det
        detmin = min(detmin, float(det.min())); ratio = max(ratio, float((det.max(axis=1)/det.min(axis=1)).max()))
        corners = X[:, [0, -1]][:, :, [0, -1]][:, :, :, [0, -1]].reshape(len(X), 8, 3)
        hmin = min(hmin, min(float(np.linalg.norm(corners[:, i]-corners[:, j], axis=1).min()) for i, j in edges))
    return inv, vol, detmin, hmin, ratio


class HostOperator:
    """Stiffness (mapped-GLL CUDA kernel) and lumped mass on an element subset of a shared mesh."""
    def __init__(self, mesh, material, *, keep_elements=None, power_iterations=200, deterministic=False):
        """deterministic=True (default False): fixed-order summation kernel (traxis.deterministic_mapped)."""
        import cupy as cp
        from traxis.gpu_mapped_tensor import MappedTensorStorage
        sub = np.ones(len(mesh.elements), bool) if keep_elements is None else np.asarray(keep_elements, bool)
        inv, vol, detmin, hmin, ratio = geometry(mesh, sub); ns = len(mesh.points); els = mesh.elements[sub]; ne = len(els)
        mass = np.zeros(ns); np.add.at(mass, els, material.density_kg_m3*vol)
        inert = mass == 0.; mass[inert] = 1.
        sysns = SimpleNamespace(mesh=SimpleNamespace(order=mesh.order, element_nodes=els), inverse_jacobians=inv,
                                volume_weights_m3=vol, material=material)
        screen = dict(scalar_dofs=ns, elements=ne, local_scalar_dofs=(mesh.order+1)**3, kernel_threads=256)
        if deterministic:
            from traxis.deterministic_mapped import DeterministicMappedStorage
            self.st = DeterministicMappedStorage(cp, sysns, ns)
        else: self.st = MappedTensorStorage(cp, sysns, screen, 0, None)
        self.cp = cp; self.ns = ns
        fixed = np.zeros(3*ns, bool); fixed[np.tile(inert, 3)] = True
        if not mesh.full_width: fixed[ns+np.flatnonzero(abs(mesh.points[:, 1]) < 1e-12)] = True     # u_y = 0 on y = 0
        self.fixed = fixed; self.mass = np.tile(mass, 3); self.keep = cp.asarray((~fixed).astype(float))
        self.minv = cp.asarray(1/self.mass)*self.keep
        v = cp.asarray(np.random.default_rng(0).random(3*ns)-.5)*self.keep; s = cp.asarray(1/np.sqrt(self.mass)); w = cp.empty(3*ns)
        lam = 0.
        for _ in range(power_iterations):
            self.st._launch(s*v, w, 1.); w *= s*self.keep; lam = float(cp.sqrt((w*w).sum())/cp.sqrt((v*v).sum())); v = w/cp.sqrt((w*w).sum())
        self.stable_dt = 2/math.sqrt(1.02*lam)
        self.info = dict(deterministic=deterministic, vector_dofs=3*ns, elements=ne, inert_nodes=int(inert.sum()), min_gll_det=detmin, min_edge_m=hmin,
                         max_det_ratio=ratio, stable_dt_s=self.stable_dt, mass_kg=float(mass[~inert].sum()))

    def apply(self, x, y):
        self.st._launch(x, y, 1.)


def _lagrange(nodes, x):
    q = len(nodes); L = np.ones(q); dL = np.zeros(q)
    for i in range(q):
        others = [m for m in range(q) if m != i]; den = np.prod(nodes[i]-nodes[others]); L[i] = np.prod(x-nodes[others])/den
        dL[i] = sum(np.prod([x-nodes[m] for m in others if m != k]) for k in others)/den
    return L, dL


class PointLocator:
    def __init__(self, mesh, elements=None):
        self.mesh = mesh; self.sel = np.flatnonzero(np.ones(len(mesh.elements), bool) if elements is None else elements)
        self.tree = cKDTree(mesh.X[self.sel].mean(axis=1)); self.nodes = line_rule(mesh.order)[0]; self.q = mesh.order+1

    def weights(self, x, tol=1e-9):
        q = self.q; x = np.asarray(x, float); _, cand = self.tree.query(x, k=min(24, len(self.sel)))
        for e in self.sel[np.atleast_1d(cand)]:
            X = self.mesh.X[e].reshape(q, q, q, 3); xi = np.zeros(3)
            for _ in range(40):
                L = [_lagrange(self.nodes, v) for v in xi]
                r = np.einsum('i,j,k,ijkc->c', L[0][0], L[1][0], L[2][0], X)-x
                J = np.c_[np.einsum('i,j,k,ijkc->c', L[0][1], L[1][0], L[2][0], X), np.einsum('i,j,k,ijkc->c', L[0][0], L[1][1], L[2][0], X),
                          np.einsum('i,j,k,ijkc->c', L[0][0], L[1][0], L[2][1], X)]
                step = np.linalg.solve(J, r); xi -= step; xi = np.clip(xi, -1.5, 1.5)
                if np.abs(step).max() < 1e-14: break
            if np.all(abs(xi) <= 1+tol):
                xi = np.clip(xi, -1, 1); L = [_lagrange(self.nodes, v)[0] for v in xi]
                w = np.einsum('i,j,k->ijk', *L).ravel()
                return self.mesh.elements[e], w
        raise ValueError(f'point {x} not located')


def line_source(mesh, x_s, mode):
    """Consistent nodal x-forces of a unit line traction along y at x = x_s (uniform-grid region) on the top
    (and bottom) face: S0 = equal top/bottom, A0 = opposite, 'top' = top only. Weights = 1-D GLL line
    weights along y (a node shared by two elements gets both contributions)."""
    p = mesh.order; g01, w01 = _gll(p), line_rule(p)[1]/2; h = mesh.h; P = mesh.points; T = mesh.thickness
    ny = int(round((mesh.Ly-mesh.y0)/h)); line = {}
    for k in range(ny):
        for j in range(p+1):
            key = int(np.rint((mesh.y0+(k+g01[j])*h)*1e10)); line[key] = line.get(key, 0.)+w01[j]*h
    f = np.zeros(3*len(P)); signs = dict(S0=(1., 1.), A0=(1., -1.), top=(1., 0.))[mode]
    for z, sign in ((T, signs[0]), (0., signs[1])):
        if sign == 0.: continue
        ids = np.flatnonzero((abs(P[:, 0]-x_s) < 1e-12) & (abs(P[:, 2]-z) < 1e-12))
        if len(ids) != len(line): raise ValueError('source line is not a full grid line of nodes')
        for i in ids: f[i] += sign*line[int(np.rint(P[i, 1]*1e10))]
    return f


_PROBE = r'''
extern "C" __global__ void probe(const long long* ids, const double* w, const double* u, double* out, int P, int nw, long long ns) {
    int t = blockIdx.x*blockDim.x + threadIdx.x; if (t >= 3*P) return;
    int p = t/3, c = t%3; double s = 0.;
    for (int k = 0; k < nw; ++k) s += w[p*nw+k]*u[ids[p*nw+k]+c*ns];
    out[c*P+p] = s;
}
'''


def run(op, force, eta, dt, steps, probes, *, signal=None):
    """CD; force * signal[k] at step k (default unit impulse at step 0). probes: list of (ids, w).
    Returns (steps, 3, P) probe displacements."""
    cp = op.cp; ns = op.ns; n = 3*ns
    ids = cp.asarray(np.array([i for i, _ in probes], dtype=np.int64)); w = cp.asarray(np.array([x for _, x in probes]))
    P, nw = ids.shape; kern = cp.RawKernel(_PROBE, 'probe')
    c = cp.asarray(eta*dt/2); f = cp.asarray(force)*op.minv
    upd = cp.ElementwiseKernel('float64 u, float64 uo, float64 a, float64 c, float64 dt2, float64 keep', 'float64 un',
                               'un = keep*(2*u - (1-c)*uo + dt2*a)/(1+c)', 'recess_cd')
    u = cp.zeros(n); uo = cp.zeros(n); r = cp.empty(n); out = cp.zeros((steps, 3, P))
    sig = np.zeros(steps); sig[0] = 1.
    if signal is not None: sig[:] = 0.; sig[:min(steps, len(signal))] = signal[:steps]
    for k in range(steps):
        op.apply(u, r); r *= -op.minv
        if sig[k] != 0.: r += sig[k]*f
        un = upd(u, uo, r, c, dt*dt, op.keep); uo, u = u, un
        kern(((3*P+127)//128,), (128,), (ids, w, u, out[k], np.int32(P), np.int32(nw), np.int64(ns)))
    cp.cuda.Device().synchronize()
    return cp.asnumpy(out), u
