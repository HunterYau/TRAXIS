"""Quarter/half-symmetry plate slabs as explicit Q5 hex meshes, optionally with rim-aligned
conforming O-grid patches around PZT discs (new module; existing solvers untouched).

* 2-D layout: a uniform grid of square cells (size h) on [0, L]^2, except inside patch squares
  [c-P, c+P] x [c-P, c+P] (clipped to the domain), which are meshed as a disk-in-square O-grid:
  a square core, ``n_in`` annular rings up to the rim circle r = R, and ``n_out`` rings from the
  rim to the patch square (optionally graded, smallest at the rim). Each 90-degree arc carries
  s = 2P/h cells, so the patch boundary nodes coincide with the grid's GLL nodes (conforming).
* Geometry is isoparametric Q5: GLL nodes are placed by the exact transfinite maps, so element
  edges lie on the rim circle at the nodes (quintic in between).
* ``host_system`` builds the GPU operator with the existing mapped-GLL CUDA kernel
  (``gpu_mapped_tensor.MappedTensorStorage``), the GLL diagonal mass and symmetry masks.
* ``attach_body`` ties a (clipped) Q5 PZT body to the curved host by the same one-sided surface
  interpolation as ``pzt_slab``: contact node -> host top-face Q5 basis of the containing element.
"""
import math
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from traxis.tensor_hex import line_rule

ORDER = 5


def _gll():
    return (line_rule(ORDER)[0]+1)/2


def patch_quads(c, R, P, s, n_in, n_out, grade=1., a_frac=.45, inside_only=False, disk_offset=None):
    """List of (q*q, 2) GLL node arrays for a full disk-in-square patch centred at c
    (only the core and rings inside the rim if ``inside_only``).
    disk_offset (default None): the rim circle and core are centred at c + disk_offset while the outer square stays at
    c (grid aligned); the outer rings blend the shifted circle into the square."""
    if disk_offset is not None and np.any(np.asarray(disk_offset, float) != 0):
        return _patch_quads_offset(c, R, P, s, n_in, n_out, grade, a_frac, inside_only, np.asarray(disk_offset, float))
    g = _gll(); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij')); a = a_frac*R; c = np.asarray(c, float)
    quads = []; e = np.linspace(-a, a, s+1)
    for i in range(s):
        for j in range(s):
            quads.append(np.c_[e[i]+(e[i+1]-e[i])*U, e[j]+(e[j+1]-e[j])*V]+c)
    w = grade**np.arange(n_out); uo = np.r_[0., np.cumsum(w)/w.sum()]
    for side in range(4):
        co, si = math.cos(side*math.pi/2), math.sin(side*math.pi/2); rot = np.array([[co, -si], [si, co]])
        for j in range(s):
            v = -1+2*(j+V)/s; th = np.pi*v/4
            core = np.c_[np.full_like(v, a), a*v]; circ = R*np.c_[np.cos(th), np.sin(th)]; sq = np.c_[np.full_like(v, P), P*v]
            for i in range(n_in):
                u = (i+U)/n_in; quads.append(((1-u)[:, None]*core+u[:, None]*circ)@rot.T+c)
            for i in range(0 if inside_only else n_out):
                u = uo[i]+(uo[i+1]-uo[i])*U; quads.append(((1-u)[:, None]*circ+u[:, None]*sq)@rot.T+c)
    return quads


def _patch_quads_offset(c, R, P, s, n_in, n_out, grade, a_frac, inside_only, off):
    g = _gll(); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij')); a = a_frac*R; c = np.asarray(c, float); cd = c+off
    if np.any(abs(off)+R >= P): raise ValueError('offset disk leaves the patch square')
    quads = []; e = np.linspace(-a, a, s+1)
    for i in range(s):
        for j in range(s):
            quads.append(np.c_[e[i]+(e[i+1]-e[i])*U, e[j]+(e[j+1]-e[j])*V]+cd)
    w = grade**np.arange(n_out); uo = np.r_[0., np.cumsum(w)/w.sum()]
    for side in range(4):
        co, si = math.cos(side*math.pi/2), math.sin(side*math.pi/2); rot = np.array([[co, -si], [si, co]])
        for j in range(s):
            v = -1+2*(j+V)/s; th = np.pi*v/4
            core = np.c_[np.full_like(v, a), a*v]@rot.T+cd; circ = (R*np.c_[np.cos(th), np.sin(th)])@rot.T+cd
            sq = np.c_[np.full_like(v, P), P*v]@rot.T+c
            for i in range(n_in):
                u = (i+U)/n_in; quads.append((1-u)[:, None]*core+u[:, None]*circ)
            for i in range(0 if inside_only else n_out):
                u = uo[i]+(uo[i+1]-uo[i])*U; quads.append((1-u)[:, None]*circ+u[:, None]*sq)
    return quads


def build_mesh(L, h, thickness, patches=(), z_layers=2):
    """patches: dicts with c, R, P, n_in, n_out, grade. Domain [0, L]^2 x [0, thickness]."""
    g = _gll(); U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij')); n = int(round(L/h))
    if abs(n*h-L) > 1e-12: raise ValueError('L must be a multiple of h')
    quads = []; boxes = []
    for p in patches:
        s = int(round(2*p['P']/h))
        if abs(s*h-2*p['P']) > 1e-12 or s % 2: raise ValueError('patch side must be an even number of grid cells')
        for k in (0, 1):
            if abs(round((p['c'][k]-p['P'])/h)*h-(p['c'][k]-p['P'])) > 1e-12: raise ValueError('patch not grid aligned')
        boxes.append((np.asarray(p['c'])-p['P'], np.asarray(p['c'])+p['P']))
        for q in patch_quads(p['c'], p['R'], p['P'], s, p['n_in'], p['n_out'], p.get('grade', 1.), disk_offset=p.get('disk_offset')):
            m = q.mean(axis=0)
            if m[0] > 0 and m[1] > 0 and m[0] < L and m[1] < L: quads.append(q)
    for i in range(n):
        for j in range(n):
            m = np.array([(i+.5)*h, (j+.5)*h])
            if any(np.all(m > lo) and np.all(m < hi) for lo, hi in boxes): continue
            quads.append(np.c_[i*h+h*U, j*h+h*V])
    ze = np.linspace(0, thickness, z_layers+1); X = []
    for q in quads:
        for k in range(z_layers):
            z = ze[k]+(ze[k+1]-ze[k])*g
            X.append(np.c_[np.repeat(q, len(z), axis=0), np.tile(z, len(q))])
    X = np.array(X)                                      # (ne, 216, 3)
    key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    points = X.reshape(-1, 3)[first]; elements = inv.reshape(len(X), -1).astype(np.int64)
    if len(cKDTree(points).query_pairs(1e-9)): raise ArithmeticError('near-duplicate nodes: mesh not conforming')
    return SimpleNamespace(points=points, elements=elements, X=X, L=L, h=h, thickness=thickness, patches=list(patches))


def geometry(mesh):
    """Inverse Jacobians (ne, n, 3, 3) [a, b] = d xi_a / d x_b and GLL volume weights (ne, n)."""
    _, w, D, *_ = line_rule(ORDER); q = ORDER+1; X = mesh.X.reshape(-1, q, q, q, 3)
    d = [np.einsum('il,eljkc->eijkc', D, X), np.einsum('jl,eilkc->eijkc', D, X), np.einsum('kl,eijlc->eijkc', D, X)]
    jac = np.stack(d, axis=-1).reshape(len(X), q**3, 3, 3)          # [c, a] = d x_c / d xi_a
    det = np.linalg.det(jac)
    if np.any(det <= 0): raise ValueError('inverted element')
    weights = np.einsum('i,j,k->ijk', w, w, w).ravel()
    return np.linalg.inv(jac), weights*det, float(det.min())


def host_system(mesh, material, *, device_id=0, power_iterations=150):
    import cupy as cp
    from traxis.gpu_mapped_tensor import MappedTensorStorage
    inv, vol, detmin = geometry(mesh); ns = len(mesh.points); ne = len(mesh.elements)
    mass = np.zeros(ns); np.add.at(mass, mesh.elements, material.density_kg_m3*vol); mass3 = np.tile(mass, 3)
    sysns = SimpleNamespace(mesh=SimpleNamespace(order=ORDER, element_nodes=mesh.elements), inverse_jacobians=inv,
                            volume_weights_m3=vol, material=material)
    screen = dict(scalar_dofs=ns, elements=ne, local_scalar_dofs=(ORDER+1)**3, kernel_threads=256)
    st = MappedTensorStorage(cp, sysns, screen, device_id, None)
    p = mesh.points; fixed = np.zeros(3*ns, bool)
    fixed[np.flatnonzero(abs(p[:, 0]) < 1e-12)] = True                 # u_x = 0 on x = 0
    fixed[ns+np.flatnonzero(abs(p[:, 1]) < 1e-12)] = True              # u_y = 0 on y = 0
    free = cp.asarray(~fixed); s = cp.asarray(1/np.sqrt(mass3)); v = cp.asarray(np.random.default_rng(0).random(3*ns)-.5)*free
    w = cp.empty(3*ns); lam = 0.
    for _ in range(power_iterations):
        st._launch(s*v, w, 1.); w *= s*free; lam = float(cp.sqrt((w*w).sum())/cp.sqrt((v*v).sum())); v = w/cp.sqrt((w*w).sum())
    dt = 2/math.sqrt(1.02*lam)
    dev = (ne*(ORDER+1)**3*84+12*3*ns*8)/2**20
    base = SimpleNamespace(stiffness=SimpleNamespace(storage=st), mass_diagonal=mass3, stable_dt_s=dt,
                           screen=dict(device_storage_screen_mib=dev, max_device_mib=6000, vector_dofs=3*ns),
                           layout=None, device=None)
    return base, fixed, dict(scalar_nodes=ns, vector_dofs=3*ns, elements=ne, min_gll_det=detmin, host_dt_s=dt,
                             mass_kg=float(mass.sum()))


def _lagrange(x):
    nodes = line_rule(ORDER)[0]; q = len(nodes); L = np.ones(q); dL = np.zeros(q)
    for i in range(q):
        others = [m for m in range(q) if m != i]; den = np.prod(nodes[i]-nodes[others])
        L[i] = np.prod(x-nodes[others])/den
        dL[i] = sum(np.prod([x-nodes[m] for m in others if m != k]) for k in others)/den
    return L, dL


def top_face_locator(mesh):
    q = ORDER+1; zmax = mesh.X[:, :, 2].max(axis=1); top = np.flatnonzero(abs(zmax-mesh.thickness) < 1e-12)
    loc = (np.arange(q)[:, None]*q+np.arange(q)[None, :])*q+(q-1)       # (i, j) at k = q-1
    ids = mesh.elements[top][:, loc]; xy = mesh.X[top][:, loc, :2]       # (nt, q, q), (nt, q, q, 2)
    return SimpleNamespace(ids=ids, xy=xy, tree=cKDTree(xy.mean(axis=(1, 2))))


def surface_weights(loc, x, y, tol=1e-9):
    """Host top-face node ids and Q5 weights at surface point (x, y) (Newton in the curved face)."""
    _, cand = loc.tree.query([x, y], k=min(12, len(loc.ids)))
    for e in np.atleast_1d(cand):
        X = loc.xy[e]; xi = np.zeros(2)
        for _ in range(30):
            Lx, dLx = _lagrange(xi[0]); Ly, dLy = _lagrange(xi[1])
            r = np.einsum('i,j,ijc->c', Lx, Ly, X)-[x, y]
            J = np.c_[np.einsum('i,j,ijc->c', dLx, Ly, X), np.einsum('i,j,ijc->c', Lx, dLy, X)]
            step = np.linalg.solve(J, r); xi -= step
            if np.abs(step).max() < 1e-14: break
        if np.all(abs(xi) <= 1+tol):
            xi = np.clip(xi, -1, 1); Lx, _ = _lagrange(xi[0]); Ly, _ = _lagrange(xi[1]); w = np.outer(Lx, Ly)
            keep = abs(w) > 1e-13
            return loc.ids[e][keep], w[keep]
    raise ValueError(f'surface point {(x, y)} not located')


def clipped_disk(geometry, quadrant):
    """Q5 side-2 disk mesh clipped to x>c_x, y>c_y ('quarter') or y>c_y ('half'), renumbered."""
    from traxis.pzt_slab import spectral_disk_mesh
    m = spectral_disk_mesh(geometry, order=ORDER, side_cells=2)
    cen = m.points_m[m.hexahedra].mean(axis=1)
    keep = (cen[:, 1] > 0) & ((cen[:, 0] > 0) if quadrant == 'quarter' else True)
    hexa = m.hexahedra[keep]; used, inv = np.unique(hexa, return_inverse=True)
    return SimpleNamespace(points_m=m.points_m[used], hexahedra=inv.reshape(hexa.shape), order=ORDER)


def attach_body(mesh, loc, fixed, material, geometry, quadrant, *, first_dof, electrical):
    """Clipped Q5 PZT on the top surface, interpolation tie, symmetry DOFs removed."""
    from scipy import sparse
    from traxis.piezoelectric import PiezoSystem, electrode_port
    from traxis.pzt_body import BodyAttachment
    from traxis.spectral_piezoelectric import assemble as spectral_assemble
    bm = clipped_disk(geometry, quadrant); n = len(bm.points_m); T = geometry.thickness_m; ns = len(mesh.points)
    zl = bm.points_m[:, 2]; lower = np.flatnonzero(abs(zl) < 1e-9*T); upper = np.flatnonzero(abs(zl-T) < 1e-9*T)
    xyz = bm.points_m.copy(); xyz[:, :2] += geometry.center_xy_m; xyz[:, 2] += mesh.thickness
    bfix = np.zeros(3*n, bool); bfix[np.flatnonzero(abs(xyz[:, 0]) < 1e-12)] = True; bfix[n+np.flatnonzero(abs(xyz[:, 1]) < 1e-12)] = True
    tied = np.concatenate([lower+c*n for c in range(3)])
    free = np.setdiff1d(np.flatnonzero(~bfix), tied)
    rows, cols, vals = [], [], []
    for node in lower:
        ids, w = surface_weights(loc, *xyz[node, :2])
        for c in range(3):
            if bfix[node+c*n]: continue
            hc = ids+c*ns; keep = ~fixed[hc]
            rows.extend([node+c*n]*int(keep.sum())); cols.extend(hc[keep]); vals.extend(w[keep])
    rows.extend(free); cols.extend(first_dof+np.arange(len(free))); vals.extend(np.ones(len(free)))
    indices = np.unique(cols)
    Tm = sparse.coo_matrix((vals, (rows, np.searchsorted(indices, cols))), shape=(3*n, len(indices))).tocsr()
    a = spectral_assemble(bm, material, max_workspace_mib=3072)
    port = electrode_port(PiezoSystem(a.stiffness.toarray(), a.mass.toarray(), a.coupling.toarray(),
                                      a.dielectric.toarray(), a.volume_m3), lower, upper)
    def project(mat):
        x = Tm.T@(Tm.T@mat.T).T; return (x+x.T)/2
    K = project(port.stiffness_sc); M = project(port.mass); g = np.asarray(Tm.T@port.coupling_n_v)*geometry.poling_sign
    cap = port.capacitance_f
    if electrical == 'open': K += np.outer(g, g)/cap
    report = dict(element='Q5 GLL hex (side 2), clipped '+quadrant, nodes=n, center_xy_m=list(geometry.center_xy_m),
                  surface='top', radius_m=geometry.radius_m, thickness_m=T, electrical=electrical,
                  capacitance_f=cap, bond='perfect tie (surface interpolation into curved Q5 host)')
    return BodyAttachment(indices, K, M, g, cap, cap, first_dof+len(free), Tm, xyz, free, report)


# ----------------------------------------------------------------------------------------------
# Exact body coupling without a dense host block (scales with body size, not host patch size).
# Unknowns x = [host (3 ns), body free DOFs]; body vector u_b = [T_h x_hc ; x_f] (tied, free).
# K = K_host + G' K_b G,  M = D_host + G' M_b G.  M a = r is solved exactly per step:
#   a_f = Mff^-1 (r_f - M_ft T_h a_h);   (D + T_h' C T_h) a_h = r_h - T_h' M_tf Mff^-1 r_f,
#   C = M_tt - M_tf Mff^-1 M_ft (SPD),  solved by Woodbury with W = (C^-1 + T_h D^-1 T_h')^-1.
# ----------------------------------------------------------------------------------------------
_MATVEC = r'''
extern "C" __global__ void matvec(const double* A, const double* x, double* y, int rows, int cols) {
    int row = blockIdx.x, lane = threadIdx.x; __shared__ double s[128]; double v = 0.;
    if (row >= rows) return;
    for (long long c = lane; c < cols; c += 128) v += A[(long long)row*cols + c]*x[c];
    s[lane] = v; __syncthreads();
    for (int w = 64; w > 0; w >>= 1) { if (lane < w) s[lane] += s[lane+w]; __syncthreads(); }
    if (lane == 0) y[row] = s[0];
}
'''


def body_blocks(mesh, loc, fixed, material, geometry, quadrant, *, electrical, patch=None, z_order=None):
    """Body-space operators for a clipped Q5 PZT tied by surface interpolation (symmetry removed)."""
    from traxis.piezoelectric import PiezoSystem, electrode_port
    from traxis.spectral_piezoelectric import assemble as spectral_assemble
    bm = (clipped_disk(geometry, quadrant) if patch is None else
          conforming_disk(mesh, patch, geometry, quadrant, z_order or ORDER))
    n = len(bm.points_m); T = geometry.thickness_m; ns = len(mesh.points)
    zl = bm.points_m[:, 2]; lower = np.flatnonzero(abs(zl) < 1e-9*T); upper = np.flatnonzero(abs(zl-T) < 1e-9*T)
    xyz = bm.points_m.copy(); xyz[:, :2] += geometry.center_xy_m; xyz[:, 2] += mesh.thickness
    bfix = np.zeros(3*n, bool); bfix[np.flatnonzero(abs(xyz[:, 0]) < 1e-12)] = True; bfix[n+np.flatnonzero(abs(xyz[:, 1]) < 1e-12)] = True
    if patch is not None:
        tops = np.flatnonzero(abs(mesh.points[:, 2]-mesh.thickness) < 1e-12); tree = cKDTree(mesh.points[tops, :2])
        dist, near = tree.query(xyz[lower, :2])
        if dist.max() > 1e-9: raise ValueError('conforming body face does not match host nodes')
        match = dict(zip(lower, tops[near]))
    contact = np.zeros(3*n, bool); contact[np.concatenate([lower+c*n for c in range(3)])] = True
    tied = np.flatnonzero(contact & ~bfix); free = np.flatnonzero(~contact & ~bfix)
    rows, cols, vals = [], [], []; pos = {d: i for i, d in enumerate(tied)}
    for node in lower:
        ids, w = (np.array([match[node]]), np.ones(1)) if patch is not None else surface_weights(loc, *xyz[node, :2])
        for c in range(3):
            d = node+c*n
            if d not in pos: continue
            hc = ids+c*ns; keep = ~fixed[hc]; rows.extend([pos[d]]*int(keep.sum())); cols.extend(hc[keep]); vals.extend(w[keep])
    hcols = np.unique(cols); Th = np.zeros((len(tied), len(hcols)))
    np.add.at(Th, (np.array(rows), np.searchsorted(hcols, cols)), vals)
    if z_order is None: a = spectral_assemble(bm, material, max_workspace_mib=3072)
    else:
        from traxis.pzt_aniso import assemble as aniso_assemble
        a = aniso_assemble(bm, material, ORDER, z_order)
    port = electrode_port(PiezoSystem(a.stiffness.toarray(), a.mass.toarray(), a.coupling.toarray(),
                                      a.dielectric.toarray(), a.volume_m3), lower, upper)
    keep = np.r_[tied, free]; K = port.stiffness_sc[np.ix_(keep, keep)]; M = port.mass[np.ix_(keep, keep)]
    g = port.coupling_n_v[keep]*geometry.poling_sign; cap = port.capacitance_f
    if electrical == 'open': K = K+np.outer(g, g)/cap
    return SimpleNamespace(Th=Th, hcols=hcols, nt=len(tied), nf=len(free), K=(K+K.T)/2, M=(M+M.T)/2, g=g, cap=cap,
                           electrical=electrical, xyz=xyz, report=dict(nodes=n, tied=len(tied), free=len(free),
                           host_columns=len(hcols), capacitance_f=cap, quadrant=quadrant,
                           tie='conforming' if patch is not None else 'interpolation', z_order=z_order or ORDER))


class CoupledSlab:
    """Global CD on device for the explicit host plus Schur/Woodbury-coupled PZT bodies."""
    def __init__(self, base, fixed, bodies, eta_host):
        import cupy as cp
        self.cp = cp; self.st = base.stiffness.storage; nh = 3*self.st.ns; D = base.mass_diagonal
        self.kern = cp.RawKernel(_MATVEC, 'matvec'); self.nh = nh; self.bodies = []; off = nh
        for b in bodies:
            nt = b.nt; Mtt, Mtf, Mff = b.M[:nt, :nt], b.M[:nt, nt:], b.M[nt:, nt:]
            Mffi = np.linalg.inv(Mff); P = Mtf@Mffi; C = Mtt-P@Mtf.T
            Dinv = 1/D[b.hcols]; W = np.linalg.inv(np.linalg.inv(C)+(b.Th*Dinv)@b.Th.T)
            g = lambda a: cp.asarray(np.ascontiguousarray(a))
            self.bodies.append(SimpleNamespace(hc=cp.asarray(b.hcols), f=cp.arange(off, off+b.nf), nt=nt, nf=b.nf,
                Th=g(b.Th), ThT=g(b.Th.T), K=g(b.K), P=g(P), PT=g(P.T), Mffi=g(Mffi), W=g(W), Dinv=g(Dinv),
                g=g(b.g), cap=b.cap, src=b))
            off += b.nf
        self.n = off; self.Dinv = cp.asarray(np.r_[1/D, np.zeros(off-nh)]); self.Dvec = cp.asarray(np.r_[D, np.zeros(off-nh)])
        eta = np.zeros(off); eta[:nh] = eta_host
        for b in bodies:
            if np.any(eta[b.hcols] != 0): raise ValueError('PZT tie overlaps the absorbing frame')
        self.eta = eta; keep = np.ones(off); keep[:nh][fixed] = 0.; self.keep = cp.asarray(keep)
        self.update = cp.ElementwiseKernel('float64 u, float64 uo, float64 a, float64 c, float64 dt2', 'float64 un',
                                           'un = (2*u - (1-c)*uo + dt2*a)/(1+c)', 'coupled_cd')

    def mv(self, A, x):
        rows, cols = A.shape; y = self.cp.empty(rows); self.kern((rows,), (128,), (A, x, y, np.int32(rows), np.int32(cols))); return y

    def body_u(self, b, x):
        return self.cp.concatenate([self.mv(b.Th, x[b.hc]), x[b.f]])

    def stiffness(self, x, y):
        self.st._launch(x[:self.nh], y[:self.nh], 1.); y[self.nh:] = 0.
        for b in self.bodies:
            fb = self.mv(b.K, self.body_u(b, x)); y[b.hc] += self.mv(b.ThT, fb[:b.nt]); y[b.f] += fb[b.nt:]

    def force(self, b, y, scale):
        y[b.hc] += self.mv(b.ThT, b.g[:b.nt])*scale; y[b.f] += b.g[b.nt:]*scale

    def mass_solve(self, r):
        a = r.copy(); saved = []
        for b in self.bodies:
            rf = r[b.f]; a[b.hc] -= self.mv(b.ThT, self.mv(b.P, rf)); saved.append(rf)
        a *= self.Dinv                                             # D^-1 r~ (body-free entries -> 0)
        for b, rf in zip(self.bodies, saved):
            z = self.mv(b.Th, a[b.hc]); a[b.hc] -= b.Dinv*self.mv(b.ThT, self.mv(b.W, z))
            a[b.f] = self.mv(b.Mffi, rf)-self.mv(b.PT, self.mv(b.Th, a[b.hc]))
        return a

    def voltage(self, b, x):
        return (b.g*self.body_u(b, x)).sum()/b.cap

    def stable_dt(self, iterations=200):
        cp = self.cp; v = cp.asarray(np.random.default_rng(0).random(self.n)-.5)*self.keep; y = cp.empty(self.n); lam = 0.
        for _ in range(iterations):
            self.stiffness(v, y); w = self.mass_solve(y)*self.keep; lam = float(cp.sqrt((w*w).sum())/cp.sqrt((v*v).sum()))
            v = w/cp.sqrt((w*w).sum())
        return 2/math.sqrt(1.02*lam)

    def run(self, dt, signal_v, steps, *, actuator=0, receivers=(1,), probes=None, energy_every=0):
        cp = self.cp; n = self.n; c = cp.asarray(self.eta*dt/2); u = cp.zeros(n); uo = cp.zeros(n); r = cp.empty(n)
        P = len(probes) if probes is not None else 0; pr = None if probes is None else cp.asarray(probes)
        ns = self.nh//3; disp = cp.zeros((steps, 3, P)); volt = cp.zeros((steps, len(receivers))); energy = []
        sig = np.zeros(steps); sig[:min(steps, len(signal_v))] = signal_v[:steps]
        for k in range(steps):
            self.stiffness(u, r); r *= -1.
            if sig[k] != 0.: self.force(self.bodies[actuator], r, -sig[k])
            a = self.mass_solve(r); un = self.update(u, uo, a, c, dt*dt); un *= self.keep
            if energy_every and k % energy_every == 0:
                Ku = cp.empty(n); self.stiffness(un, Ku); v = (un-u)/dt
                Mv = cp.empty(n); self._mass_apply(v, Mv)
                energy.append(float(.5*(v*Mv).sum()+.5*(u*Ku).sum()))
            uo, u = u, un
            if pr is not None:
                for cc in range(3): disp[k, cc] = u[pr+cc*ns]
            for j, i in enumerate(receivers): volt[k, j] = self.voltage(self.bodies[i], u)
        cp.cuda.Device().synchronize()
        return SimpleNamespace(disp=cp.asnumpy(disp), volt=cp.asnumpy(volt), energy=np.array(energy))

    def _mass_apply(self, v, y):
        y[:] = v*self.Dvec
        for b in self.bodies:
            fb = self.cp.asarray(b.src.M@self.cp.asnumpy(self.body_u(b, v)))
            y[b.hc] += self.mv(b.ThT, fb[:b.nt]); y[b.f] += fb[b.nt:]


def conforming_disk(mesh, patch, geometry, quadrant, z_order=ORDER):
    """Q5 PZT body built on the patch's own in-rim quads (core + rings), clipped, one Q5 layer
    through the thickness: its bonded face nodes coincide with the host's top nodes."""
    g = _gll(); s = int(round(2*patch['P']/mesh.h)); T = geometry.thickness_m
    off = patch.get('disk_offset')
    if off is not None and np.any(np.asarray(off, float) != 0):
        off = np.asarray(off, float)
        if quadrant == 'quarter' or (quadrant == 'half' and off[1] != 0):
            raise ValueError('disk offset breaks the symmetry plane of this quadrant')
        quads = patch_quads(-off, patch['R'], patch['P'], s, patch['n_in'], patch['n_out'], patch.get('grade', 1.), inside_only=True,
                            disk_offset=off)               # disk centred at the body origin
    else:
        quads = patch_quads((0., 0.), patch['R'], patch['P'], s, patch['n_in'], patch['n_out'], patch.get('grade', 1.), inside_only=True)
    X = []
    for q in quads:
        m = q.mean(axis=0)
        if quadrant != 'full' and (m[1] <= 0 or (quadrant == 'quarter' and m[0] <= 0)): continue
        z = T*(line_rule(z_order)[0]+1)/2; X.append(np.c_[np.repeat(q, len(z), axis=0), np.tile(z, len(q))])
    X = np.array(X); key = np.rint(X.reshape(-1, 3)*1e10).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return SimpleNamespace(points_m=X.reshape(-1, 3)[first], hexahedra=inv.reshape(len(X), -1), order=ORDER, z_order=z_order)
