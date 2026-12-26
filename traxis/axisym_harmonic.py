"""Round (axisymmetric) recess: circumferential-harmonic Q5 spectral-element model (dataset method step 2; research
component, NEW, OFF by default -- nothing in the production path imports it).

The 3-D elastodynamic problem of a plate with an axisymmetric geometry (a round bottom recess centred on the axis) is
solved as an (r, z) cross-section for each circumferential order n:

    u_r = U_r(r, z) cos n theta,  u_theta = U_theta(r, z) sin n theta,  u_z = U_z(r, z) cos n theta   ("cos family")

(for n = 0 the U_theta field is the torsional family u_theta = U_theta). With B = B0 + n B1 the stiffness is
K_n = K00 + n K01 + n^2 K11, assembled once per mesh. Matrices carry no theta factor; a 3-D nodal force F at (r, theta, z)
loads order n with (F_r cos n theta, F_theta sin n theta, F_z cos n theta) / c_n, c_n = pi (n >= 1) or 2 pi (n = 0),
and the 3-D field is the sum over n.

Elements: order-5 tensor elements, GLL nodes / GLL quadrature and a diagonal GLL-lumped mass (as traxis.plane_strain_sem);
elements touching the axis use Gauss-Lobatto-Jacobi(0,1) nodes in r (AxiSEM style), whose quadrature carries the r weight
exactly and gives the axis nodes a nonzero lumped mass. At the axis quadrature points 1/r terms are evaluated as their
r-derivative limits, valid under the regularity conditions imposed on the axis DOFs:
n = 0: U_r = 0 (and U_theta = 0, torsion); n = 1: U_z = 0, U_theta = -U_r; n >= 2: all zero.
Optional clamp radius r_c: every DOF at r < r_c is fixed (large-n operators only, to keep the study time step).

Time stepping: explicit central difference with mass-proportional damping eta (the absorbing layer), the same update as
traxis.plane_strain_sem: u+ = (2u - a u- + dt^2/m (f s - K u)) / b, a = 1 - eta dt/2, b = 1 + eta dt/2; records slot k is
u at step k (u^0 = 0), the source value s_k is applied at step k (so slot k+1 = traxis.q5_force_source slot k).
"""
from dataclasses import dataclass, field
import math
import time

import numpy as np
from numpy.polynomial import legendre as npleg
from scipy import sparse
from scipy.special import roots_jacobi

from .tensor_hex import line_rule

ORDER = 5
E_PA, NU, RHO = 68.9e9, .33, 2700.


def lame(E=E_PA, nu=NU):
    return E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))


def lagrange_derivative(nodes):
    """D[i, j] = L_j'(x_i) for the Lagrange basis on `nodes` (barycentric form)."""
    x = np.asarray(nodes, float); n = len(x); c = np.array([np.prod(x[i]-np.delete(x, i)) for i in range(n)])
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j: D[i, j] = c[i]/(c[j]*(x[i]-x[j]))
        D[i, i] = -D[i].sum()
    return D


def lagrange_values(nodes, x):
    """V[p, j] = L_j(x_p)."""
    nodes = np.asarray(nodes, float); x = np.atleast_1d(np.asarray(x, float)); V = np.ones((len(x), len(nodes)))
    for j in range(len(nodes)):
        for k in range(len(nodes)):
            if k != j: V[:, j] *= (x-nodes[k])/(nodes[j]-nodes[k])
    return V


def glj01_rule(order=ORDER):
    """Gauss-Lobatto-Jacobi(0,1) rule on [-1, 1]: nodes -1, roots of P_{N-1}^{(1,2)}, 1; weights w with
    sum w_i f(x_i) = int (1 + x) f(x) dx (exact to degree 2N - 1); D = Lagrange derivative matrix."""
    N = order; xi = roots_jacobi(N-1, 1., 2.)[0]; nodes = np.r_[-1., np.sort(xi), 1.]
    V = np.array([npleg.legval(nodes, np.eye(N+1)[k]) for k in range(N+1)]); rhs = np.zeros(N+1); rhs[0] = 2.; rhs[1] = 2/3
    w = np.linalg.solve(V, rhs)
    return nodes, w, lagrange_derivative(nodes)


def gll_rule(order=ORDER):
    nodes, w, D, *_ = line_rule(order); return np.asarray(nodes), np.asarray(w), np.asarray(D)


def segment_edges(breakpoints, h):
    """Element edges with every breakpoint an edge and every element <= h."""
    b = sorted(set(round(float(v), 10) for v in breakpoints)); edges = [b[0]]          # merge breakpoints within 1e-10 m
    for lo, hi in zip(b[:-1], b[1:]):
        n = max(1, int(np.ceil((hi-lo)/h-1e-9))); edges.extend(lo+(hi-lo)*np.arange(1, n+1)/n)
    return np.asarray(edges)


def _cmat(lam, mu):
    C = np.zeros((6, 6)); C[:3, :3] = lam; C[[0, 1, 2], [0, 1, 2]] = lam+2*mu; C[[3, 4, 5], [3, 4, 5]] = mu; return C


def element_matrices(r0, r1, z0, z1, *, axis, lam, mu, order=ORDER):
    """(K00, K01, K11, lumped mass weights) of one element; local DOF 3 a + c, a = i_r (order+1) + i_z, c = (r, theta, z).
    Mass weights are int r N_a (no density, no theta factor)."""
    q = order+1; hr, hz = r1-r0, z1-z0
    if axis:
        xr, wr, Dr = glj01_rule(order); rq = (xr+1)/2*hr; Wr = wr*(hr/2)**2            # int r f dr = (h/2)^2 int (1+x) f dx
    else:
        xr, wr, Dr = gll_rule(order); rq = r0+(xr+1)/2*hr; Wr = wr*hr/2*rq
    xz, wz, Dz = gll_rule(order); Wz = wz*hz/2; Iq = np.eye(q)
    dr1 = Dr*2/hr; OV = np.zeros((q, q))
    for i in range(q):
        if rq[i] > 0: OV[i, i] = 1/rq[i]
        else: OV[i] = dr1[i]                                                            # 1/r -> d/dr at the axis
    dr = np.kron(dr1, Iq); dz = np.kron(Iq, Dz*2/hz); ov = np.kron(OV, Iq); W = np.kron(Wr, Wz)
    nl = q*q; B0 = np.zeros((nl, 6, 3*nl)); B1 = np.zeros((nl, 6, 3*nl)); R, T, Z = slice(0, None, 3), slice(1, None, 3), slice(2, None, 3)
    B0[:, 0, R] = dr; B0[:, 1, R] = ov; B0[:, 2, Z] = dz; B0[:, 3, R] = dz; B0[:, 3, Z] = dr; B0[:, 4, T] = dr-ov; B0[:, 5, T] = dz
    B1[:, 1, T] = ov; B1[:, 4, R] = -ov; B1[:, 5, Z] = -ov
    C = _cmat(lam, mu); CB0 = np.einsum('st,ptb->psb', C, B0)*W[:, None, None]; CB1 = np.einsum('st,ptb->psb', C, B1)*W[:, None, None]
    F0, F1 = B0.reshape(-1, 3*nl), B1.reshape(-1, 3*nl); G0, G1 = CB0.reshape(-1, 3*nl), CB1.reshape(-1, 3*nl)
    K00 = F0.T@G0; K11 = F1.T@G1; X = F0.T@G1; K01 = X+X.T
    return K00, K01, K11, W


@dataclass
class AxiMesh:
    order: int
    r_edges: np.ndarray
    z_edges: np.ndarray
    recess: tuple                 # (R, depth) or None
    points: np.ndarray            # (nodes, 2) = (r, z)
    elements: np.ndarray          # (ne, q*q) node index, a = i_r q + i_z
    el_ij: np.ndarray             # (ne, 2) element (i_r, i_z)
    recess_el: np.ndarray         # (ne,) bool
    eta_node: np.ndarray          # (nodes,) damping rate [1/s]
    lam: float
    mu: float
    rho: float
    info: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def nodes(self):
        return len(self.points)

    def assemble(self, defect):
        """(K00, K01, K11 CSR over 3 x nodes DOFs, lumped mass per node incl. density; inert nodes have mass 0)."""
        key = bool(defect)
        if key in self._cache: return self._cache[key]
        q = self.order+1; keep = ~self.recess_el if defect else np.ones(len(self.elements), bool)
        n3 = 3*self.nodes; mass = np.zeros(self.nodes); rows, cols, v0, v1, v2 = [], [], [], [], []
        re, ze = self.r_edges, self.z_edges; cache = {}
        for e in np.flatnonzero(keep):
            i, k = self.el_ij[e]; ck = (i, round(ze[k+1]-ze[k], 15))
            if ck not in cache:
                cache[ck] = element_matrices(re[i], re[i+1], ze[k], ze[k+1], axis=(i == 0 and re[0] == 0.), lam=self.lam, mu=self.mu, order=self.order)
            K00, K01, K11, W = cache[ck]; nd = self.elements[e]; dof = (3*nd[:, None]+np.arange(3)[None, :]).ravel()
            rows.append(np.repeat(dof, len(dof)).astype(np.int32)); cols.append(np.tile(dof, len(dof)).astype(np.int32))
            v0.append(K00.ravel()); v1.append(K01.ravel()); v2.append(K11.ravel()); np.add.at(mass, nd, self.rho*W)
        r = np.concatenate(rows); c = np.concatenate(cols)
        out = []
        for v in (v0, v1, v2):
            M = sparse.coo_matrix((np.concatenate(v), (r, c)), shape=(n3, n3)).tocsr(); M.sum_duplicates(); out.append(M)
        del r, c
        self._cache[key] = (*out, mass); return self._cache[key]

    def axis_nodes(self):
        return np.flatnonzero(self.points[:, 0] == 0.)

    def system(self, n, *, defect, clamp_r=0.):
        """Reduced CD system of order n: AxiSystem with K (CSR), mass and eta per reduced DOF, and the map full -> reduced."""
        K00, K01, K11, mass = self.assemble(defect)
        K = (K00+0.*K01).tocsr() if n == 0 else (K00+n*K01+(n*n)*K11).tocsr()
        K.eliminate_zeros()
        return self.reduce_system(n, K, mass, defect=defect, clamp_r=clamp_r)

    def reduce_system(self, n, K, mass, *, defect, clamp_r=0.):
        """Apply the standard axis and clamp constraints to an assembled operator."""
        n3 = 3*self.nodes; m3 = np.repeat(mass, 3); eta3 = np.repeat(self.eta_node, 3)
        fixed = m3 == 0.; ax = self.axis_nodes(); combine = []
        if n == 0: fixed[3*ax] = True; fixed[3*ax+1] = True
        elif n == 1: fixed[3*ax+2] = True; fixed[3*ax+1] = True; combine = list(ax)    # U_theta = -U_r, carried by the U_r DOF
        else: fixed[3*ax] = fixed[3*ax+1] = fixed[3*ax+2] = True
        if clamp_r > 0: cl = np.flatnonzero(self.points[:, 0] < clamp_r); fixed[3*cl] = fixed[3*cl+1] = fixed[3*cl+2] = True
        free = np.flatnonzero(~fixed); red = -np.ones(n3, int); red[free] = np.arange(len(free))
        coef = np.zeros(n3); coef[free] = 1.
        if combine:
            th = 3*np.asarray(combine)+1; red[th] = red[3*np.asarray(combine)]; coef[th] = -1.
            use = red >= 0; T = sparse.csr_matrix((coef[use], (np.flatnonzero(use), red[use])), shape=(n3, len(free)))
            Kr = (T.T@K@T).tocsr(); Tabs = abs(T); mr = np.asarray(Tabs.T@m3).ravel(); er = np.asarray(Tabs.T@(eta3*m3)).ravel()/mr
        else:
            Kr = K[free][:, free].tocsr(); mr = m3[free]; er = eta3[free]
        Kr.sum_duplicates()
        return AxiSystem(n=n, defect=bool(defect), K=Kr, mass=mr, eta=er, red=red, coef=coef, clamp_r=clamp_r, n_full=n3)

    def locate(self, r, z):
        """(element index, local basis values (q*q,)) of the healthy element containing (r, z)."""
        re, ze = self.r_edges, self.z_edges; i = int(np.clip(np.searchsorted(re, r, side='right')-1, 0, len(re)-2))
        k = int(np.clip(np.searchsorted(ze, z, side='right')-1, 0, len(ze)-2))
        e =int(self._el_index[i, k]); xr = (glj01_rule(self.order)[0] if (i == 0 and re[0] == 0.) else gll_rule(self.order)[0])
        xz = gll_rule(self.order)[0]
        sr = 2*(r-re[i])/(re[i+1]-re[i])-1; sz = 2*(z-ze[k])/(ze[k+1]-ze[k])-1
        vr = lagrange_values(xr, [sr])[0]; vz = lagrange_values(xz, [sz])[0]
        return e, np.kron(vr, vz)


@dataclass
class AxiSystem:
    n: int
    defect: bool
    K: sparse.csr_matrix
    mass: np.ndarray
    eta: np.ndarray
    red: np.ndarray               # full DOF -> reduced DOF (-1 fixed)
    coef: np.ndarray              # full DOF value = coef * reduced value
    clamp_r: float
    n_full: int

    @property
    def dofs(self):
        return len(self.mass)

    def reduce_load(self, f_full):
        """Generalised load on the reduced DOFs (transpose of the full <- reduced map). f_full: (n_full,) or (n_full, k)."""
        f = np.asarray(f_full, float); use = self.red >= 0; out = np.zeros((self.dofs,)+f.shape[1:])
        np.add.at(out, self.red[use], (self.coef[use]*f[use].T).T); return out

    def expand(self, u_red):
        """Full DOF values from reduced values (any leading/trailing shape: reduced axis first)."""
        u = np.asarray(u_red); out = np.zeros((self.n_full,)+u.shape[1:], dtype=u.dtype); use = self.red >= 0
        out[use] = (self.coef[use]*u[self.red[use]].T).T; return out


def build(r_edges, z_edges, *, recess=None, layer_start=None, layer_m=.54, eta_max=None, material=None, order=ORDER, max_dofs=2_000_000):
    """r_edges from 0 (the axis) to layer_start + layer_m; recess = (R, depth): elements with r < R and z < depth are the
    recess (bottom face) -- R and depth must be edges. Damping eta = eta_max s^3, s = (r - layer_start) / layer_m in [0, 1],
    eta_max default 9 * 5400 * 4 / layer_m (traxis.strip_ends.default_eta_max)."""
    tick = time.perf_counter(); E, nu, rho = material or (E_PA, NU, RHO); lam, mu = lame(E, nu)
    re = np.asarray(r_edges, float); ze = np.asarray(z_edges, float); q = order+1
    if re[0] != 0.: raise ValueError('r edges must start on the axis')
    if recess is not None:
        if min(abs(re-recess[0])) > 1e-12 or min(abs(ze-recess[1])) > 1e-12: raise ValueError('recess radius / depth must be edges')
    xg = gll_rule(order)[0]; xj = glj01_rule(order)[0]
    gr = np.concatenate([re[i]+((xj if i == 0 else xg)[:-1]+1)/2*(re[i+1]-re[i]) for i in range(len(re)-1)]+[[re[-1]]]); gr[0] = 0.
    gz = np.concatenate([ze[k]+(xg[:-1]+1)/2*(ze[k+1]-ze[k]) for k in range(len(ze)-1)]+[[ze[-1]]])
    if 3*len(gr)*len(gz) > max_dofs: raise MemoryError('axisymmetric mesh exceeds the DOF cap')
    grid = np.arange(len(gr)*len(gz)).reshape(len(gr), len(gz)); nre, nze = len(re)-1, len(ze)-1
    elements = np.array([grid[i*order:i*order+q, k*order:k*order+q].ravel() for i in range(nre) for k in range(nze)])
    el_ij = np.array([(i, k) for i in range(nre) for k in range(nze)]); rc = (re[:-1]+re[1:])/2; zc = (ze[:-1]+ze[1:])/2
    rec = np.zeros(len(elements), bool)
    if recess is not None: rec = (rc[el_ij[:, 0]] < recess[0]) & (zc[el_ij[:, 1]] < recess[1])
    R, Z = np.meshgrid(gr, gz, indexing='ij'); points = np.c_[R.ravel(), Z.ravel()]
    ls = layer_start if layer_start is not None else re[-1]-layer_m
    eta_max = 9*5400*4/layer_m if eta_max is None else eta_max
    s = np.clip((points[:, 0]-ls)/layer_m, 0, 1); eta = eta_max*s**3
    m = AxiMesh(order, re, ze, recess, points, elements, el_ij, rec, eta, lam, mu, rho,
                dict(order=order, nodes=len(points), dofs_full=3*len(points), elements=len(elements), recess=recess, layer_start_m=ls,
                     layer_m=layer_m, eta_max=eta_max, material=dict(E=E, nu=nu, rho=rho), max_dr_m=float(np.diff(re).max()),
                     min_dr_m=float(np.diff(re).min()), z_edges_m=ze.tolist(), build_s=time.perf_counter()-tick))
    m._el_index = np.arange(len(elements)).reshape(nre, nze); return m


# ---------------------------------------------------------------------------------------------------- GPU central difference
_KERNEL = r"""
extern "C" __global__ void cd_multi(const int n, const int* rp, const int* ci, const double* kv,
    const double* u, const double* old, const double* a, const double* b, const double* c,
    const double* f, const double amp, double* out){
  // SUB lanes per row (vector CSR), NR right-hand sides per DOF stored contiguously
  int g = blockDim.x*blockIdx.x+threadIdx.x; int i = g/SUB, lane = g%SUB; bool ok = i<n;
  double s[NR];
  for(int r=0;r<NR;++r) s[r]=0.;
  if(ok) for(int j=rp[i]+lane; j<rp[i+1]; j+=SUB){ double k = kv[j]; const double* uc = u+(long long)ci[j]*NR; for(int r=0;r<NR;++r) s[r] += k*uc[r]; }
  for(int off=SUB/2; off>0; off/=2) for(int r=0;r<NR;++r) s[r] += __shfl_down_sync(0xffffffff, s[r], off, SUB);
  if(ok && lane==0) for(int r=0;r<NR;++r){ long long t = (long long)i*NR+r; out[t] = (2.*u[t]-a[i]*old[t]+c[i]*(f[t]*amp-s[r]))/b[i]; }
}
extern "C" __global__ void gather(const int m, const int* idx, const double* u, double* rec){
  int t = blockDim.x*blockIdx.x+threadIdx.x; if(t>=m*NR) return; int j = t/NR, r = t%NR; rec[t] = u[(long long)idx[j]*NR+r];
}
extern "C" __global__ void spmv(const int n, const int* rp, const int* ci, const double* kv, const double* x, const double* scale, double* out){
  int i = blockDim.x*blockIdx.x+threadIdx.x; if(i>=n) return;
  double s = 0.; for(int j=rp[i]; j<rp[i+1]; ++j) s += kv[j]*x[ci[j]]; out[i] = scale[i]*s;
}
"""
_MODULES = {}
SUB = 4                       # lanes per CSR row (fastest of 1/2/4/8/16/32 on the RTX 3060 Ti) in the CD kernel


def _module(nr):
    import cupy as cp
    if nr not in _MODULES: _MODULES[nr] = cp.RawModule(code=_KERNEL, options=(f'-DNR={nr}', f'-DSUB={SUB}'))
    return _MODULES[nr]


def device_bytes(system, nr, steps, nrec):
    return int(system.K.nnz*12+system.dofs*4+system.dofs*8*(3+4*nr)+(steps+1)*nrec*nr*8)


def stable_dt(system, iterations=200, seed=0):
    """CD limit 2 / sqrt(lambda_max(M^-1 K)) by power iteration on M^-1/2 K M^-1/2 (GPU), with a 2 % margin. Without cupy: the same iteration on the CPU."""
    try: import cupy as cp
    except ImportError:
        K = system.K.tocsr(); n = system.dofs; s = 1/np.sqrt(system.mass); v = np.random.default_rng(seed).standard_normal(n); lam = 0.
        for _ in range(iterations): w = s*(K@(s*v)); lam = float(np.linalg.norm(w)/np.linalg.norm(v)); v = w/np.linalg.norm(w)
        return 2/math.sqrt(1.02*lam), lam
    K = system.K; mod = _module(1); f = mod.get_function('spmv'); n = system.dofs; g = ((n+255)//256,); b = (256,)
    rp, ci, kv = cp.asarray(K.indptr.astype(np.int32)), cp.asarray(K.indices.astype(np.int32)), cp.asarray(K.data)
    s = cp.asarray(1/np.sqrt(system.mass)); v = cp.asarray(np.random.default_rng(seed).standard_normal(n)); w = cp.empty(n); lam = 0.
    for _ in range(iterations):
        f(g, b, (np.int32(n), rp, ci, kv, s*v, s, w)); lam = float(cp.linalg.norm(w)/cp.linalg.norm(v)); v = w/cp.linalg.norm(w)
    return 2/math.sqrt(1.02*lam), lam


def run(system, loads, signal, dt, record, *, damping=True, vram_limit=6e9):
    """loads (dofs, NR) force patterns (reduced DOFs), signal (steps,), record: reduced DOF indices.
    Returns rec (steps+1, len(record), NR) with slot k = u^k, and metadata."""
    import cupy as cp
    F = np.asarray(loads, float); F = F[:, None] if F.ndim == 1 else F; nr = F.shape[1]; n = system.dofs; steps = len(signal)
    idx = np.asarray(record, np.int32); need = device_bytes(system, nr, steps, len(idx))
    if need > vram_limit: raise MemoryError(f'device estimate {need/1e9:.2f} GB above the {vram_limit/1e9:.1f} GB limit')
    eta = system.eta if damping else np.zeros(n); a = cp.asarray(1-eta*dt/2); b = cp.asarray(1+eta*dt/2); c = cp.asarray(dt*dt/system.mass)
    K = system.K; rp, ci, kv = cp.asarray(K.indptr.astype(np.int32)), cp.asarray(K.indices.astype(np.int32)), cp.asarray(K.data)
    mod = _module(nr); step, gat = mod.get_function('cd_multi'), mod.get_function('gather')
    f = cp.asarray(np.ascontiguousarray(F)); u, old, new = (cp.zeros((n, nr)) for _ in range(3)); di = cp.asarray(idx)
    rec = cp.zeros((steps+1, len(idx), nr)); g1 = ((n*SUB+255)//256,); g2 = ((len(idx)*nr+255)//256,); bl = (256,); sig = np.asarray(signal, float)
    cp.cuda.Device().synchronize(); t0 = time.perf_counter()
    for k in range(steps):
        step(g1, bl, (np.int32(n), rp, ci, kv, u, old, a, b, c, f, np.float64(sig[k]), new)); old, u, new = u, new, old
        if len(idx): gat(g2, bl, (np.int32(len(idx)), di, u, rec[k+1]))
    cp.cuda.Device().synchronize(); wall = time.perf_counter()-t0; out = rec.get()
    meta = dict(n=system.n, defect=system.defect, dofs=n, nnz=int(K.nnz), nr=nr, steps=steps, dt_s=dt, wall_s=wall, s_per_step=wall/max(steps, 1),
                device_estimate_bytes=need, clamp_r_m=system.clamp_r, damping=damping)
    del rp, ci, kv, f, u, old, new, rec, a, b, c; cp.get_default_memory_pool().free_all_blocks()
    return out, meta


def clamp_radius(mesh, n, dt, *, defect=False, safety=.9, iterations=200):
    """Smallest node radius r_c (0 if none needed) such that dt <= safety x stable dt of the order-n system."""
    if dt <= safety*stable_dt(mesh.system(n, defect=defect), iterations)[0]: return 0.
    radii = np.unique(mesh.points[:, 0]); cL = math.sqrt((mesh.lam+2*mesh.mu)/mesh.rho)
    guess = n*cL*dt/2; j = int(np.searchsorted(radii, guess))
    while j < len(radii):
        rc = float(radii[j])
        if dt <= safety*stable_dt(mesh.system(n, defect=defect, clamp_r=rc), iterations)[0]: return rc
        j += max(1, len(radii)//2000)
    raise ArithmeticError('no clamp radius reaches the time step')


# ---------------------------------------------------------------------------------------------------- loads and receivers
def nodal_weights(mesh, defect=False):
    """Lumped mass per node (density x int r N), the volume weight of a body force (no theta factor)."""
    return mesh.assemble(defect)[3]


def project_point_forces(mesh, xyz, F, n, *, centre=(0., 0.), factor=1.):
    """Order-n generalised load (full DOFs) of 3-D point forces F (P, 3) Cartesian at xyz (P, 3), about the axis at
    `centre`: f_a = factor / c_n sum_p N_a(r_p, z_p) (F_r cos n theta_p, F_theta sin n theta_p, F_z cos n theta_p), c_n = pi
    (n >= 1) or 2 pi (n = 0; then the theta entry is the torsional F_theta)."""
    x = np.asarray(xyz, float); F = np.asarray(F, float); dx, dy = x[:, 0]-centre[0], x[:, 1]-centre[1]
    r = np.hypot(dx, dy); th = np.arctan2(dy, dx); ct, st = np.cos(th), np.sin(th)
    Fr = F[:, 0]*ct+F[:, 1]*st; Ft = -F[:, 0]*st+F[:, 1]*ct; cn = 2*math.pi if n == 0 else math.pi
    cs, sn = (np.ones_like(th), np.ones_like(th)) if n == 0 else (np.cos(n*th), np.sin(n*th))
    out = np.zeros(3*mesh.nodes)
    for p in range(len(x)):
        e, v = mesh.locate(r[p], x[p, 2]); nd = mesh.elements[e]
        out[3*nd] += v*Fr[p]*cs[p]; out[3*nd+1] += v*Ft[p]*sn[p]; out[3*nd+2] += v*F[p, 2]*cs[p]
    return out*factor/cn


def receiver_operator(mesh, rz):
    """(node list, weights (len(rz), len(nodes))) so that U(r_q, z_q) = W @ U_nodes for any component."""
    rows = []
    for r, z in rz:
        e, v = mesh.locate(r, z); rows.append((mesh.elements[e], v))
    nodes = np.unique(np.concatenate([nd for nd, _ in rows])); pos = {k: i for i, k in enumerate(nodes)}
    W = np.zeros((len(rz), len(nodes)))
    for q, (nd, v) in enumerate(rows):
        for k, vv in zip(nd, v): W[q, pos[k]] += vv
    return nodes, W


def cartesian(Ur, Ut, Uz, theta, n):
    """(u_x, u_y, u_z) of the cos-family order-n fields at angle theta (n = 0: Ut is the torsional u_theta)."""
    c, s = (1., 0.) if n == 0 else (math.cos(n*theta), math.sin(n*theta)); st = 1. if n == 0 else s
    ur, ut, uz = Ur*c, Ut*st, Uz*c
    return ur*math.cos(theta)-ut*math.sin(theta), ur*math.sin(theta)+ut*math.cos(theta), uz


_DFT = r"""
#define FB 8
extern "C" __global__ void dft_acc(const int nf, const int m, const int cnt, const double* B, const double* Cc, const double* Cs,
                                   double* Xr, double* Xi){
  int j = blockDim.x*blockIdx.x+threadIdx.x; int f0 = blockIdx.y*FB; if(j>=m) return;
  double ar[FB], ai[FB];
  for(int q=0;q<FB;++q){ ar[q]=0.; ai[q]=0.; }
  for(int k=0;k<cnt;++k){ double b = B[(long long)k*m+j];
    for(int q=0;q<FB;++q){ int f = f0+q; if(f<nf){ ar[q] += Cc[(long long)f*cnt+k]*b; ai[q] -= Cs[(long long)f*cnt+k]*b; } } }
  for(int q=0;q<FB;++q){ int f = f0+q; if(f<nf){ Xr[(long long)f*m+j] += ar[q]; Xi[(long long)f*m+j] += ai[q]; } }
}
"""
_DFT_MOD = []


def run_dft(system, loads, signal, dt, record, freqs, *, keep=(), chunk=2000, damping=True, vram_limit=6e9):
    """As run(), but returns the record DFTs X[f, j, r] = sum_k u_k[record j, rhs r] exp(-i 2 pi f k dt) (slot k = u^k,
    the full record, accumulated on the device in chunks), plus the full time records of the `keep` positions in `record`
    (for the decay check). Returns (X, kept (steps+1, len(keep), NR), metadata)."""
    import cupy as cp
    F = np.asarray(loads, float); F = F[:, None] if F.ndim == 1 else F; nr = F.shape[1]; n = system.dofs; steps = len(signal)
    idx = np.asarray(record, np.int32); nf = len(freqs); m = len(idx)*nr
    need = int(system.K.nnz*12+system.dofs*4+system.dofs*8*(3+4*nr)+chunk*m*8+2*nf*chunk*8+2*nf*m*8)
    if need > vram_limit: raise MemoryError(f'device estimate {need/1e9:.2f} GB above the {vram_limit/1e9:.1f} GB limit')
    eta = system.eta if damping else np.zeros(n); a = cp.asarray(1-eta*dt/2); b = cp.asarray(1+eta*dt/2); c = cp.asarray(dt*dt/system.mass)
    K = system.K; rp, ci, kv = cp.asarray(K.indptr.astype(np.int32)), cp.asarray(K.indices.astype(np.int32)), cp.asarray(K.data)
    mod = _module(nr); step, gat = mod.get_function('cd_multi'), mod.get_function('gather')
    f = cp.asarray(np.ascontiguousarray(F)); u, old, new = (cp.zeros((n, nr)) for _ in range(3)); di = cp.asarray(idx)
    buf = cp.zeros((chunk, len(idx), nr)); Xr = cp.zeros((nf, m)); Xi = cp.zeros((nf, m)); w = cp.asarray(2*np.pi*np.asarray(freqs, float))
    kept = np.zeros((steps+1, len(keep), nr)); keep = np.asarray(keep, int)
    g1 = ((n*SUB+255)//256,); g2 = ((len(idx)*nr+255)//256,); bl = (256,); sig = np.asarray(signal, float)

    if not _DFT_MOD: _DFT_MOD.append(cp.RawModule(code=_DFT).get_function('dft_acc'))
    acc = _DFT_MOD[0]; gd = ((m+127)//128, (nf+7)//8); bd = (128,)

    def flush(k0, cnt):                      # slots k0 .. k0+cnt-1 are in buf[:cnt]  (raw kernel: no cuBLAS here)
        t = cp.arange(k0, k0+cnt)*dt; ph = w[:, None]*t[None, :]; Cc = cp.ascontiguousarray(cp.cos(ph)); Cs = cp.ascontiguousarray(cp.sin(ph))
        acc(gd, bd, (np.int32(nf), np.int32(m), np.int32(cnt), buf, Cc, Cs, Xr, Xi))
        if len(keep): kept[k0:k0+cnt] = buf[:cnt][:, keep].get()
    cp.cuda.Device().synchronize(); t0 = time.perf_counter(); pos = 1; k0 = 1          # slot 0 (u^0 = 0) contributes nothing
    for k in range(steps):
        step(g1, bl, (np.int32(n), rp, ci, kv, u, old, a, b, c, f, np.float64(sig[k]), new)); old, u, new = u, new, old
        gat(g2, bl, (np.int32(len(idx)), di, u, buf[pos-k0]))
        pos += 1
        if pos-k0 == chunk: flush(k0, chunk); k0 = pos
    if pos > k0: flush(k0, pos-k0)
    cp.cuda.Device().synchronize(); wall = time.perf_counter()-t0
    X = (Xr+1j*Xi).get().reshape(nf, len(idx), nr)
    meta = dict(n=system.n, defect=system.defect, dofs=n, nnz=int(K.nnz), nr=nr, steps=steps, dt_s=dt, wall_s=wall, s_per_step=wall/max(steps, 1),
                device_estimate_bytes=need, clamp_r_m=system.clamp_r, damping=damping)
    del rp, ci, kv, f, u, old, new, buf, Xr, Xi, a, b, c; cp.get_default_memory_pool().free_all_blocks()
    return X, kept, meta
