"""2-D plane-strain spectral-element strip (research component, new module).

Quadrilateral Qp GLL elements (p = 2..5), GLL quadrature for stiffness and a
diagonal (GLL-lumped) mass, on an affine rectangular grid in (x, z).
- Optional bottom notch: elements inside [x0, x1] x [0, depth] are removed.
- Absorbing layers outside [0, plate_length]: mass-proportional damping
  eta(x) = eta_max s^3 over the layer depth (s = 0 at the plate end).
- Explicit central difference, u+ = (2u - a u- + dt^2 M^-1 (f - K u)) / b,
  with a = 1 - eta dt/2 and b = 1 + eta dt/2 (exact LTI discrete system).
- Optional undamped ME4 / modified-equation fourth-order update (ratio 1):
  u+ = 2u - u- + dt^2 r + dt^4/12 (f'' - A r), r = M^-1 f - A u, A = M^-1 K.
  This is the algebra of fourth_lts_research.me4_step(p=1) and
  time_workload_research.fourth_order_step, re-implemented because those are
  capped at 650/2000 DOFs; equality is unit-tested on a small strip.
Does not modify or import any production solver, integrator or launcher.
"""
from dataclasses import dataclass, field
import time

import numpy as np
from scipy import sparse

from .tensor_hex import line_rule

E, NU, RHO = 68.9e9, .33, 2700.
LAM, MU = E*NU/((1+NU)*(1-2*NU)), E/(2*(1+NU))


def segment_edges(breakpoints, h):
    """Element edges with every breakpoint an edge and every element <= h."""
    edges = [breakpoints[0]]
    for lo, hi in zip(breakpoints[:-1], breakpoints[1:]):
        n = max(1, int(np.ceil((hi-lo)/h-1e-9)))
        edges.extend(lo+(hi-lo)*np.arange(1, n+1)/n)
    return np.asarray(edges)


@dataclass
class Strip:
    order: int
    x_edges: np.ndarray
    z_edges: np.ndarray
    kept: np.ndarray            # (nx_e, nz_e) bool
    points: np.ndarray          # (nodes, 2)
    K: sparse.csr_matrix
    mass: np.ndarray            # per DOF (diagonal)
    eta: np.ndarray             # per DOF damping rate [1/s]
    info: dict = field(default_factory=dict)

    @property
    def dofs(self):
        return 2*len(self.points)

    def node(self, x, z):
        d = np.hypot(self.points[:, 0]-x, self.points[:, 1]-z); i = int(np.argmin(d))
        if d[i] > 1e-12: raise ValueError(f'No node at ({x}, {z})')
        return i


def element_stiffness(order, hx, hz):
    nodes, w, D, *_ = line_rule(order); q = order+1; I = np.eye(q)
    Dx = np.kron(D, I)*(2/hx); Dz = np.kron(I, D)*(2/hz); W = np.diag(np.kron(w, w)*hx*hz/4)
    xx = (LAM+2*MU)*Dx.T@W@Dx+MU*Dz.T@W@Dz; zz = (LAM+2*MU)*Dz.T@W@Dz+MU*Dx.T@W@Dx
    xz = LAM*Dx.T@W@Dz+MU*Dz.T@W@Dx
    n = q*q; K = np.zeros((2*n, 2*n)); K[0::2, 0::2] = xx; K[1::2, 1::2] = zz; K[0::2, 1::2] = xz; K[1::2, 0::2] = xz.T
    return K, np.kron(w, w)*hx*hz/4


def build_strip(order, h, z_edges, *, breakpoints_x, plate_length=.5, notch=None, layer_m=.36, eta_max=None, max_dofs=400000):
    """notch = (x0, x1, depth) for a bottom notch, or None for the intact strip."""
    tick = time.perf_counter(); p = order; q = p+1
    xb = sorted(set([-layer_m, 0., plate_length, plate_length+layer_m]+list(breakpoints_x)+([notch[0], notch[1]] if notch else [])))
    xe = segment_edges(xb, h); ze = np.asarray(z_edges, float)
    if notch and min(abs(ze-notch[2])) > 1e-12: raise ValueError('Notch depth must be a z edge')
    nxe, nze = len(xe)-1, len(ze)-1
    nodes1, w1, *_ = line_rule(p)
    gx = np.concatenate([xe[i]+(nodes1[:-1]+1)/2*(xe[i+1]-xe[i]) for i in range(nxe)]+[[xe[-1]]])
    gz = np.concatenate([ze[i]+(nodes1[:-1]+1)/2*(ze[i+1]-ze[i]) for i in range(nze)]+[[ze[-1]]])
    if 2*len(gx)*len(gz) > max_dofs: raise MemoryError('Strip exceeds the component DOF cap')
    xc = (xe[:-1]+xe[1:])/2; zc = (ze[:-1]+ze[1:])/2
    kept = np.ones((nxe, nze), bool)
    if notch: kept &= ~((xc[:, None] > notch[0]) & (xc[:, None] < notch[1]) & (zc[None, :] < notch[2]))
    grid = np.arange(len(gx)*len(gz)).reshape(len(gx), len(gz))
    elements = np.array([grid[i*p:i*p+q, k*p:k*p+q].ravel() for i in range(nxe) for k in range(nze) if kept[i, k]])
    used = np.unique(elements); lookup = -np.ones(grid.size, int); lookup[used] = np.arange(len(used)); elements = lookup[elements]
    X, Z = np.meshgrid(gx, gz, indexing='ij'); points = np.c_[X.ravel(), Z.ravel()][used]
    sizes = [(xe[i+1]-xe[i], ze[k+1]-ze[k]) for i in range(nxe) for k in range(nze) if kept[i, k]]
    cache = {}; rows = []; cols = []; vals = []; mass = np.zeros(len(points))
    for e, (hx, hz) in zip(elements, sizes):
        key = (round(hx, 15), round(hz, 15))
        if key not in cache: cache[key] = element_stiffness(p, hx, hz)
        Ke, me = cache[key]; dof = np.empty(2*len(e), int); dof[0::2] = 2*e; dof[1::2] = 2*e+1
        rows.append(np.repeat(dof, len(dof))); cols.append(np.tile(dof, len(dof))); vals.append(Ke.ravel()); np.add.at(mass, e, RHO*me)
    K = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2*len(points),)*2)
    K.sum_duplicates()
    if eta_max is None: eta_max = 9*5400*4/layer_m   # ~1e-4 round-trip amplitude for S0 in a cubic layer
    s = np.clip(np.maximum(-points[:, 0], points[:, 0]-plate_length)/layer_m, 0, 1); eta = np.repeat(eta_max*s**3, 2)
    return Strip(p, xe, ze, kept, points, K, np.repeat(mass, 2), eta,
                 dict(order=p, h_m=h, z_edges_m=list(ze), notch=notch, layer_m=layer_m, eta_max=eta_max, dofs=2*len(points),
                      nnz=int(K.nnz), elements=int(kept.sum()), max_element_dx_m=float(np.diff(xe).max()), build_s=time.perf_counter()-tick))


_KERNEL = r"""
extern "C" __global__ void cd_step(const int n, const int* rp, const int* ci, const double* kv,
    const double* u, const double* old, const double* a, const double* b, const double* c,
    const double* f, const double amp, double* out){
  int i = blockDim.x*blockIdx.x+threadIdx.x; if(i>=n) return;
  double s = 0.; for(int j=rp[i]; j<rp[i+1]; ++j) s += kv[j]*u[ci[j]];
  out[i] = (2.*u[i]-a[i]*old[i]+c[i]*(f[i]*amp-s))/b[i];
}
extern "C" __global__ void spmv(const int n, const int* rp, const int* ci, const double* kv,
    const double* x, const double* scale, double* out){
  int i = blockDim.x*blockIdx.x+threadIdx.x; if(i>=n) return;
  double s = 0.; for(int j=rp[i]; j<rp[i+1]; ++j) s += kv[j]*x[ci[j]];
  out[i] = scale[i]*s;
}
"""


class _GPU:
    """CSR operator on the device with raw kernels (no cuSPARSE dependency)."""
    def __init__(self, K):
        import cupy as cp
        self.cp = cp; self.n = K.shape[0]; K = K.tocsr()
        self.rp = cp.asarray(K.indptr.astype(np.int32)); self.ci = cp.asarray(K.indices.astype(np.int32)); self.kv = cp.asarray(K.data)
        mod = cp.RawModule(code=_KERNEL); self.step = mod.get_function('cd_step'); self.mv = mod.get_function('spmv')
        self.grid = ((self.n+255)//256,); self.block = (256,)

    def spmv(self, x, scale, out):
        self.mv(self.grid, self.block, (np.int32(self.n), self.rp, self.ci, self.kv, x, scale, out))


def consistent_mass(strip):
    """Consistent (exactly integrated) mass matrix on the same nodes/elements, for
    comparison with archived consistent-mass Q2 runs. Sparse, per-component."""
    p = strip.order; q = p+1; *_, mass1, _, _ = line_rule(p); xe, ze = strip.x_edges, strip.z_edges
    gx = np.unique(np.round(strip.points[:, 0], 13)); lookup = {}
    for i, (x, z) in enumerate(np.round(strip.points, 13)): lookup[(x, z)] = i
    nodes1 = line_rule(p)[0]; rows = []; cols = []; vals = []
    for i in range(len(xe)-1):
        for k in range(len(ze)-1):
            if not strip.kept[i, k]: continue
            hx, hz = xe[i+1]-xe[i], ze[k+1]-ze[k]
            xs = np.round(xe[i]+(nodes1+1)/2*hx, 13); zs = np.round(ze[k]+(nodes1+1)/2*hz, 13)
            e = np.array([lookup[(a_, b_)] for a_ in xs for b_ in zs]); Me = RHO*np.kron(mass1*hx/2, mass1*hz/2)
            for c in (0, 1):
                d = 2*e+c; rows.append(np.repeat(d, len(d))); cols.append(np.tile(d, len(d))); vals.append(Me.ravel())
    M = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(strip.dofs,)*2); M.sum_duplicates()
    return M


def run_consistent(strip, load, signal, dt, record_dofs, *, damping=True):
    """Central difference with the consistent mass M (factorized once, CPU):
    (M/dt^2 + C/2dt) u+ = M/dt^2 (2u - u-) + C/2dt u- - K u + f, C = diag(eta * lumped mass)."""
    from scipy.sparse.linalg import splu
    M = consistent_mass(strip); C = sparse.diags((strip.eta if damping else 0*strip.eta)*strip.mass)
    A = splu((M/dt**2+C/(2*dt)).tocsc()); sig = np.asarray(signal, float); f = np.asarray(load, float)
    u = np.zeros(strip.dofs); old = np.zeros(strip.dofs); idx = np.asarray(record_dofs); rec = np.zeros((len(sig)+1, len(idx)))
    tick = time.perf_counter()
    for n in range(len(sig)):
        new = A.solve(M@(2*u-old)/dt**2+C@old/(2*dt)-strip.K@u+f*sig[n]); old, u = u, new; rec[n+1] = u[idx]
    return rec, dict(wall_s=time.perf_counter()-tick, steps=len(sig), dt_s=dt, dofs=strip.dofs, method='cd-consistent', damping=damping, device='cpu')


def stable_dt(strip, iterations=300, seed=0):
    """Central-difference limit 2/sqrt(lambda_max(M^-1 K)) by power iteration on the
    symmetric form M^-1/2 K M^-1/2; a 2 % safety margin covers the estimate."""
    s = 1/np.sqrt(strip.mass); v = np.random.default_rng(seed).standard_normal(strip.dofs); lam = 0.
    for _ in range(iterations):
        w = s*(strip.K@(s*v)); lam = float(np.linalg.norm(w)/np.linalg.norm(v)); v = w/np.linalg.norm(w)
    return 2/np.sqrt(lam*1.02), lam


def memory_estimate_bytes(strip, steps, channels):
    return int(strip.K.nnz*12+strip.dofs*8*8+(steps+1)*channels*8)


def run(strip, load, signal, dt, record_dofs, *, damping=True, method='cd', signal_second=None, use_gpu=True):
    """load: per-DOF force pattern; signal: force amplitude per step (len = steps).
    Returns records (steps+1, len(record_dofs)) at t = n dt."""
    steps = len(signal); sig = np.asarray(signal, float); m_inv = 1/strip.mass
    eta = strip.eta if damping else np.zeros(strip.dofs); a = 1-eta*dt/2; b = 1+eta*dt/2; c = dt*dt*m_inv
    if method == 'me4':
        if damping: raise ValueError('ME4 comparison is undamped')
        sig2 = np.asarray(signal_second, float)
    tick = time.perf_counter()
    if use_gpu:
        G = _GPU(strip.K); xp = G.cp
        a, b, c, f, m_inv_d = (xp.asarray(v, dtype=float) for v in (a, b, c, load, m_inv))
        u, old, new = (xp.zeros(strip.dofs) for _ in range(3)); r = xp.zeros(strip.dofs); Ar = xp.zeros(strip.dofs); Ku = xp.zeros(strip.dofs)
        idx = xp.asarray(np.asarray(record_dofs)); rec = xp.zeros((steps+1, len(record_dofs))); ones = xp.ones(strip.dofs)
        for n in range(steps):
            if method == 'cd':
                G.step(G.grid, G.block, (np.int32(G.n), G.rp, G.ci, G.kv, u, old, a, b, c, f, np.float64(sig[n]), new))
            else:
                G.spmv(u, ones, Ku); r[...] = m_inv_d*(f*sig[n]-Ku); G.spmv(r, m_inv_d, Ar)
                new[...] = 2*u-old+dt*dt*r+dt**4/12*(m_inv_d*f*sig2[n]-Ar)
            old, u, new = u, new, old; rec[n+1] = u[idx]
    else:
        xp = np; K = strip.K; f = np.asarray(load, float); u = np.zeros(strip.dofs); old = np.zeros(strip.dofs)
        idx = np.asarray(record_dofs); rec = np.zeros((steps+1, len(record_dofs)))
        for n in range(steps):
            Ku = K@u
            if method == 'cd':
                new = (2*u-a*old+c*(f*sig[n]-Ku))/b
            else:
                r = m_inv*(f*sig[n]-Ku); new = 2*u-old+dt*dt*r+dt**4/12*(m_inv*f*sig2[n]-m_inv*(K@r))
            old, u = u, new; rec[n+1] = u[idx]
    out = rec.get() if xp is not np else rec
    return out, dict(wall_s=time.perf_counter()-tick, steps=steps, dt_s=dt, dofs=strip.dofs, method=method, damping=damping, device='gpu' if use_gpu else 'cpu')
