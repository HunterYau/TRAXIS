"""Sparse conforming PZT body operator (no dense per-disk blocks), CPU and GPU backends.

Body (Q5 in-plane x Qr through thickness, `pzt_aniso`), conforming to the host patch: bonded-face
DOFs ARE host DOFs, so the tie is an index map. Symmetry-constrained DOFs are removed.

Stiffness  f = K_uu u + B_ui D_ii^-1 B_ui' u  + sum_open g (g.u)/C
           = the electrode-condensed stiffness of `electrode_port` (short circuit, plus the open-circuit
           rank-one term), applied without forming it.
Mass       (D_host + M_b) a = r on the body DOFs (host DOFs elsewhere: a = r / D).
Both solves: Jacobi-preconditioned CG with an iteration count fixed at setup (to 1e-15 relative residual on
random right-hand sides, x1.25 + 2), so the time loop never synchronises with the host. All bodies form one
block-diagonal system. GPU: fused RawKernels (CSR matvec + dot, update + dot, direction), scalars on device,
each operator captured once as a CUDA graph (launch overhead dominates otherwise).
"""
import math
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

_SRC = r'''
#define T 256
__device__ void block_add(double d, double* s) {
    __shared__ double sh[T]; sh[threadIdx.x] = d; __syncthreads();
    for (int o = T/2; o > 0; o >>= 1) { if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x+o]; __syncthreads(); }
    if (threadIdx.x == 0) atomicAdd(s, sh[0]);
}
extern "C" __global__ void csr_dot(const int* p, const int* j, const double* v, const double* x, double* y,
                                   const double* w, double* s, int n, int dot) {
    // one warp per row (8 rows per 256-thread block), coalesced over the row's nonzeros
    __shared__ double sh[8];
    int lane = threadIdx.x & 31, wrp = threadIdx.x >> 5, r = blockIdx.x*8 + wrp; double a = 0.;
    if (r < n) for (int k = p[r]+lane; k < p[r+1]; k += 32) a += v[k]*x[j[k]];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
    if (lane == 0) { double d = 0.; if (r < n) { y[r] = a; if (dot) d = w[r]*a; } sh[wrp] = d; }
    if (!dot) return;
    __syncthreads();
    if (threadIdx.x == 0) { double t = 0.; for (int i = 0; i < 8; ++i) t += sh[i]; atomicAdd(s, t); }
}
extern "C" __global__ void cg_init(const double* b, double* x, double* r, double* z, double* p, const double* dinv,
                                   double* s, int n) {
    int i = blockIdx.x*T + threadIdx.x; double d = 0.;
    if (i < n) { double zi = dinv[i]*b[i]; x[i] = 0.; r[i] = b[i]; z[i] = zi; p[i] = zi; d = b[i]*zi; }
    block_add(d, s);
}
extern "C" __global__ void cg_a(double* x, double* r, double* z, const double* p, const double* q, const double* dinv,
                                const double* sc, double* rz_new, int n) {
    int i = blockIdx.x*T + threadIdx.x; double d = 0.;
    double alpha = sc[1] != 0. ? sc[0]/sc[1] : 0.;
    if (i < n) { x[i] += alpha*p[i]; double ri = r[i]-alpha*q[i]; r[i] = ri; double zi = dinv[i]*ri; z[i] = zi; d = ri*zi; }
    block_add(d, rz_new);
}
extern "C" __global__ void cg_b(double* p, const double* z, const double* sc, int n) {
    int i = blockIdx.x*T + threadIdx.x; if (i >= n) return;
    double beta = sc[0] != 0. ? sc[2]/sc[0] : 0.; p[i] = z[i] + beta*p[i];
}
'''


def build_body(mesh, patch, geometry, quadrant, material, *, z_order, electrical, fixed, first_dof, bond=None, body_damping=None,
               body_mass='consistent'):
    """CPU (scipy) description of one conforming sparse body.
    bond: None (default) = perfect bond (bonded-face body DOFs ARE host DOFs); or a conforming_bond.load_bond(...)
    namespace = zero-thickness spring bond (body face DOFs separate, springs + lumped adhesive mass to the host).
    body_damping: None (default, undamped) or dict(quality_factor=Q, reference_frequency_hz=f): PZT internal loss as a
    stiffness-proportional dashpot C = K_uu/(Q 2 pi f) on the body's mechanical stiffness (loss factor 1/Q at f;
    the electromechanical coupling term is not damped). Integrated with the centred dashpot form in run().
    body_mass: 'consistent' (default, the reference: Gauss-integrated) or 'lumped' (GLL-lumped diagonal mass,
    traxis.pzt_lumped; speedup option (a), off by default)."""
    from traxis.pzt_aniso import assemble
    from traxis.rim_patch import ORDER, conforming_disk
    bm = conforming_disk(mesh, patch, geometry, quadrant, z_order); n = len(bm.points_m); T = geometry.thickness_m
    ns = len(mesh.points); zl = bm.points_m[:, 2]
    lower = np.flatnonzero(abs(zl) < 1e-9*T); upper = np.flatnonzero(abs(zl-T) < 1e-9*T)
    xyz = bm.points_m.copy(); xyz[:, :2] += geometry.center_xy_m; xyz[:, 2] += mesh.thickness
    bfix = np.zeros(3*n, bool)
    if quadrant != 'full':
        bfix[n+np.flatnonzero(abs(xyz[:, 1]) < 1e-12)] = True
        if quadrant == 'quarter': bfix[np.flatnonzero(abs(xyz[:, 0]) < 1e-12)] = True
    tops = np.flatnonzero(abs(mesh.points[:, 2]-mesh.thickness) < 1e-12)
    dist, near = cKDTree(mesh.points[tops, :2]).query(xyz[lower, :2])
    if dist.max() > 1e-9: raise ValueError('body face does not match host nodes')
    hostnode = np.full(n, -1); hostnode[lower] = tops[near]
    keep = np.flatnonzero(~bfix); gmap = np.empty(len(keep), dtype=np.int64); nfree = 0; tied = np.zeros(len(keep), bool)
    for k, d in enumerate(keep):
        node, c = d % n, d//n
        if hostnode[node] >= 0:
            gmap[k] = hostnode[node]+c*ns; tied[k] = True
            if fixed[gmap[k]]: raise ValueError('symmetry mismatch between body and host')
        else: gmap[k] = first_dof+nfree; nfree += 1
    a = assemble(bm, material, ORDER, z_order)
    inside = np.setdiff1d(np.arange(n), np.r_[lower, upper])
    if body_mass not in ('consistent', 'lumped'): raise ValueError(f'unknown body_mass {body_mass!r}')
    Mfull = a.mass
    if body_mass == 'lumped':
        from traxis.pzt_lumped import lumped_mass
        Mfull = lumped_mass(bm, material, ORDER, z_order)
    K = a.stiffness[keep][:, keep].tocsr(); M = Mfull[keep][:, keep].tocsr(); B = a.coupling.tocsr()[keep]
    D = a.dielectric.tocsc(); Dii = D[inside][:, inside].tocsc(); Bui = B[:, inside].tocsr()
    psi = np.zeros(n); psi[upper] = 1.; psi[inside] = -splu(Dii).solve(D[inside][:, upper]@np.ones(len(upper)))
    cap = float(psi@(D@psi)); g = np.asarray(B@psi).ravel()*geometry.poling_sign
    report = dict(quadrant=quadrant, z_order=z_order, nodes=n, mech_dofs=len(keep), free_dofs=nfree,
                  interior_potential=len(inside), capacitance_f=cap, electrical=electrical,
                  nnz=dict(K=K.nnz, M=M.nnz, B=Bui.nnz, D=Dii.nnz), bond='perfect')
    if body_mass != 'consistent': report['body_mass'] = body_mass
    C = None; Kmech = K
    if bond is not None:
        K, M, Bui, g, C, gmap, tied, nfree, report['bond'] = _spring_bond(bm, keep, n, ns, hostnode, gmap, first_dof, K, M, Bui, g,
                                                                           bond, geometry, fixed)
    if body_damping is not None:
        beta = 1/(float(body_damping['quality_factor'])*2*math.pi*float(body_damping['reference_frequency_hz']))
        Cb = beta*Kmech
        if Cb.shape != K.shape: Cb = sparse.bmat([[Cb, None], [None, sparse.csr_matrix((K.shape[0]-Cb.shape[0],)*2)]]).tocsr()
        C = Cb if C is None else (C+Cb).tocsr()
        report['body_damping'] = dict(model='stiffness-proportional, C = K_uu/(Q 2 pi f_ref)', beta_s=beta, **body_damping)
    return SimpleNamespace(K=K, M=M, B=Bui, D=Dii.tocsr(), g=g, cap=cap, electrical=electrical, C=C,
                           gmap=gmap, tied=tied, nfree=nfree, next_dof=first_dof+nfree, report=report)


def _spring_bond(bm, keep, n, ns, hostnode, gmap_tied, first_dof, K, M, Bui, g, bond, geometry, fixed):
    """Spring-bonded body: all kept body DOFs are free; the host DOFs of bonded face nodes are appended as tied
    entries. Returns the augmented K, M, B, g, damper C (or None), gmap, tied, nfree and a report."""
    from traxis.conforming_bond import coverage_factors, face_areas
    areas = face_areas(bm); lower = np.flatnonzero(hostnode >= 0)
    factor = np.zeros(n); f, achieved = coverage_factors(bm.points_m[lower, :2], areas[lower], geometry.radius_m, bond.coverage,
                                                         bond.void_kind, bond.void_seed)
    factor[lower] = f
    nb = len(keep); gmap = first_dof+np.arange(nb, dtype=np.int64)
    rows, hosts, kk, mm = [], [], [], []
    for k, d in enumerate(keep):
        node, c = d % n, d//n
        if hostnode[node] < 0 or factor[node] == 0: continue
        a = areas[node]*factor[node]; h = hostnode[node]+c*ns
        if fixed[h]: raise ValueError('symmetry mismatch between body and host')
        rows.append(k); hosts.append(h); kk.append(a*(bond.constrained_modulus_pa if c == 2 else bond.shear_modulus_pa)/bond.thickness_m)
        mm.append(a*bond.density_kg_m3*bond.thickness_m)
    ne = len(rows); kk = np.array(kk); mm = np.array(mm)
    P = sparse.csr_matrix((np.ones(ne), (rows, np.arange(ne))), shape=(nb, ne)); Kd = sparse.diags(kk)
    Kb = sparse.bmat([[P@Kd@P.T, -P@Kd], [-Kd@P.T, Kd]]).tocsr()
    Kz = sparse.bmat([[K, None], [None, sparse.csr_matrix((ne, ne))]]).tocsr()+Kb
    Mz = (sparse.bmat([[M, None], [None, sparse.csr_matrix((ne, ne))]])+sparse.diags(np.r_[P@(mm/2), mm/2])).tocsr()
    Bz = sparse.vstack([Bui, sparse.csr_matrix((ne, Bui.shape[1]))]).tocsr(); gz = np.r_[g, np.zeros(ne)]
    C = (bond.loss_factor/(2*math.pi*bond.reference_frequency_hz))*Kb if bond.damper else None
    gm = np.r_[gmap, np.array(hosts, dtype=np.int64)]; tied = np.r_[np.zeros(nb, bool), np.ones(ne, bool)]
    face_area = float(areas[lower].sum())
    rep = dict(model='zero-thickness springs (G/t shear, M/t normal) + lumped adhesive mass', material=bond.material,
               thickness_m=bond.thickness_m, loss_factor=bond.loss_factor, damper=bond.damper,
               reference_frequency_hz=bond.reference_frequency_hz, coverage_requested=bond.coverage, coverage_achieved=achieved,
               void_kind=bond.void_kind, bonded_face_area_m2=face_area, bonded_nodes=int((factor[lower] > 0).sum()),
               face_nodes=len(lower), spring_dofs=ne, adhesive_mass_kg=float(mm[::1].sum()/3), used=bond.used)
    return Kz, Mz, Bz, gz, C, gm, tied, nb, rep


def _iterations(A, dinv, tol=1e-15, cap=1000, trials=3):
    rng = np.random.default_rng(7); worst = 0
    for _ in range(trials):
        b = rng.standard_normal(A.shape[0]); x = 0*b; r = b.copy(); z = dinv*r; p = z.copy(); rz = r@z; nb = np.linalg.norm(b)
        for k in range(1, cap+1):
            q = A@p; alpha = rz/(p@q); x += alpha*p; r -= alpha*q
            if np.linalg.norm(r) < tol*nb: break
            z = dinv*r; rz_new = r@z; p = z+(rz_new/rz)*p; rz = rz_new
        worst = max(worst, k)
    if worst >= cap: raise ArithmeticError('CG did not reach roundoff')
    return int(math.ceil(1.25*worst))+2


def _cg_cpu(A, b, dinv, it):
    x = 0*b; r = b.copy(); z = dinv*r; p = z.copy(); rz = r@z
    for _ in range(it):
        q = A@p; pq = p@q; alpha = rz/pq if pq != 0 else 0.; x += alpha*p; r -= alpha*q
        z = dinv*r; rz_new = r@z; beta = rz_new/rz if rz != 0 else 0.; p = z+beta*p; rz = rz_new
    return x


class _Csr:
    def __init__(self, A, cp):
        A = sparse.csr_matrix(A); A.sort_indices(); self.n = A.shape[0]; self.nnz = A.nnz
        self.p, self.j = cp.asarray(A.indptr.astype(np.int32)), cp.asarray(A.indices.astype(np.int32)); self.v = cp.asarray(A.data)

    def bytes(self):
        return self.nnz*12+(self.n+1)*4


class BodyGroup:
    """All bodies as one block-diagonal sparse system; `xp` = numpy (CPU) or cupy (GPU)."""
    def __init__(self, bodies, host_mass, xp, iterations=None):
        """iterations: optional (potential, mass) CG counts; default None = computed at setup."""
        self.xp = xp; nb = len(bodies)
        self.K = sparse.block_diag([b.K for b in bodies], format='csr'); self.M = sparse.block_diag([b.M for b in bodies], format='csr')
        self.B = sparse.block_diag([b.B for b in bodies], format='csr'); self.BT = self.B.T.tocsr()
        self.D = sparse.block_diag([b.D for b in bodies], format='csr')
        Cs = [getattr(b, 'C', None) for b in bodies]
        self.C = None if all(c is None for c in Cs) else sparse.block_diag([c if c is not None else sparse.csr_matrix(b.K.shape) for c, b in zip(Cs, bodies)], format='csr')
        off = np.cumsum([0]+[len(b.gmap) for b in bodies]); self.off = off; N = int(off[-1])
        rows = np.concatenate([np.full(len(b.g), i) for i, b in enumerate(bodies)])
        self.G = sparse.csr_matrix((np.concatenate([b.g for b in bodies]), (rows, np.arange(N))), shape=(nb, N)); self.GT = self.G.T.tocsr()
        self.cap = np.array([b.cap for b in bodies]); self.open = np.array([1/b.cap if b.electrical == 'open' else 0. for b in bodies])
        gmap = np.concatenate([b.gmap for b in bodies]); tied = np.concatenate([b.tied for b in bodies])
        dvec = np.zeros(N); dvec[tied] = host_mass[gmap[tied]]; self.dvec = dvec
        self.A_m = (sparse.diags(dvec)+self.M).tocsr(); self.dinv_m = 1/self.A_m.diagonal(); self.dinv_d = 1/self.D.diagonal()
        if iterations is None: self.it_m = _iterations(self.A_m, self.dinv_m); self.it_d = _iterations(self.D, self.dinv_d)
        else: self.it_d, self.it_m = (int(i) for i in iterations)
        self.gmap = gmap; self.N = N; self.nd = self.D.shape[0]
        if xp is not np: self._gpu_setup()

    def _gpu_setup(self):
        cp = self.xp; mod = cp.RawModule(code=_SRC)
        self.k = {n: mod.get_function(n) for n in ('csr_dot', 'cg_init', 'cg_a', 'cg_b')}
        self.g = {n: _Csr(getattr(self, n), cp) for n in ('K', 'B', 'BT', 'G', 'GT', 'A_m', 'D', 'M')+(('C',) if self.C is not None else ())}
        self.d_dinv_m, self.d_dinv_d = cp.asarray(self.dinv_m), cp.asarray(self.dinv_d); self.d_open = cp.asarray(self.open)
        self.d_cap = cp.asarray(self.cap)
        mk = lambda n: SimpleNamespace(**{k: cp.zeros(n) for k in ('x', 'r', 'z', 'p', 'q')})
        self.w_m, self.w_d = mk(self.N), mk(self.nd)
        self.S_m, self.S_d = cp.zeros(2*self.it_m+4), cp.zeros(2*self.it_d+4)
        self.sv_m = [self.S_m[2*k:] for k in range(self.it_m+1)]; self.sv_d = [self.S_d[2*k:] for k in range(self.it_d+1)]
        self.bt, self.t, self.s = cp.zeros(self.nd), cp.zeros(self.N), cp.zeros(len(self.cap)); self.dummy = cp.zeros(1)
        self.u_in, self.f_out, self.r_in = cp.zeros(self.N), cp.zeros(self.N), cp.zeros(self.N)
        # capture each operator as one CUDA graph (allocation-free; warm-up run first compiles the kernels)
        self.graphs = {}
        for name, fn in (('stiffness', self._stiff_kernels), ('mass', self._mass_kernels)):
            fn(); stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                stream.begin_capture(); fn(); self.graphs[name] = stream.end_capture()
        cp.cuda.Device().synchronize()

    def _stiff_kernels(self):
        u, f = self.u_in, self.f_out
        self._mv('BT', u, self.bt); phi = self._cg('D', self.bt, self.w_d, self.S_d, self.sv_d, self.d_dinv_d, self.it_d)
        self._mv('K', u, f); self._mv('B', phi, self.t); f += self.t
        self._mv('G', u, self.s); self.s *= self.d_open; self._mv('GT', self.s, self.t); f += self.t

    def _mass_kernels(self):
        self._cg('A_m', self.r_in, self.w_m, self.S_m, self.sv_m, self.d_dinv_m, self.it_m)

    def _mv(self, name, x, y, w=None, s=None):
        A = self.g[name]; n = A.n
        self.k['csr_dot'](((n+7)//8,), (256,), (A.p, A.j, A.v, x, y, self.dummy if w is None else w,
                                                   self.dummy if s is None else s, np.int32(n), np.int32(w is not None)))

    def _cg(self, name, b, w, S, sv, dinv, it):
        n = len(b); grid = ((n+255)//256,); S.fill(0.)
        self.k['cg_init'](grid, (256,), (b, w.x, w.r, w.z, w.p, dinv, S, np.int32(n)))
        for k in range(it):
            self._mv(name, w.p, w.q, w.p, sv[k][1:])
            self.k['cg_a'](grid, (256,), (w.x, w.r, w.z, w.p, w.q, dinv, sv[k], sv[k+1], np.int32(n)))
            self.k['cg_b'](grid, (256,), (w.p, w.z, sv[k], np.int32(n)))
        return w.x

    # body-space interface
    def stiffness(self, u):
        if self.xp is np:
            self._last_d = self.BT@u; phi = _cg_cpu(self.D, self._last_d, self.dinv_d, self.it_d); self._last_phi = phi
            return self.K@u+self.B@phi+self.GT@(self.open*(self.G@u))
        self.u_in[...] = u; self.graphs['stiffness'].launch(); return self.f_out

    def mass_solve(self, r, damped=False):
        self._last_mass = 'A_c' if damped else 'A_m'
        if self.xp is np:
            A, dinv, it = (self.A_c, self.dinv_c, self.it_c) if damped else (self.A_m, self.dinv_m, self.it_m)
            self._last_r = r.copy(); self._last_a = _cg_cpu(A, r, dinv, it); return self._last_a
        self.r_in[...] = r; self.graphs['mass_c' if damped else 'mass'].launch(); return self.w_m.x

    def residuals(self):
        """Relative residuals ||b - A x|| / ||b|| of the latest potential and mass solves (0 if b = 0)."""
        xp = self.xp
        mname = getattr(self, '_last_mass', 'A_m'); Am = getattr(self, mname)
        if xp is np: pairs = [(self.D, self._last_d, self._last_phi), (Am, self._last_r, self._last_a)]
        else: pairs = [(self.D, self.bt, self.w_d.x), (Am, self.r_in, self.w_m.x)]
        out = []
        for A, b, x in pairs:
            if xp is np: res = b-A@x
            else:
                res = self.xp.empty(len(b)); self._mv('D' if A is self.D else mname, x, res); res = b-res
            nb = float(xp.sqrt((b*b).sum())); out.append(float(xp.sqrt((res*res).sum()))/nb if nb > 0 else 0.)
        return dict(potential=out[0], mass=out[1])

    def set_damping_dt(self, dt):
        """Centred bond dashpot: build A_c = A_m + dt/2 C (used by mass_solve(..., damped=True)). Only with a damper."""
        if self.C is None or getattr(self, '_dt_c', None) == dt: return
        self._dt_c = dt; self.A_c = (self.A_m+(dt/2)*self.C).tocsr(); self.dinv_c = 1/self.A_c.diagonal()
        self.it_c = _iterations(self.A_c, self.dinv_c)
        if self.xp is not np:
            cp = self.xp; self.g['A_c'] = _Csr(self.A_c, cp); self.d_dinv_c = cp.asarray(self.dinv_c)
            self.S_c = cp.zeros(2*self.it_c+4); self.sv_c = [self.S_c[2*k:] for k in range(self.it_c+1)]
            fn = lambda: self._cg('A_c', self.r_in, self.w_m, self.S_c, self.sv_c, self.d_dinv_c, self.it_c)
            fn(); stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                stream.begin_capture(); fn(); self.graphs['mass_c'] = stream.end_capture()
            cp.cuda.Device().synchronize()

    def damper(self, v):
        """Bond dashpot force C v (body space); only when a damped bond is present."""
        if self.xp is np: return self.C@v
        y = self.xp.empty(self.N); self._mv('C', v, y); return y

    def mass_body(self, v):
        if self.xp is np: return self.M@v
        y = self.xp.empty(self.N); self._mv('M', v, y); return y

    def voltages(self, u):
        if self.xp is np: return (self.G@u)/self.cap
        y = self.xp.empty(len(self.cap)); self._mv('G', u, y); return y/self.d_cap

    def device_bytes(self):
        if self.xp is np: return 0
        return (sum(A.bytes() for A in self.g.values())+8*(11*self.N+6*self.nd)+8*(len(self.S_m)+len(self.S_d)+len(self.gmap)))


class SparseCoupledSlab:
    """Global CD: host on the GPU (mapped-GLL kernel), bodies sparse on 'gpu' or 'cpu'."""
    def __init__(self, base, fixed, bodies, eta_host, *, body_backend='gpu', iterations=None):
        import cupy as cp
        self.cp = cp; self.st = base.stiffness.storage; nh = 3*self.st.ns; D = base.mass_diagonal
        self.nh = nh; self.backend = body_backend
        self.group = BodyGroup(bodies, D, cp if body_backend == 'gpu' else np, iterations)
        self.n = max([nh]+[b.next_dof for b in bodies]); self.Dinv = cp.asarray(np.r_[1/D, np.zeros(self.n-nh)])
        self.Dvec = cp.asarray(np.r_[D, np.zeros(self.n-nh)])
        eta = np.zeros(self.n); eta[:nh] = eta_host
        if np.any(eta[self.group.gmap] != 0): raise ValueError('PZT overlaps the absorbing frame')
        self.eta = eta; keep = np.ones(self.n); keep[:nh][fixed] = 0.; self.keep = cp.asarray(keep)
        self.map = cp.asarray(self.group.gmap); o = self.group.off
        self.gforce = [cp.asarray(np.r_[np.zeros(o[i]), b.g, np.zeros(self.group.N-o[i+1])]) for i, b in enumerate(bodies)]
        self.update = cp.ElementwiseKernel('float64 u, float64 uo, float64 a, float64 c, float64 dt2', 'float64 un',
                                           'un = (2*u - (1-c)*uo + dt2*a)/(1+c)', 'sparse_cd')

    def _get(self, x):
        v = x[self.map]; return v if self.backend == 'gpu' else self.cp.asnumpy(v)

    def _put(self, v):
        return v if self.backend == 'gpu' else self.cp.asarray(v)

    def stiffness(self, x, y):
        self.st._launch(x[:self.nh], y[:self.nh], 1.); y[self.nh:] = 0.
        y[self.map] += self._put(self.group.stiffness(self._get(x)))

    def force(self, i, y, scale):
        y[self.map] += self.gforce[i]*scale

    def mass_solve(self, r, damped=False):
        a = r*self.Dinv; a[self.map] = self._put(self.group.mass_solve(self._get(r), damped)); return a

    def mass_apply(self, v):
        y = v*self.Dvec; y[self.map] += self._put(self.group.mass_body(self._get(v))); return y

    def voltages(self, x):
        return self._put(self.group.voltages(self._get(x)))

    def stable_dt(self, iterations=200):
        cp = self.cp; v = cp.asarray(np.random.default_rng(0).random(self.n)-.5)*self.keep; y = cp.empty(self.n); lam = 0.
        for _ in range(iterations):
            self.stiffness(v, y); w = self.mass_solve(y)*self.keep; lam = float(cp.sqrt((w*w).sum())/cp.sqrt((v*v).sum()))
            v = w/cp.sqrt((w*w).sum())
        return 2/math.sqrt(1.02*lam)

    def run(self, dt, signal_v, steps, *, actuator=0, receivers=(1,), probes=None, energy_every=0, damping=True,
            residual_check_every=0, residual_limit=1e-12, log=print, circuit=None):
        """residual_check_every > 0 (default 0 = off): every that many steps, log the CG residuals of the
        step's potential and mass solves and stop (ArithmeticError) if either exceeds residual_limit.
        circuit (default None = ideal voltage source on `actuator`, open-circuit receivers): external electrical
        network, trapezoidal in time. Bodies it names must be built with electrical='voltage'.
          dict(source_series_ohm=R_s, source_scale=s_a,
               loads={body: dict(capacitance_f=C_L, resistance_ohm=R_L, scale=s_r)})
        scale = full-device charge / modelled charge (quarter body 4, half body 2, full 1); R_s, C_L, R_L are
        full-device values. Generator: (V+V-)/2 = (Vg+Vg-)/2 - R_s s (Q-Q-)/dt; load: s Q + C_L V + int V/R_L = 0,
        with electrode charge Q = C V - g.u (modelled body). Recorded voltages are the electrode voltages."""
        cp = self.cp; n = self.n; c = cp.asarray(self.eta*dt/2 if damping else 0*self.eta); self.residual_log = []
        damped = bool(damping and self.group.C is not None)       # bond dashpot present: centred (implicit-in-C) form
        if damped: self.group.set_damping_dt(dt)
        u = cp.zeros(n); uo = cp.zeros(n); r = cp.empty(n)
        P = len(probes) if probes is not None else 0; pr = None if probes is None else cp.asarray(probes)
        ns = self.nh//3; disp = cp.zeros((steps, 3, P)); volt = cp.zeros((steps, len(receivers))); energy = []
        sig = np.zeros(steps); sig[:min(steps, len(signal_v))] = signal_v[:steps]; rec = list(receivers)
        if circuit is not None:
            cap = self.group.cap; Rs = float(circuit.get('source_series_ohm', 0.)); sa = float(circuit.get('source_scale', 1.))
            loads = {int(i): dict(C=float(v.get('capacitance_f', 0.)), R=float(v.get('resistance_ohm', np.inf)), s=float(v.get('scale', 1.)))
                     for i, v in (circuit.get('loads') or {}).items()}
            for i in [actuator]+list(loads):
                if self.group.open[i] != 0: raise ValueError('circuit bodies must be built with electrical="voltage"')
            Vs_prev = Vg_prev = Qs_prev = 0.; VL = {i: 0. for i in loads}; SL = {i: 0. for i in loads}; vhost = np.zeros((steps, len(rec)))
        for k in range(steps):
            self.stiffness(u, r); r *= -1.
            if circuit is not None:
                gu = cp.asnumpy(self.voltages(u))*cap if (Rs or loads) else np.zeros(len(cap)); now = {}
                a_ = actuator; c_ = Rs*sa/dt
                Vs = (.5*(sig[k]+Vg_prev)-.5*Vs_prev+c_*(gu[a_]+Qs_prev))/(.5+c_*cap[a_])
                Qs_prev = cap[a_]*Vs-gu[a_]; Vs_prev, Vg_prev = Vs, sig[k]; now[a_] = Vs
                if Vs != 0.: self.force(a_, r, -Vs)
                for i, L in loads.items():
                    h = dt/(2*L['R']); V = (L['s']*gu[i]-SL[i]-h*VL[i])/(L['s']*cap[i]+L['C']+h)
                    SL[i] += h*(V+VL[i]); VL[i] = V; now[i] = V
                    if V != 0.: self.force(i, r, -V)
                if k and rec:                      # load voltages belong to u^k: the previous step's record slot
                    for j, i in enumerate(rec):
                        if i in loads: vhost[k-1, j] = now[i]
            if damped:      # (M + dt/2 C)(u+ - 2u + u-)/dt^2 = f - K u - C (u - u-)/dt  (centred dashpot, stable for any C)
                r[self.map] -= self._put(self.group.damper(self._get((u-uo)/dt)))
            if circuit is None and sig[k] != 0.: self.force(actuator, r, -sig[k])
            a = self.mass_solve(r, damped); un = self.update(u, uo, a, c, dt*dt); un *= self.keep
            if energy_every and k % energy_every == 0:
                Ku = cp.empty(n); self.stiffness(un, Ku); v = (un-u)/dt
                energy.append(float(.5*(v*self.mass_apply(v)).sum()+.5*(u*Ku).sum()))
            uo, u = u, un
            if pr is not None:
                for cc in range(3): disp[k, cc] = u[pr+cc*ns]
            if rec:
                if circuit is None: volt[k] = self.voltages(u)[rec]
                else:
                    gv = cp.asnumpy(self.voltages(u)); vhost[k] = [gv[i] for i in rec]
            if residual_check_every and k and k % residual_check_every == 0:
                res = self.group.residuals(); self.residual_log.append(dict(step=k, **res)); log(f'CG residuals at step {k}: {res}')
                if max(res.values()) > residual_limit:
                    raise ArithmeticError(f'CG residual {max(res.values()):.3e} > {residual_limit:.1e} at step {k}')
        cp.cuda.Device().synchronize()
        if circuit is not None:
            if rec and loads:
                gu = cp.asnumpy(self.voltages(u))*cap
                for j, i in enumerate(rec):
                    if i in loads:
                        L = loads[i]; h = dt/(2*L['R']); vhost[-1, j] = (L['s']*gu[i]-SL[i]-h*VL[i])/(L['s']*cap[i]+L['C']+h)
            volt = vhost
        return SimpleNamespace(disp=cp.asnumpy(disp), volt=volt if isinstance(volt, np.ndarray) else cp.asnumpy(volt), energy=np.array(energy))
