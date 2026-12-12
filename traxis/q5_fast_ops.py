"""TEST-ONLY speed options for the Q5 coupled slab (research module; nothing in the qualified setup uses it, and every
option is off unless explicitly requested).

* `FastPlateStorage`      deterministic plate stiffness (element-local buffer + fixed-order gather, as
                          `traxis.deterministic_mapped`) with two optional changes:
                            affine=True  constant-geometry fast path: axis-aligned uniform cells read one (jx, jy, jz, det)
                                         row per geometry class instead of a 3x3 inverse Jacobian and a weight per GLL point
                                         (geometry is stored only for the remaining cells);
                            fp32=True    element arithmetic and geometry in FP32; state, nodal accumulation (gather) and all
                                         PZT solves stay FP64.
                          With both off it is bitwise identical to `DeterministicMappedStorage` (tested).
* `DeterministicBodyGroup` the sparse PZT body group with deterministic CG dot products: every block writes its partial
                          sum to a buffer and one fixed-order kernel reduces it (no atomicAdd), so the body solves are
                          bitwise reproducible run to run.
* `FastSlab`              `SparseCoupledSlab` with an optional deterministic body group, an optional plate storage, and
                          `run_fused`: the same arithmetic as `SparseCoupledSlab.run` in fewer passes
                            - plate kernel with scale -1 instead of `r *= -1` (negation is exact);
                            - dashpot velocity (u - uo)/dt formed on the body DOFs only (gather first);
                            - r D^-1, the central-difference update and the constraint mask in one pass (body DOFs
                              overwritten by a second small pass with the body acceleration);
                            - device-resident probe / receiver index arrays (one gather per record row).
                          It is bitwise identical to `run` (up to the sign of zero; tested).
"""
import math
from types import SimpleNamespace

import numpy as np

from traxis.sparse_pzt import BodyGroup, SparseCoupledSlab

# ------------------------------------------------------------------------------------------------- plate stiffness
_PLATE = r'''
#ifndef REAL
#define REAL double
#endif
#define N3 LOCAL_NODES
// general cells: the production mapped-GLL arithmetic (traxis.gpu_mapped_tensor) in type REAL, element-local output
// (as traxis.deterministic_mapped). Element e = list[b]; geometry row g = b (geometry stored for the listed cells only).
extern "C" __global__ void general(const REAL* D, const int* ids, const REAL* inverse, const REAL* volume,
                                   const double* x, double* contrib, long long ns, REAL lam, REAL mu, double scale, int ne,
                                   const int* list) {
    int b = blockIdx.x, t = threadIdx.x; if (b >= ne) return;
    int e = list[b]; const int q = 6, n = N3;
    __shared__ REAL u[3*N3], flux[9*N3];
    int i = t/(q*q), j = (t/q)%q, k = t%q; long long node = 0;
    if (t < n) { node = ids[(long long)e*n+t]; for (int c = 0; c < 3; ++c) u[c*n+t] = (REAL)x[node+c*ns]; }
    __syncthreads();
    if (t < n) {
        const REAL* J = inverse+((long long)b*n+t)*9; REAL g[9];
        for (int c = 0; c < 3; ++c) {
            REAL dx = 0., dy = 0., dz = 0.;
            for (int l = 0; l < q; ++l) {
                dx += D[i*q+l]*u[c*n+(l*q+j)*q+k];
                dy += D[j*q+l]*u[c*n+(i*q+l)*q+k];
                dz += D[k*q+l]*u[c*n+(i*q+j)*q+l];
            }
            for (int bb = 0; bb < 3; ++bb) g[c*3+bb] = dx*J[bb]+dy*J[3+bb]+dz*J[6+bb];
        }
        REAL trace = g[0]+g[4]+g[8], weight = volume[(long long)b*n+t];
        for (int c = 0; c < 3; ++c) for (int a = 0; a < 3; ++a) {
            REAL value = 0.;
            for (int bb = 0; bb < 3; ++bb) {
                REAL stress = mu*(g[c*3+bb]+g[bb*3+c]);
                if (c == bb) stress += lam*trace;
                value += stress*J[a*3+bb];
            }
            flux[(c*3+a)*n+t] = weight*value;
        }
    }
    __syncthreads();
    if (t < n) for (int c = 0; c < 3; ++c) {
        REAL value = 0.;
        for (int l = 0; l < q; ++l) {
            value += D[l*q+i]*flux[(c*3)*n+(l*q+j)*q+k];
            value += D[l*q+j]*flux[(c*3+1)*n+(i*q+l)*q+k];
            value += D[l*q+k]*flux[(c*3+2)*n+(i*q+j)*q+l];
        }
        contrib[((long long)e*3+c)*n+t] = scale*(double)value;
    }
}
// constant-geometry cells: inverse Jacobian diag(jx, jy, jz) and det per class (tab row: jx, jy, jz, det)
extern "C" __global__ void affine(const REAL* D, const REAL* w1, const int* ids, const int* cls, const REAL* tab,
                                  const double* x, double* contrib, long long ns, REAL lam, REAL mu, double scale, int ne,
                                  const int* list) {
    int b = blockIdx.x, t = threadIdx.x; if (b >= ne) return;
    int e = list[b]; const int q = 6, n = N3;
    __shared__ REAL u[3*N3], flux[9*N3];
    int i = t/(q*q), j = (t/q)%q, k = t%q; long long node = 0;
    if (t < n) { node = ids[(long long)e*n+t]; for (int c = 0; c < 3; ++c) u[c*n+t] = (REAL)x[node+c*ns]; }
    __syncthreads();
    if (t < n) {
        const REAL* T = tab+4*cls[b]; REAL jj[3] = {T[0], T[1], T[2]}; REAL g[9];
        for (int c = 0; c < 3; ++c) {
            REAL dx = 0., dy = 0., dz = 0.;
            for (int l = 0; l < q; ++l) {
                dx += D[i*q+l]*u[c*n+(l*q+j)*q+k];
                dy += D[j*q+l]*u[c*n+(i*q+l)*q+k];
                dz += D[k*q+l]*u[c*n+(i*q+j)*q+l];
            }
            g[c*3] = dx*jj[0]; g[c*3+1] = dy*jj[1]; g[c*3+2] = dz*jj[2];
        }
        REAL trace = g[0]+g[4]+g[8], weight = w1[i]*w1[j]*w1[k]*T[3];
        for (int c = 0; c < 3; ++c) for (int a = 0; a < 3; ++a) {
            REAL stress = mu*(g[c*3+a]+g[a*3+c]); if (c == a) stress += lam*trace;
            flux[(c*3+a)*n+t] = weight*(stress*jj[a]);
        }
    }
    __syncthreads();
    if (t < n) for (int c = 0; c < 3; ++c) {
        REAL value = 0.;
        for (int l = 0; l < q; ++l) {
            value += D[l*q+i]*flux[(c*3)*n+(l*q+j)*q+k];
            value += D[l*q+j]*flux[(c*3+1)*n+(i*q+l)*q+k];
            value += D[l*q+k]*flux[(c*3+2)*n+(i*q+j)*q+l];
        }
        contrib[((long long)e*3+c)*n+t] = scale*(double)value;
    }
}
'''


def uniform_cells(inverse, volume, order=5, rtol=1e-10):
    """Axis-aligned cells with constant inverse Jacobian and det (to rtol: the computed per-node geometry of a box carries
    ~1e-12 relative roundoff, so 1e-12 rejected about half of the true boxes in a first version). Returns (mask, class per cell (-1 = general),
    table (classes x 4: jx, jy, jz, det))."""
    from traxis.tensor_hex import line_rule
    _, w, *_ = line_rule(order)
    diag = inverse[:, :, [0, 1, 2], [0, 1, 2]]; scale = np.abs(diag).max()
    off = np.abs(inverse).sum(axis=(2, 3))-np.abs(diag).sum(axis=2)
    dets = volume/np.einsum('i,j,k->ijk', w, w, w).ravel()[None]
    const = ((np.abs(diag-diag[:, :1]).max(axis=(1, 2)) <= rtol*scale) & (off.max(axis=1) <= rtol*scale)
             & (np.abs(dets-dets[:, :1]).max(axis=1) <= rtol*np.abs(dets[:, :1]).ravel()))
    keys = np.c_[diag[:, 0], dets[:, :1]]; cls = np.full(len(inverse), -1, np.int64)
    if const.any():
        kn = keys[const]/np.abs(keys[const]).max(axis=0)
        _, first, inv_ = np.unique(np.round(kn, 10), axis=0, return_index=True, return_inverse=True)
        cls[const] = inv_.ravel(); tab = keys[const][first]
        # a class value must reproduce every member to rtol (else the cell stays general)
        bad = np.abs(keys[const]-tab[inv_.ravel()]).max(axis=1) > rtol*np.abs(tab[inv_.ravel()]).max(axis=1)
        if bad.any(): idx = np.flatnonzero(const)[bad]; const[idx] = False; cls[idx] = -1
    else: tab = np.zeros((0, 4))
    return const, cls, tab


class FastPlateStorage:
    """Deterministic plate stiffness with the optional constant-geometry path and FP32 element arithmetic (see module
    docstring). `_launch(values, result, stiffness_scale)` as `DeterministicMappedStorage`."""

    def __init__(self, cp, elements, inverse, volume, material, ns, *, affine=False, fp32=False, order=5):
        from traxis.deterministic_mapped import _GATHER
        from traxis.tensor_hex import line_rule
        if order != 5: raise ValueError('order 5 only')
        self.cp = cp; ids = np.asarray(elements, dtype=np.int64); ne = len(ids); n = (order+1)**3; self.n = n; self.ne = ne; self.ns = ns
        self.real = np.float32 if fp32 else np.float64; self.affine = affine; self.fp32 = fp32
        _, w, Dm, *_ = line_rule(order)
        self.D = cp.asarray(np.ascontiguousarray(Dm), dtype=self.real); self.w1 = cp.asarray(w, dtype=self.real)
        self.lam, self.mu = material.lame; self.indices = cp.asarray(ids, dtype=cp.int32)
        if affine: const, cls, tab = uniform_cells(inverse, volume, order)
        else: const, cls, tab = np.zeros(ne, bool), np.full(ne, -1), np.zeros((0, 4))
        gen = np.flatnonzero(~const).astype(np.int32); uni = np.flatnonzero(const).astype(np.int32)
        self.gen, self.uni = cp.asarray(gen), cp.asarray(uni); self.n_gen, self.n_uni = len(gen), len(uni)
        self.inverse = cp.asarray(np.ascontiguousarray(inverse[gen]), dtype=self.real)
        self.volume = cp.asarray(np.ascontiguousarray(volume[gen]), dtype=self.real)
        self.cls = cp.asarray(cls[uni].astype(np.int32)); self.tab = cp.asarray(np.ascontiguousarray(tab), dtype=self.real)
        self.report = dict(elements=ne, uniform_cells=int(len(uni)), uniform_fraction=float(len(uni)/ne), classes=int(len(tab)),
                           arithmetic='fp32' if fp32 else 'fp64', geometry_bytes=int(self.inverse.nbytes+self.volume.nbytes+self.tab.nbytes))
        flat = ids.ravel(); e = np.repeat(np.arange(ne, dtype=np.int64), n); t = np.tile(np.arange(n, dtype=np.int64), ne)
        o = np.lexsort((e, flat)); ptr = np.zeros(ns+1, dtype=np.int64); np.add.at(ptr, flat+1, 1); ptr = np.cumsum(ptr)
        self.ptr = cp.asarray(ptr); self.base = cp.asarray(e[o]*3*n+t[o]); self.contrib = cp.zeros(ne*3*n)
        opts = ('--std=c++11', f'-DLOCAL_NODES={n}')+(('-DREAL=float',) if fp32 else ())
        mod = cp.RawModule(code=_PLATE, options=opts)
        self.k_gen, self.k_aff = mod.get_function('general'), mod.get_function('affine')
        self.k_gather = cp.RawKernel(_GATHER, 'gather')

    def device_bytes(self):
        return int(sum(a.nbytes for a in (self.D, self.w1, self.indices, self.gen, self.uni, self.inverse, self.volume, self.cls,
                                           self.tab, self.ptr, self.base, self.contrib)))

    def _launch(self, values, result, stiffness_scale=0., mass_scale=0., *, inverse=False):
        if inverse or mass_scale != 0.: raise ValueError('stiffness only')
        R = self.real; lam, mu = R(self.lam), R(self.mu); s = np.float64(stiffness_scale); ns = np.int64(self.ns)
        if self.n_gen:
            self.k_gen((self.n_gen,), (256,), (self.D, self.indices, self.inverse, self.volume, values, self.contrib, ns, lam, mu, s,
                                               np.int32(self.n_gen), self.gen))
        if self.n_uni:
            self.k_aff((self.n_uni,), (256,), (self.D, self.w1, self.indices, self.cls, self.tab, values, self.contrib, ns, lam, mu, s,
                                               np.int32(self.n_uni), self.uni))
        self.k_gather(((3*self.ns+255)//256,), (256,), (self.ptr, self.base, self.contrib, result, ns, np.int32(self.n)))


def plate_storage(mesh, material, *, defect, affine=False, fp32=False):
    """FastPlateStorage on the same elements as `layout_slab.host_system(mesh, material, defect=defect)`."""
    import cupy as cp
    from traxis.recess_slab import geometry
    keep = ~mesh.recess_elements if defect else np.ones(len(mesh.elements), bool)
    inv, vol, *_ = geometry(mesh, keep)
    return FastPlateStorage(cp, mesh.elements[keep], inv, vol, material, len(mesh.points), affine=affine, fp32=fp32)


# ------------------------------------------------------------------------------------------------- deterministic body CG
_DET = r'''
#define T 256
__device__ void block_part(double d, double* part) {
    __shared__ double sh[T]; sh[threadIdx.x] = d; __syncthreads();
    for (int o = T/2; o > 0; o >>= 1) { if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x+o]; __syncthreads(); }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}
extern "C" __global__ void csr_dot_p(const int* p, const int* j, const double* v, const double* x, double* y,
                                     const double* w, double* part, int n, int dot) {
    __shared__ double sh[8];
    int lane = threadIdx.x & 31, wrp = threadIdx.x >> 5, r = blockIdx.x*8 + wrp; double a = 0.;
    if (r < n) for (int k = p[r]+lane; k < p[r+1]; k += 32) a += v[k]*x[j[k]];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
    if (lane == 0) { double d = 0.; if (r < n) { y[r] = a; if (dot) d = w[r]*a; } sh[wrp] = d; }
    if (!dot) return;
    __syncthreads();
    if (threadIdx.x == 0) { double t = 0.; for (int i = 0; i < 8; ++i) t += sh[i]; part[blockIdx.x] = t; }
}
extern "C" __global__ void cg_init_p(const double* b, double* x, double* r, double* z, double* p, const double* dinv,
                                     double* part, int n) {
    int i = blockIdx.x*T + threadIdx.x; double d = 0.;
    if (i < n) { double zi = dinv[i]*b[i]; x[i] = 0.; r[i] = b[i]; z[i] = zi; p[i] = zi; d = b[i]*zi; }
    block_part(d, part);
}
extern "C" __global__ void cg_a_p(double* x, double* r, double* z, const double* p, const double* q, const double* dinv,
                                  const double* sc, double* part, int n) {
    int i = blockIdx.x*T + threadIdx.x; double d = 0.;
    double alpha = sc[1] != 0. ? sc[0]/sc[1] : 0.;
    if (i < n) { x[i] += alpha*p[i]; double ri = r[i]-alpha*q[i]; r[i] = ri; double zi = dinv[i]*ri; z[i] = zi; d = ri*zi; }
    block_part(d, part);
}
// fixed-order reduction of nb block partials into *s (one block of T threads; strided sums in index order, then a tree)
extern "C" __global__ void reduce_fixed(const double* part, int nb, double* s) {
    __shared__ double sh[T]; double a = 0.;
    for (int i = threadIdx.x; i < nb; i += T) a += part[i];
    sh[threadIdx.x] = a; __syncthreads();
    for (int o = T/2; o > 0; o >>= 1) { if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x+o]; __syncthreads(); }
    if (threadIdx.x == 0) *s = sh[0];
}
'''


class DeterministicBodyGroup(BodyGroup):
    """BodyGroup whose CG dot products are reduced in a fixed order (bitwise reproducible); same CG otherwise."""

    def _gpu_setup(self):
        cp = self.xp; mod = cp.RawModule(code=_DET)
        self.kd = {n: mod.get_function(n) for n in ('csr_dot_p', 'cg_init_p', 'cg_a_p', 'reduce_fixed')}
        nmax = max(self.N, self.nd); self.part = cp.zeros(max((nmax+7)//8, (nmax+255)//256)+1)
        super()._gpu_setup()

    def _mv(self, name, x, y, w=None, s=None):
        if w is None: return super()._mv(name, x, y)
        A = self.g[name]; n = A.n; nb = (n+7)//8
        self.kd['csr_dot_p']((nb,), (256,), (A.p, A.j, A.v, x, y, w, self.part, np.int32(n), np.int32(1)))
        self.kd['reduce_fixed']((1,), (256,), (self.part, np.int32(nb), s))

    def _cg(self, name, b, w, S, sv, dinv, it):
        n = len(b); nb = (n+255)//256; grid = (nb,); S.fill(0.)
        self.kd['cg_init_p'](grid, (256,), (b, w.x, w.r, w.z, w.p, dinv, self.part, np.int32(n)))
        self.kd['reduce_fixed']((1,), (256,), (self.part, np.int32(nb), S))
        for k in range(it):
            self._mv(name, w.p, w.q, w.p, sv[k][1:])
            self.kd['cg_a_p'](grid, (256,), (w.x, w.r, w.z, w.p, w.q, dinv, sv[k], self.part, np.int32(n)))
            self.kd['reduce_fixed']((1,), (256,), (self.part, np.int32(nb), sv[k+1]))
            self.k['cg_b'](grid, (256,), (w.p, w.z, sv[k], np.int32(n)))
        return w.x

    def device_bytes(self):
        return super().device_bytes()+int(self.part.nbytes)


# ------------------------------------------------------------------------------------------------- slab
_FUSED = r'''
extern "C" __global__ void body_velocity(const long long* map, const double* u, const double* uo, double dt, double* v, int nb) {
    int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return; long long m = map[i]; v[i] = (u[m]-uo[m])/dt;
}
extern "C" __global__ void scatter_sub(const long long* map, double* r, const double* f, const double* d, int nb, int with_d) {
    int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return; long long m = map[i];
    double x = r[m]-f[i]; if (with_d) x = x-d[i]; r[m] = x;
}
extern "C" __global__ void body_update(const long long* map, const double* u, const double* uo, const double* a, const double* c,
                                       const double* keep, double dt2, double* un, int nb) {
    int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return; long long m = map[i];
    double ci = c[m]; double t = (2*u[m] - (1-ci)*uo[m] + dt2*a[i])/(1+ci); un[m] = t*keep[m];
}
'''


class FastSlab(SparseCoupledSlab):
    """SparseCoupledSlab with test-only options: deterministic body CG (det_cg), a replacement plate storage (plate),
    and `run_fused` (see module docstring). Defaults reproduce SparseCoupledSlab exactly."""

    def __init__(self, base, fixed, bodies, eta_host, *, iterations=None, det_cg=False, plate=None):
        import cupy as cp
        self.cp = cp; self.st = base.stiffness.storage if plate is None else plate; nh = 3*self.st.ns
        D = base.mass_diagonal; self.nh = nh; self.backend = 'gpu'
        self.group = (DeterministicBodyGroup if det_cg else BodyGroup)(bodies, D, cp, iterations)
        self.n = max([nh]+[b.next_dof for b in bodies]); self.Dinv = cp.asarray(np.r_[1/D, np.zeros(self.n-nh)])
        self.Dvec = cp.asarray(np.r_[D, np.zeros(self.n-nh)])
        eta = np.zeros(self.n); eta[:nh] = eta_host
        if np.any(eta[self.group.gmap] != 0): raise ValueError('PZT overlaps the absorbing frame')
        self.eta = eta; keep = np.ones(self.n); keep[:nh][fixed] = 0.; self.keep = cp.asarray(keep)
        if len(np.unique(self.group.gmap)) != len(self.group.gmap): raise ValueError('body DOF map must be unique (fused scatter)')
        self.map = cp.asarray(self.group.gmap); o = self.group.off
        self.gforce = [cp.asarray(np.r_[np.zeros(o[i]), b.g, np.zeros(self.group.N-o[i+1])]) for i, b in enumerate(bodies)]
        self.update = cp.ElementwiseKernel('float64 u, float64 uo, float64 a, float64 c, float64 dt2', 'float64 un',
                                           'un = (2*u - (1-c)*uo + dt2*a)/(1+c)', 'sparse_cd')
        self.options = dict(det_cg=bool(det_cg), plate=None if plate is None else plate.report)
        self._fk = None

    def _fused_kernels(self):
        cp = self.cp
        if self._fk is None:
            mod = cp.RawModule(code=_FUSED)
            self._fk = {n: mod.get_function(n) for n in ('body_velocity', 'scatter_sub', 'body_update')}
            self._cd_all = cp.ElementwiseKernel(
                'float64 r, float64 dinv, float64 u, float64 uo, float64 c, float64 keep, float64 dt2', 'float64 un',
                'double a = r*dinv; double t = (2*u - (1-c)*uo + dt2*a)/(1+c); un = t*keep', 'fused_cd')
            self.map64 = self.map.astype(cp.int64)
        return self._fk

    def run_fused(self, dt, signal_v, steps, *, actuator=0, receivers=(1,), probes=None, damping=True, residual_check_every=0,
                  residual_limit=1e-12, log=print):
        """Same physics and arithmetic as SparseCoupledSlab.run (circuit=None, energy_every=0), fused passes."""
        cp = self.cp; n = self.n; nh = self.nh; g = self.group; K = self._fused_kernels(); m64 = self.map64; nb = int(len(m64))
        grid = ((nb+255)//256,); c = cp.asarray(self.eta*dt/2 if damping else 0*self.eta); self.residual_log = []
        damped = bool(damping and g.C is not None)
        if damped: g.set_damping_dt(dt)
        u = cp.zeros(n); uo = cp.zeros(n); r = cp.empty(n); un_buf = cp.empty(n); vb = cp.empty(nb); dummy = cp.zeros(1)
        P = len(probes) if probes is not None else 0; ns = nh//3
        idx = None if probes is None else cp.asarray(np.concatenate([np.asarray(probes)+cc*ns for cc in range(3)]))
        disp = cp.zeros((steps, 3, P)); rec = cp.asarray(np.asarray(receivers, np.int64)); nrec = len(receivers)
        volt = cp.zeros((steps, nrec)); sig = np.zeros(steps); sig[:min(steps, len(signal_v))] = signal_v[:steps]; dt2 = dt*dt
        for k in range(steps):
            self.st._launch(u[:nh], r[:nh], -1.); r[nh:] = 0.
            fb = g.stiffness(u[self.map])                                       # body stiffness (graph), body space
            if damped:
                K['body_velocity'](grid, (256,), (m64, u, uo, np.float64(dt), vb, np.int32(nb)))
                fd = g.damper(vb)
                K['scatter_sub'](grid, (256,), (m64, r, fb, fd, np.int32(nb), np.int32(1)))
            else: K['scatter_sub'](grid, (256,), (m64, r, fb, dummy, np.int32(nb), np.int32(0)))
            if sig[k] != 0.: self.force(actuator, r, -sig[k])
            ab = g.mass_solve(r[self.map], damped)
            self._cd_all(r, self.Dinv, u, uo, c, self.keep, dt2, un_buf)
            K['body_update'](grid, (256,), (m64, u, uo, ab, c, self.keep, np.float64(dt2), un_buf, np.int32(nb)))
            uo, u, un_buf = u, un_buf, uo
            if idx is not None: cp.take(u, idx, out=disp[k].reshape(-1))
            if nrec: cp.take(self.voltages(u), rec, out=volt[k])
            if residual_check_every and k and k % residual_check_every == 0:
                res = g.residuals(); self.residual_log.append(dict(step=k, **res)); log(f'CG residuals at step {k}: {res}')
                if max(res.values()) > residual_limit:
                    raise ArithmeticError(f'CG residual {max(res.values()):.3e} > {residual_limit:.1e} at step {k}')
        cp.cuda.Device().synchronize()
        self.final_state = (u, uo)
        return SimpleNamespace(disp=cp.asnumpy(disp), volt=cp.asnumpy(volt), energy=np.array([]))
