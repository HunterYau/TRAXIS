"""TEST-ONLY step engine for the Q5 coupled slab (speedup round 2). Research module: nothing in the qualified setup uses it
and every option is off by default. It re-implements `q5_fast_ops.FastSlab.run_fused` (deterministic body CG, fused
passes) with explicit kernels and preallocated buffers, so that the following can be switched on one at a time:

  condensed=True  (i)  static condensation of the PZT interior potential: D_ii^-1 is formed once per body (dense,
                       Cholesky) and the per-step potential solve becomes a dense block matrix-vector product instead
                       of 50 CG iterations. The electrode conditions are unchanged: they are already condensed exactly
                       (driven electrode = voltage-set short-circuit operator + force g V; open receiver = floating
                       potential with zero net charge = rank-one term g g'/C), both on top of the same D_ii.
  graph=K         (g)  capture K steps (K a multiple of 3, the buffer-rotation period) as one CUDA graph and replay it.
                       Fixed CG iteration counts mean no host check inside a step, so capture works without (i).
                       The step counter, signal, records and DFT read a device counter.
  actuators=(..)  (h)  B transmitters at once on the same mesh: every state vector is (B, n); member m drives body
                       actuators[m] (voltage-set) and every other body is an open receiver. Per-member arithmetic is
                       identical to a single run (each kernel indexes the member with blockIdx.y or a member loop).
  dft=dict(..)    (j)  on-GPU running DFT of the surface wavefield: X_j += u_k exp(-2 pi i j k / N) every step, FP64,
                       angles from integer (j k mod N) so they are exact before sincospi.
  scheme='me4'    (e2) modified-equation 4th-order time stepping: the stiffness is applied to
                       z = u - dt^2/12 M^-1 K u, i.e. (M + dt/2 C)(u+ - 2u + u-) = dt^2 (f - K z) - dt C (u - u-)
                       (+ the mass-proportional frame term as in CD); dashpots and frame stay 2nd order (centred).

With every option off (B = 1, condensed False, graph 0, scheme 'cd') the records are bitwise identical to
FastSlab.run_fused with det_cg=True (tested).
"""
import math
import time
from types import SimpleNamespace

import numpy as np

_BODY = r'''
#define T 256
#ifndef MAXB
#define MAXB 8
#endif
__device__ void block_part(double d, double* part) {
    __shared__ double sh[T]; sh[threadIdx.x] = d; __syncthreads();
    for (int o = T/2; o > 0; o >>= 1) { if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x+o]; __syncthreads(); }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}
extern "C" __global__ void csr_b(const int* p, const int* j, const double* v, const double* x, long long xs, double* y, long long ys,
                                 const double* w, long long ws, double* part, long long ps, int n, int dot) {
    __shared__ double sh[8];
    long long mb = blockIdx.y; x += mb*xs; y += mb*ys; if (dot) { w += mb*ws; part += mb*ps; }
    int lane = threadIdx.x & 31, wrp = threadIdx.x >> 5, r = blockIdx.x*8 + wrp; double a = 0.;
    if (r < n) for (int k = p[r]+lane; k < p[r+1]; k += 32) a += v[k]*x[j[k]];
    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
    if (lane == 0) { double d = 0.; if (r < n) { y[r] = a; if (dot) d = w[r]*a; } sh[wrp] = d; }
    if (!dot) return;
    __syncthreads();
    if (threadIdx.x == 0) { double t = 0.; for (int i = 0; i < 8; ++i) t += sh[i]; part[blockIdx.x] = t; }
}
extern "C" __global__ void cg_init_b(const double* b, double* x, double* r, double* z, double* p, const double* dinv,
                                     double* part, long long vs, long long ps, int n) {
    long long mb = blockIdx.y; b += mb*vs; x += mb*vs; r += mb*vs; z += mb*vs; p += mb*vs; part += mb*ps;
    int i = blockIdx.x*T + threadIdx.x; double d = 0.;
    if (i < n) { double zi = dinv[i]*b[i]; x[i] = 0.; r[i] = b[i]; z[i] = zi; p[i] = zi; d = b[i]*zi; }
    block_part(d, part);
}
extern "C" __global__ void cg_a_b(double* x, double* r, double* z, const double* p, const double* q, const double* dinv,
                                  const double* S, long long so, double* part, long long vs, long long ss, long long ps, int n) {
    long long mb = blockIdx.y; x += mb*vs; r += mb*vs; z += mb*vs; p += mb*vs; q += mb*vs; part += mb*ps;
    const double* sc = S + mb*ss + so;
    int i = blockIdx.x*T + threadIdx.x; double d = 0.;
    double alpha = sc[1] != 0. ? sc[0]/sc[1] : 0.;
    if (i < n) { x[i] += alpha*p[i]; double ri = r[i]-alpha*q[i]; r[i] = ri; double zi = dinv[i]*ri; z[i] = zi; d = ri*zi; }
    block_part(d, part);
}
extern "C" __global__ void cg_b_b(double* p, const double* z, const double* S, long long so, long long vs, long long ss, int n) {
    long long mb = blockIdx.y; p += mb*vs; z += mb*vs; const double* sc = S + mb*ss + so;
    int i = blockIdx.x*T + threadIdx.x; if (i >= n) return;
    double beta = sc[0] != 0. ? sc[2]/sc[0] : 0.; p[i] = z[i] + beta*p[i];
}
extern "C" __global__ void reduce_b(const double* part, long long ps, int nb, double* S, long long so, long long ss) {
    long long mb = blockIdx.x; part += mb*ps; double* s = S + mb*ss + so;
    __shared__ double sh[T]; double a = 0.;
    for (int i = threadIdx.x; i < nb; i += T) a += part[i];
    sh[threadIdx.x] = a; __syncthreads();
    for (int o = T/2; o > 0; o >>= 1) { if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x+o]; __syncthreads(); }
    if (threadIdx.x == 0) *s = sh[0];
}
// dense block-diagonal y = A x (one warp per row; each row's block is contiguous in x); all members per matrix load
extern "C" __global__ void dense_b(const double* A, const long long* roff, const int* cst, const int* clen, const double* x, long long xs,
                                   double* y, long long ys, int n, int B) {
    int lane = threadIdx.x & 31, r = blockIdx.x*8 + (threadIdx.x >> 5); if (r >= n) return;
    const double* a = A + roff[r]; const int c0 = cst[r], L = clen[r]; double acc[MAXB];
    #pragma unroll
    for (int m = 0; m < MAXB; ++m) acc[m] = 0.;
    for (int k = lane; k < L; k += 32) {
        double av = a[k];
        #pragma unroll
        for (int m = 0; m < MAXB; ++m) if (m < B) acc[m] += av*x[m*xs + c0 + k];
    }
    #pragma unroll
    for (int m = 0; m < MAXB; ++m) if (m < B) {
        double v = acc[m];
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (lane == 0) y[m*ys + r] = v;
    }
}
extern "C" __global__ void gather_b(const long long* map, const double* u, long long us, double* out, long long os, int nb) {
    long long mb = blockIdx.y; int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return; out[mb*os+i] = u[mb*us+map[i]];
}
extern "C" __global__ void add_b(double* f, const double* t, long long n) {
    long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= n) return; f[i] = f[i] + t[i];
}
extern "C" __global__ void mul_b(double* s, const double* o, long long n) {
    long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x; if (i >= n) return; s[i] = s[i] * o[i];
}
extern "C" __global__ void body_velocity_b(const long long* map, const double* u, const double* uo, long long us, double dt, double* v,
                                           long long vs, int nb) {
    long long mb = blockIdx.y; int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return;
    u += mb*us; uo += mb*us; v += mb*vs; long long m = map[i]; v[i] = (u[m]-uo[m])/dt;
}
extern "C" __global__ void scatter_sub_b(const long long* map, double* r, long long rs, const double* f, const double* d, long long fs,
                                         int nb, int with_d) {
    long long mb = blockIdx.y; int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return;
    r += mb*rs; f += mb*fs; if (with_d) d += mb*fs; long long m = map[i];
    double x = r[m]-f[i]; if (with_d) x = x-d[i]; r[m] = x;
}
extern "C" __global__ void scatter_add_b(const long long* map, double* r, long long rs, const double* f, long long fs, int nb) {
    long long mb = blockIdx.y; int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return;
    r += mb*rs; f += mb*fs; long long m = map[i]; r[m] = r[m] + f[i];
}
extern "C" __global__ void force_b(const long long* map, double* r, long long rs, const double* gf, const int* act, const double* sig,
                                   const long long* ctr, int nb) {
    long long mb = blockIdx.y; int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return;
    double s = sig[*ctr]; if (s == 0.) return;
    double t = __dmul_rn(gf[(long long)act[mb]*nb+i], -s); long long m = map[i]; r += mb*rs; r[m] = __dadd_rn(r[m], t);
}
extern "C" __global__ void body_update_b(const long long* map, const double* u, const double* uo, long long us, const double* a, long long as,
                                         const double* c, const double* keep, double dt2, double* un, int nb) {
    long long mb = blockIdx.y; int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return;
    u += mb*us; uo += mb*us; un += mb*us; a += mb*as; long long m = map[i];
    double ci = c[m]; double t = (2*u[m] - (1-ci)*uo[m] + dt2*a[i])/(1+ci); un[m] = t*keep[m];
}
extern "C" __global__ void z_body_b(const long long* map, const double* u, long long us, const double* w, long long ws, const double* keep,
                                    double c12, double* z, int nb) {
    long long mb = blockIdx.y; int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= nb) return;
    u += mb*us; z += mb*us; w += mb*ws; long long m = map[i]; z[m] = (u[m] - c12*w[i])*keep[m];
}
// voltages of every body for every member: volt[(mb*steps+k)*nbody + b] = y[mb*nbody+b]/cap[b]
extern "C" __global__ void volt_b(const double* y, const double* cap, double* volt, const long long* ctr, long long steps, int nbody, int B) {
    int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= B*nbody) return; int mb = i/nbody, b = i%nbody;
    volt[((long long)mb*steps + *ctr)*nbody + b] = y[i]/cap[b];
}
// probe records: disp[((mb*steps+k)*3 + c)*P + p] = u[mb*us + probe[p] + c*ns]
extern "C" __global__ void rec_b(const double* u, long long us, const long long* probe, long long ns, double* disp, const long long* ctr,
                                 long long steps, int P) {
    long long mb = blockIdx.y; int i = blockIdx.x*blockDim.x + threadIdx.x; if (i >= 3*P) return; int c = i/P, p = i%P;
    disp[((mb*steps + *ctr)*3 + c)*P + p] = u[mb*us + probe[p] + c*ns];
}
extern "C" __global__ void tick(long long* ctr) { if (threadIdx.x == 0 && blockIdx.x == 0) ctr[0] += 1; }
// running DFT on DOF list idx (nd entries): X[(mb*F+f)*nd + s] += u * exp(-2 pi i jf[f] k / N)
extern "C" __global__ void dft_b(const double* u, long long us, const long long* idx, int nd, const long long* jf, int F, long long N,
                                 const long long* ctr, double* Xr, double* Xi) {
    long long mb = blockIdx.y; int s = blockIdx.x*blockDim.x + threadIdx.x; if (s >= nd) return;
    double val = u[mb*us + idx[s]]; long long k = *ctr;
    for (int f = 0; f < F; ++f) {
        long long a = (jf[f]*k) % N; double sn, cs; sincospi(2.0*(double)a/(double)N, &sn, &cs);
        long long o = (mb*F + f)*nd + s; Xr[o] += val*cs; Xi[o] -= val*sn;
    }
}
'''

_FUSED_CD = 'double a = r*dinv; double t = (2*u - (1-c)*uo + dt2*a)/(1+c); un = t*keep'   # = q5_fast_ops fused_cd


def _batched_plate_source():
    from traxis.q5_fast_ops import _PLATE
    src = _PLATE.replace('const int* list) {', 'const int* list, long long xs, long long cs) {\n    x += blockIdx.y*xs; contrib += blockIdx.y*cs;')
    if src.count('x += blockIdx.y*xs') != 2: raise RuntimeError('plate kernel rewrite failed')
    return src


def _batched_gather_source():
    from traxis.deterministic_mapped import _GATHER
    src = _GATHER.replace('long long ns, int n) {', 'long long ns, int n, long long cs, long long ys) {\n    contrib += blockIdx.y*cs; y += blockIdx.y*ys;')
    if 'blockIdx.y*cs' not in src: raise RuntimeError('gather rewrite failed')
    return src


class _Plate:
    """Batched view of a q5_fast_ops.FastPlateStorage (same kernels, member index blockIdx.y)."""

    def __init__(self, cp, st, B):
        if not hasattr(st, 'k_gen'): raise TypeError('the engine needs a q5_fast_ops.FastPlateStorage plate (any affine/fp32 setting)')
        self.cp = cp; self.st = st; self.B = B; nloc = st.n
        opts = ('--std=c++11', f'-DLOCAL_NODES={nloc}')+(('-DREAL=float',) if st.fp32 else ())
        mod = cp.RawModule(code=_batched_plate_source(), options=opts)
        self.k_gen, self.k_aff = mod.get_function('general'), mod.get_function('affine')
        self.k_gather = cp.RawKernel(_batched_gather_source(), 'gather')
        self.cs = st.ne*3*nloc; self.contrib = st.contrib if B == 1 else cp.zeros(B*self.cs)

    def bytes(self):
        return int(self.contrib.nbytes)+(self.st.device_bytes()-int(self.st.contrib.nbytes) if self.B > 1 else self.st.device_bytes())

    def apply(self, x, y, scale, xs):
        st = self.st; R = st.real; lam, mu = R(st.lam), R(st.mu); s = np.float64(scale); ns = np.int64(st.ns); B = self.B
        xs = np.int64(xs); cs = np.int64(self.cs)
        if st.n_gen:
            self.k_gen((st.n_gen, B), (256,), (st.D, st.indices, st.inverse, st.volume, x, self.contrib, ns, lam, mu, s, np.int32(st.n_gen), st.gen, xs, cs))
        if st.n_uni:
            self.k_aff((st.n_uni, B), (256,), (st.D, st.w1, st.indices, st.cls, st.tab, x, self.contrib, ns, lam, mu, s, np.int32(st.n_uni), st.uni, xs, cs))
        self.k_gather(((3*st.ns+255)//256, B), (256,), (st.ptr, st.base, self.contrib, y, ns, np.int32(st.n), cs, xs))


def dense_inverse_blocks(bodies):
    """D_ii^-1 per body (dense, Cholesky), concatenated row-major, with per-row offset / block start / length."""
    from scipy.linalg import cho_factor, cho_solve
    blocks, roff, cst, clen = [], [], [], []; off = 0; start = 0
    for b in bodies:
        Dd = b.D.toarray(); n = len(Dd); inv = cho_solve(cho_factor(Dd), np.eye(n)); blocks.append(inv.ravel())
        roff.append(off+n*np.arange(n, dtype=np.int64)); cst.append(np.full(n, start, np.int32)); clen.append(np.full(n, n, np.int32))
        off += n*n; start += n
    return np.concatenate(blocks), np.concatenate(roff), np.concatenate(cst), np.concatenate(clen)


class Engine:
    def __init__(self, slab, bodies, *, actuators=(0,), condensed=False, scheme='cd', maxb=8, receivers_open=True):
        """slab: q5_fast_ops.FastSlab built with det_cg=True and a FastPlateStorage plate. bodies: the build_body list."""
        import cupy as cp
        from traxis.q5_fast_ops import DeterministicBodyGroup
        if not isinstance(slab.group, DeterministicBodyGroup): raise TypeError('the engine reproduces the deterministic-CG stack (det_cg=True)')
        if scheme not in ('cd', 'me4'): raise ValueError(scheme)
        self.cp = cp; self.slab = slab; g = slab.group; self.g = g; self.B = B = len(actuators); self.scheme = scheme
        if B > maxb: raise ValueError(f'B <= {maxb}')
        self.n, self.nh, self.N, self.nd, self.nbody = slab.n, slab.nh, g.N, g.nd, len(g.cap)
        self.act = cp.asarray(np.asarray(actuators, np.int32)); self.actuators = tuple(int(a) for a in actuators)
        # electrode condition per member: actuator = voltage set (0); others open (1/C) or, receivers_open=False, shorted (0)
        op = np.array([[0. if (b == a or not receivers_open) else 1/g.cap[b] for b in range(self.nbody)] for a in actuators])
        self.open = cp.asarray(op.ravel())
        self.plate = _Plate(cp, slab.st, B)
        mod = cp.RawModule(code=_BODY, options=(f'-DMAXB={maxb}',))
        self.k = {nm: mod.get_function(nm) for nm in ('csr_b', 'cg_init_b', 'cg_a_b', 'cg_b_b', 'reduce_b', 'dense_b', 'gather_b', 'add_b', 'mul_b',
                                                      'body_velocity_b', 'scatter_sub_b', 'scatter_add_b', 'force_b', 'body_update_b', 'z_body_b',
                                                      'volt_b', 'rec_b', 'tick', 'dft_b')}
        self.cd = cp.ElementwiseKernel('float64 r, float64 dinv, float64 u, float64 uo, float64 c, float64 keep, float64 dt2', 'float64 un',
                                       _FUSED_CD, 'fused_cd')
        self.zk = cp.ElementwiseKernel('float64 u, float64 r, float64 dinv, float64 keep, float64 c12', 'float64 z',
                                       'z = (u - c12*(r*dinv))*keep', 'me4_z')
        self.map = slab.map.astype(cp.int64); self.gf = cp.asarray(np.concatenate([np.asarray(x.get()) for x in slab.gforce]))
        mk = lambda n: SimpleNamespace(n=n, **{k: cp.zeros(B*n) for k in ('x', 'r', 'z', 'p', 'q')})
        self.wd, self.wm = mk(self.nd), mk(self.N)
        self.ps = max((max(self.nd, self.N)+7)//8, (max(self.nd, self.N)+255)//256)+1; self.part = cp.zeros(B*self.ps)
        self.Sd = cp.zeros((B, 2*g.it_d+4))
        for nm in ('ub', 'f', 't', 'rin', 'vb', 'fd', 'wb'): setattr(self, nm, cp.zeros(B*self.N))
        self.bt = cp.zeros(B*self.nd); self.phi = cp.zeros(B*self.nd); self.s = cp.zeros(B*self.nbody); self.yv = cp.zeros(B*self.nbody)
        self.condensed = bool(condensed); self.dense_bytes = 0
        if condensed:
            A, ro, cs_, cl = dense_inverse_blocks(bodies)
            if A.size and len(ro) != self.nd: raise ValueError('body potential sizes do not match the group')
            self.Ad, self.ro, self.cst, self.cl = cp.asarray(A), cp.asarray(ro), cp.asarray(cs_), cp.asarray(cl); self.dense_bytes = int(A.nbytes)
        self.ctr = cp.zeros(1, dtype=cp.int64); self.dummy = cp.zeros(1)
        if scheme == 'me4':
            from traxis.sparse_pzt import _iterations
            self.it_m_me4 = _iterations(g.A_m, g.dinv_m); self.Sm = cp.zeros((B, 2*self.it_m_me4+4)); self.zbuf = cp.zeros((B, self.n))

    # ------------------------------------------------------------------------------------------ building blocks
    def _csr(self, name, x, xs, y, ys, w=None, so=None, S=None):
        A = self.g.g[name]; n = A.n; B = self.B
        if w is None:
            self.k['csr_b'](((n+7)//8, B), (256,), (A.p, A.j, A.v, x, np.int64(xs), y, np.int64(ys), self.dummy, np.int64(0), self.dummy,
                                                     np.int64(0), np.int32(n), np.int32(0)))
        else:
            self.k['csr_b'](((n+7)//8, B), (256,), (A.p, A.j, A.v, x, np.int64(xs), y, np.int64(ys), w, np.int64(xs), self.part,
                                                     np.int64(self.ps), np.int32(n), np.int32(1)))
            self.k['reduce_b']((B,), (256,), (self.part, np.int64(self.ps), np.int32((n+7)//8), S, np.int64(so), np.int64(S.shape[1])))

    def _cg(self, name, b, w, S, it, dinv):
        n = w.n; nb = (n+255)//256; B = self.B; vs = np.int64(n); ps = np.int64(self.ps); ss = np.int64(S.shape[1]); S.fill(0.)
        self.k['cg_init_b']((nb, B), (256,), (b, w.x, w.r, w.z, w.p, dinv, self.part, vs, ps, np.int32(n)))
        self.k['reduce_b']((B,), (256,), (self.part, ps, np.int32(nb), S, np.int64(0), ss))
        for k in range(it):
            self._csr(name, w.p, n, w.q, n, w=w.p, so=2*k+1, S=S)
            self.k['cg_a_b']((nb, B), (256,), (w.x, w.r, w.z, w.p, w.q, dinv, S, np.int64(2*k), self.part, vs, ss, ps, np.int32(n)))
            self.k['reduce_b']((B,), (256,), (self.part, ps, np.int32(nb), S, np.int64(2*k+2), ss))
            self.k['cg_b_b']((nb, B), (256,), (w.p, w.z, S, np.int64(2*k), vs, ss, np.int32(n)))
        return w.x

    def _ew(self, name, a, b, n):
        self.k[name](((n+255)//256,), (256,), (a, b, np.int64(n)))

    def _body_stiffness(self, ub, f):
        """f = K u + B phi + G' (open * G u), phi = D_ii^-1 B' u (CG or condensed), per member."""
        g = self.g; N, nd, nbody, B = self.N, self.nd, self.nbody, self.B
        self._csr('BT', ub, N, self.bt, nd)
        if self.condensed:
            self.k['dense_b'](((nd+7)//8,), (256,), (self.Ad, self.ro, self.cst, self.cl, self.bt, np.int64(nd), self.phi, np.int64(nd),
                                                      np.int32(nd), np.int32(B))); phi = self.phi
        else: phi = self._cg('D', self.bt, self.wd, self.Sd, g.it_d, g.d_dinv_d)
        self._csr('K', ub, N, f, N); self._csr('B', phi, nd, self.t, N); self._ew('add_b', f, self.t, B*N)
        self._csr('G', ub, N, self.s, nbody); self._ew('mul_b', self.s, self.open, B*nbody); self._csr('GT', self.s, nbody, self.t, N)
        self._ew('add_b', f, self.t, B*N)

    def _gather(self, x, out):
        nb = self.N; self.k['gather_b'](((nb+255)//256, self.B), (256,), (self.map, x, np.int64(self.n), out, np.int64(nb), np.int32(nb)))

    # ------------------------------------------------------------------------------------------ one step
    def _step(self, u, uo, un, r):
        n, N, B = self.n, self.N, self.B; grid = ((N+255)//256, B); m = self.map; nb = np.int32(N); g = self.g; R = self.R
        if self.scheme == 'me4':        # z = u - dt^2/12 M^-1 K u (undamped mass), then the CD step with K applied to z
            self.plate.apply(u, r, 1., n); r[:, self.nh:].fill(0.)
            self._gather(u, self.ub); self._body_stiffness(self.ub, self.f)
            self.k['scatter_add_b'](grid, (256,), (m, r, np.int64(n), self.f, np.int64(N), nb))
            self._gather(r, self.rin); w = self._cg('A_m', self.rin, self.wm, self.Sm, self.it_m_me4, g.d_dinv_m)
            z = self.zbuf; self.zk(u, r, self.slab.Dinv, self.slab.keep, R['c12'], z)
            self.k['z_body_b'](grid, (256,), (m, u, np.int64(n), w, np.int64(N), self.slab.keep, np.float64(R['c12']), z, nb))
            ks = z
        else: ks = u
        self.plate.apply(ks, r, -1., n); r[:, self.nh:].fill(0.)
        self._gather(ks, self.ub); self._body_stiffness(self.ub, self.f)
        if R['damped']:
            self.k['body_velocity_b'](grid, (256,), (m, u, uo, np.int64(n), np.float64(R['dt']), self.vb, np.int64(N), nb))
            self._csr('C', self.vb, N, self.fd, N)
            self.k['scatter_sub_b'](grid, (256,), (m, r, np.int64(n), self.f, self.fd, np.int64(N), nb, np.int32(1)))
        else: self.k['scatter_sub_b'](grid, (256,), (m, r, np.int64(n), self.f, self.dummy, np.int64(N), nb, np.int32(0)))
        self.k['force_b'](grid, (256,), (m, r, np.int64(n), self.gf, self.act, R['sig'], self.ctr, nb))
        self._gather(r, self.rin)
        if R['damped']: ab = self._cg('A_c', self.rin, self.wm, R['Sc'], g.it_c, g.d_dinv_c)
        else: ab = self._cg('A_m', self.rin, self.wm, R['Sm0'], g.it_m, g.d_dinv_m)
        self.cd(r, self.slab.Dinv, u, uo, R['c'], self.slab.keep, R['dt2'], un)
        self.k['body_update_b'](grid, (256,), (m, u, uo, np.int64(n), ab, np.int64(N), R['c'], self.slab.keep, np.float64(R['dt2']), un, nb))
        # records of u^(k+1) in slot k
        P = R['P']
        if P: self.k['rec_b'](((3*P+255)//256, B), (256,), (un, np.int64(n), R['probes'], np.int64(self.nh//3), R['disp'], self.ctr,
                                                             np.int64(R['steps']), np.int32(P)))
        self._gather(un, self.ub); self._csr('G', self.ub, N, self.yv, self.nbody)
        self.k['volt_b'](((B*self.nbody+255)//256,), (256,), (self.yv, self.g.d_cap, R['volt'], self.ctr, np.int64(R['steps']),
                                                              np.int32(self.nbody), np.int32(B)))
        if R['dft'] is not None:
            D = R['dft']; self.k['dft_b'](((D['nd']+255)//256, B), (256,), (un, np.int64(n), D['idx'], np.int32(D['nd']), D['jf'], np.int32(D['F']),
                                                                          np.int64(D['N']), self.ctr, D['Xr'], D['Xi']))
        self.k['tick']((1,), (32,), (self.ctr,))

    # ------------------------------------------------------------------------------------------ run
    def run(self, dt, signal_v, steps, *, probes=None, graph=0, residual_check_every=0, residual_limit=1e-12, dft=None, log=print,
            damping=True, progress=None, energy_every=0):
        """Records slot k = u^(k+1) (as run_fused). Returns disp (B, steps, 3, P), volt (B, steps, nbody) [all bodies' G u / C],
        the per-member receiver order (non-actuators then the actuator), and the DFT (if requested).
        graph: 0 = eager launches; K > 0 (multiple of 3) = replay K-step CUDA graphs (the first 3 + (steps-3) % K steps eager)."""
        cp = self.cp; n, B = self.n, self.B; g = self.g
        if graph and graph % 3: raise ValueError('graph block must be a multiple of 3 (buffer rotation)')
        damped = bool(damping and g.C is not None)
        if damped: g.set_damping_dt(dt)
        sig = np.zeros(steps+1); sig[:min(steps, len(signal_v))] = signal_v[:steps]
        P = 0 if probes is None else len(probes)
        R = dict(dt=dt, dt2=dt*dt, c12=dt*dt/12, damped=damped, c=cp.asarray(self.slab.eta*dt/2 if damping else 0*self.slab.eta),
                 sig=cp.asarray(sig), steps=steps, P=P, probes=cp.asarray(np.asarray(probes if P else [0], np.int64)),
                 disp=cp.zeros(B*steps*3*max(P, 1)), volt=cp.zeros(B*steps*self.nbody), dft=None)
        if damped: R['Sc'] = cp.zeros((B, 2*g.it_c+4))
        else: R['Sm0'] = cp.zeros((B, 2*g.it_m+4))
        if dft is not None:
            idx = np.asarray(dft['dofs'], np.int64); jf = np.asarray(dft['bins'], np.int64)
            R['dft'] = dict(idx=cp.asarray(idx), nd=len(idx), jf=cp.asarray(jf), F=len(jf), N=int(dft.get('N', steps)),
                            Xr=cp.zeros(B*len(jf)*len(idx)), Xi=cp.zeros(B*len(jf)*len(idx)))
        self.R = R; self.ctr.fill(0)
        bufs = [cp.zeros((B, n)) for _ in range(3)]; r = cp.zeros((B, n)); self.residual_log = []; self.energies = []; self.energy_steps = []
        # with graph > 0, energies are evaluated at graph-block boundaries whenever a multiple of energy_every was crossed
        roles = [0, 1, 2]                    # u, uo, un

        def one():
            u, uo, un = (bufs[i] for i in roles); self._step(u, uo, un, r); roles[:] = [roles[2], roles[0], roles[1]]
        eager = steps if not graph else min(steps, 3+(steps-3) % graph)
        cp.cuda.Device().synchronize(); t0 = time.perf_counter(); done = 0; next_check = residual_check_every or None
        for _ in range(eager):
            one(); done += 1
            if next_check and done >= next_check: self._check(done, residual_limit, log); next_check += residual_check_every
            if progress and done % 500 == 0: progress(done, steps, time.perf_counter()-t0)
            if energy_every and done % energy_every == 0: self.energies.append(self.energy(bufs[roles[1]], bufs[roles[0]])); self.energy_steps.append(done)
        graph_obj = None; cap_s = 0.
        if graph and done < steps:
            c0 = time.perf_counter(); stream = cp.cuda.Stream(non_blocking=True)
            with stream:
                stream.begin_capture()
                for _ in range(graph): one()
                graph_obj = stream.end_capture()
            cap_s = time.perf_counter()-c0
            while done < steps:
                graph_obj.launch(); done += graph
                if next_check and done >= next_check:
                    self._check(done, residual_limit, log); next_check += residual_check_every
                if progress and done % 480 < graph: progress(done, steps, time.perf_counter()-t0)
                if energy_every and done % energy_every < graph: self.energies.append(self.energy(bufs[roles[1]], bufs[roles[0]])); self.energy_steps.append(done)
        cp.cuda.Device().synchronize(); wall = time.perf_counter()-t0
        if residual_check_every: self._check(done, residual_limit, log)
        self.final = bufs[roles[0]]
        out = SimpleNamespace(disp=cp.asnumpy(R['disp']).reshape(B, steps, 3, max(P, 1))[..., :P], volt=cp.asnumpy(R['volt']).reshape(B, steps, self.nbody),
                              wall_s=wall, capture_s=cap_s, eager_steps=eager, graph_block=graph,
                              receivers=[[b for b in range(self.nbody) if b != a]+[a] for a in self.actuators])
        if R['dft'] is not None: out.dft = cp.asnumpy(R['dft']['Xr']+1j*R['dft']['Xi']).reshape(B, R['dft']['F'], R['dft']['nd'])
        return out

    def member(self, out, m):
        """Member m's records in the run_fused layout: disp (steps, 3, P), volt (steps, len(receivers))."""
        return SimpleNamespace(disp=out.disp[m], volt=out.volt[m][:, out.receivers[m]])

    # ------------------------------------------------------------------------------------------ checks
    def _check(self, step, limit, log):
        res = self.residuals(); self.residual_log.append(dict(step=step, **res))
        if log: log(f'residuals at step {step}: {res}')
        if max(res.values()) > limit: raise ArithmeticError(f'residual {max(res.values()):.3e} > {limit:.1e} at step {step}')

    def residuals(self):
        """Member 0: potential ||B'u - D phi|| / ||B'u|| (CG or condensed) and mass ||r - A a|| / ||r|| of the latest step."""
        cp = self.cp; g = self.g; nd, N = self.nd, self.N
        bt = self.bt[:nd]; phi = (self.phi if self.condensed else self.wd.x)[:nd]
        Dphi = self._spmv(g.g['D'], phi)
        mname = 'A_c' if self.R['damped'] else 'A_m'; Aa = self._spmv(g.g[mname], self.wm.x[:N]); rin = self.rin[:N]
        rel = lambda b, y: float(cp.linalg.norm(b-y)/cp.linalg.norm(b)) if float(cp.linalg.norm(b)) > 0 else 0.
        return dict(potential=rel(bt, Dphi), mass=rel(rin, Aa))

    def _spmv(self, A, x):
        y = self.cp.empty(A.n)
        self.k['csr_b'](((A.n+7)//8, 1), (256,), (A.p, A.j, A.v, x, np.int64(0), y, np.int64(0), self.dummy, np.int64(0), self.dummy,
                                                   np.int64(0), np.int32(A.n), np.int32(0)))
        return y

    def apply_A(self, v, out):
        """out = M^-1 K v (undamped, member 0 = all members identical input), masked by keep; for the stable-step check."""
        cp = self.cp; n, N = self.n, self.N; g = self.g; r = cp.zeros((self.B, n))
        self.plate.apply(v, r, 1., n); r[:, self.nh:].fill(0.)
        self._gather(v, self.ub); self._body_stiffness(self.ub, self.f)
        self.k['scatter_add_b'](((N+255)//256, self.B), (256,), (self.map, r, np.int64(n), self.f, np.int64(N), np.int32(N)))
        self._gather(r, self.rin)
        from traxis.sparse_pzt import _iterations
        if not hasattr(self, '_Sst'): self._it_st = _iterations(g.A_m, g.dinv_m); self._Sst = cp.zeros((self.B, 2*self._it_st+4))
        a = self._cg('A_m', self.rin, self.wm, self._Sst, self._it_st, g.d_dinv_m)
        out[...] = r*self.slab.Dinv
        out[:, self.map] = a.reshape(self.B, N); out *= self.slab.keep
        return out

    def energy(self, u, un):
        """Discrete energy of member 0 after a step (u = u^k, un = u^(k+1)): 1/2 v'Mv + 1/2 u'K_s un, v = (un - u)/dt, with
        K_s = K (CD; as SparseCoupledSlab.run) or K (I - dt^2/12 M^-1 K) (ME4, the scheme's conserved form)."""
        cp = self.cp; n, N, B = self.n, self.N, self.B; dt = self.R['dt']; g = self.g; grid = ((N+255)//256, B)
        x = un
        if self.scheme == 'me4':
            r = cp.zeros((B, n)); self.plate.apply(un, r, 1., n); r[:, self.nh:].fill(0.); self._gather(un, self.ub); self._body_stiffness(self.ub, self.f)
            self.k['scatter_add_b'](grid, (256,), (self.map, r, np.int64(n), self.f, np.int64(N), np.int32(N))); self._gather(r, self.rin)
            if not hasattr(self, '_Sst'):
                from traxis.sparse_pzt import _iterations
                self._it_st = _iterations(g.A_m, g.dinv_m); self._Sst = cp.zeros((B, 2*self._it_st+4))
            w = self._cg('A_m', self.rin, self.wm, self._Sst, self._it_st, g.d_dinv_m); x = cp.zeros((B, n)); self.zk(un, r, self.slab.Dinv, self.slab.keep, self.R['c12'], x)
            self.k['z_body_b'](grid, (256,), (self.map, un, np.int64(n), w, np.int64(N), self.slab.keep, np.float64(self.R['c12']), x, np.int32(N)))
        Ku = cp.zeros((B, n)); self.plate.apply(x, Ku, 1., n); Ku[:, self.nh:].fill(0.); self._gather(x, self.ub); self._body_stiffness(self.ub, self.f)
        self.k['scatter_add_b'](grid, (256,), (self.map, Ku, np.int64(n), self.f, np.int64(N), np.int32(N)))
        v = (un[0]-u[0])/dt; Mv = v*self.slab.Dvec; vb = v[self.map]; Mv[self.map] += self._spmv(g.g['M'], vb)
        return float(.5*(v*Mv).sum()+.5*(u[0]*Ku[0]).sum())

    def stable_dt(self, iterations=200):
        """Central-difference stable step of the engine's operator (power iteration, 1.02 margin, as SparseCoupledSlab.stable_dt)."""
        cp = self.cp; v = cp.asarray(np.random.default_rng(0).random(self.n)-.5)*self.slab.keep; v = cp.tile(v, (self.B, 1)); w = cp.empty_like(v); lam = 0.
        for _ in range(iterations):
            self.apply_A(v, w); lam = float(cp.sqrt((w[0]*w[0]).sum())/cp.sqrt((v[0]*v[0]).sum())); v = w/cp.sqrt((w[0]*w[0]).sum())
        return 2/math.sqrt(1.02*lam)

    def device_bytes(self):
        cp = self.cp
        arrs = [self.part, self.Sd, self.bt, self.phi, self.s, self.yv]+[getattr(self, nm) for nm in ('ub', 'f', 't', 'rin', 'vb', 'fd', 'wb')]
        arrs += [getattr(w, k) for w in (self.wd, self.wm) for k in ('x', 'r', 'z', 'p', 'q')]
        return dict(plate=self.plate.bytes(), engine_body_work=int(sum(a.nbytes for a in arrs)), dense_inverse=self.dense_bytes,
                    state=int(5*self.B*self.n*8+(self.B*self.n*8 if self.scheme == 'me4' else 0)), body_group=int(self.g.device_bytes()))


