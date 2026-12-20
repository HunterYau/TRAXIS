"""Direct frequency-domain solves of the round-recess harmonic model (traxis.axisym_harmonic), CD-consistent.

The CD update  M (u+ - 2u + u-)/dt^2 + diag(eta) M (u+ - u-)/(2 dt) + K u = f s  has the exact z-transform
    A(z) U(z) = F S(z),  A = K + (z - 2 + 1/z)/dt^2 M + (z - 1/z)/(2 dt) diag(eta) M,  U(z) = sum_k u^k z^-k.
At z = exp(i w dt) (w may be complex):  A = K - (2 - 2 cos w dt)/dt^2 M + i sin(w dt)/dt diag(eta) M.
Real w gives the steady state of the same scheme (same matrices, same time-step correction, same layer); complex
w - i sigma gives the exponentially weighted transform used for time synthesis.

Parallel: `Pool` runs tasks in worker processes (one SuperLU factorisation at a time per worker, BLAS threads 1).
Mesh builders are referenced by import path so that workers rebuild (and cache) them.
Protocol: docs/dataset-step2-protocol-amendment-1.md.
"""
import importlib
import math
import os
import time

import numpy as np
from scipy import sparse
from scipy.fft import irfft, next_fast_len
from scipy.sparse.linalg import splu

RES_TOL = 1e-10


def operator(system, omega, dt):
    th = complex(omega)*dt
    d = -(2-2*np.cos(th))/dt**2*system.mass+1j*np.sin(th)/dt*system.eta*system.mass
    return (system.K+sparse.diags(d)).tocsc()


SOLVER = os.environ.get('TRAXIS_SOLVER', 'pardiso')     # amendment 4: PARDISO accepted (pardiso_acceptance.json: 5.4e-11 / 3.4e-12 vs SuperLU)
STATS = dict(pardiso_mtype13=0, superlu_fallback=0, perturbed_factorisations=0)


def shift(system, omega, dt):
    th = complex(omega)*dt
    return -(2-2*np.cos(th))/dt**2*system.mass+1j*np.sin(th)/dt*system.eta*system.mass


def kx(K, x):
    """K @ x for real CSR K and complex x as one real product on the interleaved (re, im) columns. Bit-identical to the
    complex product K @ x (whose real part is sum a*xr - 0*xi), without scipy's per-call complex copy of K."""
    if np.isrealobj(x) or np.iscomplexobj(K.data): return K@x
    xc = np.ascontiguousarray(x, dtype=complex); m = xc.reshape(xc.shape[0], -1)
    return (K@m.view(np.float64)).view(np.complex128).reshape(xc.shape)


def _residual(system, d, x, f, nf):
    dx = d[:, None]*x if x.ndim == 2 else d*x
    return float(np.linalg.norm(kx(system.K, x)+dx-f)/nf)


def _superlu(system, w, dt, f, nf):
    # Diagonal (no) pivoting first: partial pivoting can explode the fill when the operator is strongly indefinite
    # (measured: order 17 at 1.2 MHz, 7.7 M -> 597 M entries, 0.3 s -> 545 s). Above RES_TOL: partial pivoting.
    A = operator(system, w, dt); lu = splu(A, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.); x = lu.solve(f)
    r = float(np.linalg.norm(A@x-f)/nf)
    if r > RES_TOL:
        lu = splu(A, permc_spec='MMD_AT_PLUS_A'); x = lu.solve(f); r = float(np.linalg.norm(A@x-f)/nf)
    return x, r


def solve(system, omegas, dt, load_full, gather, *, check_residual=True, solver=None):
    """Full-DOF values at `gather` (full DOF indices) for every omega: (n_omega, len(gather)[, k]).
    The relative residual is checked at every frequency against RES_TOL; PARDISO (complex symmetric, analysis reused)
    falls back to unsymmetric PARDISO with matching, then SuperLU."""
    solver = solver or SOLVER
    f = system.reduce_load(load_full).astype(complex); g = np.asarray(gather); red = system.red[g]; coef = system.coef[g]
    use = red >= 0; out = np.zeros((len(omegas), len(g))+f.shape[1:], complex); res = 0.; nf = max(np.linalg.norm(f), 1e-300)
    if solver == 'pardiso':
        from traxis import pardiso_mkl as pm
        P = getattr(system, '_pardiso', None)
        if P is None: P = pm.Pardiso(system.K); system._pardiso = P
    for i, w in enumerate(omegas):
        if solver == 'pardiso':
            d = shift(system, w, dt); P.factor(d); x = P.solve(f); r = _residual(system, d, x, f, nf)
            STATS['perturbed_factorisations'] += int(P.perturbed > 0)
            if r > RES_TOL:
                Q = pm.Pardiso(system.K, mtype=13); Q.factor(d); x = Q.solve(f); Q.release(); r = _residual(system, d, x, f, nf); STATS['pardiso_mtype13'] += 1
            if r > RES_TOL:
                x, r = _superlu(system, w, dt, f, nf); STATS['superlu_fallback'] += 1
        else:
            x, r = _superlu(system, w, dt, f, nf)
        if r > RES_TOL: raise ArithmeticError(f'residual {r:.1e} at omega {w}')
        res = max(res, r); out[i][use] = (coef[use]*x[red[use]].T).T
    return out, res


# -------------------------------------------------------------------------------------------------- worker side
_MESH = {}
_SYS = {}


def _builder(path):
    mod, fn = path.split(':'); return getattr(importlib.import_module(mod), fn)


def mesh_from(spec):
    """spec = (import 'module:function', args tuple)."""
    if spec not in _MESH: _MESH[spec] = _builder(spec[0])(*spec[1])
    return _MESH[spec]


def _task(spec, n, defect, clamp_r, dt, omegas, load_full, gather):
    import psutil
    t0 = time.perf_counter(); c0 = time.process_time(); s0 = dict(STATS); mesh = mesh_from(spec); key = (spec, n, defect, clamp_r)
    if key not in _SYS:
        for v in _SYS.values():
            if getattr(v, '_pardiso', None) is not None: v._pardiso.release()
        _SYS.clear(); _SYS[key] = mesh.system(n, defect=defect, clamp_r=clamp_r)
        mesh._cache.clear(); import gc; gc.collect()        # keep only the current reduced system (worker RAM)
    build_s = time.perf_counter()-t0; retries = 0
    while True:
        try:
            out, res = solve(_SYS[key], omegas, dt, load_full, gather); break
        except (MemoryError, RuntimeError, SystemError) as e:   # SuperLU allocation failure (transient): retry
            if retries >= 5 or not (isinstance(e, (MemoryError, SystemError)) or 'MALLOC' in str(e).upper() or 'memory' in str(e).lower()): raise
            retries += 1; import gc; gc.collect(); time.sleep(5*retries)
    mi = psutil.Process().memory_info()
    return out, dict(residual=res, wall_s=time.perf_counter()-t0, cpu_s=time.process_time()-c0, rss=mi.rss, peak_commit=getattr(mi, 'peak_pagefile', 0),
                     pid=os.getpid(), retries=retries, n_omega=len(omegas), solver=SOLVER, build_s=build_s, **{k: v-s0[k] for k, v in STATS.items()})


def _init(solver='superlu', threads=1):
    global SOLVER
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k] = '1'
    SOLVER = solver; os.environ['TRAXIS_SOLVER'] = solver
    if solver == 'pardiso':
        from traxis import pardiso_mkl as pm
        pm.set_threads(threads)


# ---------------------------------------------------------------------------------------------- queue plumbing
STOP_FILE = None          # set by the queue runner; a solve batch is not started while this file exists


class StopRequested(Exception):
    pass


def stop_check():
    if STOP_FILE is not None and os.path.exists(STOP_FILE): raise StopRequested(f'stop file {STOP_FILE}')


def atomic_savez(path, **arrays):
    """np.savez to a temporary name, then rename: an interrupted write never leaves a truncated cache file."""
    path = str(path); tmp = path+'.tmp.npz'; np.savez(tmp, **arrays); os.replace(tmp, path)


def atomic_text(path, text):
    path = str(path); tmp = path+'.tmp'
    with open(tmp, 'w') as fh: fh.write(text)
    os.replace(tmp, path)


SWAP_LIMIT = 4e9          # amendment 2: stop if swap use exceeds 4 GB


class SwapLimit(Exception):
    pass


def swap_used():
    import psutil
    return psutil.swap_memory().used


def swap_check(where=''):
    u = swap_used()
    if u > SWAP_LIMIT: raise SwapLimit(f'swap use {u/1e9:.2f} GB > {SWAP_LIMIT/1e9:.0f} GB {where}')
    return u


COMMIT_PER_NNZ = 1.30e3   # bytes of Windows commit SuperLU reserves per nonzero of A (measured 1.22-1.26e3, complex, MMD)
COMMIT_MARGIN = 2.5e9


def available_commit():
    """Windows: commit limit headroom (RAM + pagefile - committed). Elsewhere: available RAM."""
    import ctypes
    import sys
    if sys.platform != 'win32':
        import psutil
        return psutil.virtual_memory().available
    class MS(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong)]+[(k, ctypes.c_ulonglong) for k in ('tp', 'ap', 'tpf', 'apf', 'tv', 'av', 'ae')]
    m = MS(); m.dwLength = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.apf


PARDISO_COMMIT_BASE, PARDISO_COMMIT_PER_NNZ = 0.6e9, 200.   # per worker (measured: ~1.05 GB at 3.4 M nonzeros incl. mesh/system build)
CORES = 12                                                    # physical cores (8 P + 4 E)
LAYOUT = None                                                 # (workers, threads) chosen from the pilot; None = workers x 1


def workers_for(nnz, requested, solver=None):
    """Worker count such that simultaneous solver reservations fit the commit headroom. SuperLU reserves ~1.3 kB per
    nonzero of A up front (4.3 GB at 3.4 M nonzeros; over-subscription makes factorisations fail and retry); PARDISO
    allocates what it uses (~0.2 GB per worker at these sizes plus the mesh/system build)."""
    per = (PARDISO_COMMIT_BASE+PARDISO_COMMIT_PER_NNZ*nnz) if (solver or SOLVER) == 'pardiso' else COMMIT_PER_NNZ*nnz
    return int(max(1, min(requested, (available_commit()-COMMIT_MARGIN)//per)))


def layout_for(nnz, requested):
    """(workers, threads per worker) for PARDISO: the pilot's best layout, reduced to fit the commit headroom;
    threads fill the physical cores. SuperLU: (workers_for, 1)."""
    if SOLVER != 'pardiso': return workers_for(nnz, requested), 1
    w0, t0 = LAYOUT or (requested, 1); W = workers_for(nnz, min(w0, requested)); T = t0 if W >= w0 else max(t0, CORES//W); return W, T


class Pool:
    peak_swap = 0

    def __init__(self, workers, solver=None, threads=1):
        from concurrent.futures import ProcessPoolExecutor
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k] = '1'
        self.solver = solver or SOLVER; self.threads = threads
        recycle = 8 if self.solver == 'superlu' else None     # recycling frees memory SuperLU leaks after failed allocations
        self.ex = ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(self.solver, threads), max_tasks_per_child=recycle)
        self.workers = workers

    def map_omegas(self, spec, n, defect, clamp_r, dt, omegas, load_full, gather, chunk=None):
        """Split the omega list into chunks over the workers; returns the stacked result and per-task metadata."""
        return self.map_jobs([(spec, n, defect, clamp_r, dt, omegas, load_full, gather)], chunk)[0]

    def map_jobs(self, jobs, chunk=None):
        """Several (spec, n, defect, clamp_r, dt, omegas, load_full, gather) jobs submitted together. Each job is split into
        max(1, workers // len(jobs)) chunks, so that a worker normally handles one job (one system build and analysis)."""
        from concurrent.futures import TimeoutError as FTimeout
        args, owner = [], []
        for j, (spec, n, defect, clamp_r, dt, omegas, load_full, gather) in enumerate(jobs):
            omegas = list(omegas); c = chunk or max(1, math.ceil(len(omegas)/max(1, self.workers//len(jobs))))
            for i in range(0, len(omegas), c): args.append((spec, n, defect, clamp_r, dt, omegas[i:i+c], load_full, gather)); owner.append(j)
        stop_check()
        Pool.peak_swap = max(Pool.peak_swap, swap_check('before submission'))
        futs = [self.ex.submit(_task, *a) for a in args]; parts = []
        for a, f in zip(args, futs):
            for attempt in range(4):                       # resubmit a chunk that failed in its worker (transient SuperLU errors)
                try:
                    while True:
                        try:
                            parts.append(f.result(timeout=2.)); break
                        except FTimeout:
                            pass
                        finally:
                            try:
                                Pool.peak_swap = max(Pool.peak_swap, swap_check('during solves'))
                            except SwapLimit:
                                for g in futs: g.cancel()
                                self.ex.shutdown(wait=False, cancel_futures=True); raise
                    break
                except (MemoryError, RuntimeError, SystemError) as e:
                    if attempt == 3: raise
                    print(f'  resubmitting a chunk after {type(e).__name__}: {str(e)[:80]}', flush=True); time.sleep(10); f = self.ex.submit(_task, *a)
        out = []
        for j in range(len(jobs)):
            pj = [p for p, o in zip(parts, owner) if o == j]
            out.append((np.concatenate([p[0] for p in pj]), [p[1] for p in pj]))
        return out

    def submit(self, *args):
        return self.ex.submit(_task, *args)

    def close(self):
        self.ex.shutdown()


# -------------------------------------------------------------------------------------------------- time synthesis
class Synthesis:
    """Exponential-window synthesis of processed (burst-convolved) records from frequency samples.

    Grid: T_p = N_p dt, N_p = next_fast_len(2 nsteps); sigma = ln(1/alias)/T_p; omega_m = 2 pi m / T_p - i sigma,
    m = 0 .. M with m / T_p <= fmax. For a record u^k (u^0 = 0) with transform U(z), the burst-convolved shifted record
    y_j = sum_i u^(i+1) b_(j-i) has Y(z) = z U(z) B(z); y_j = exp(sigma j dt) * irfft(Y)_j (aliasing exp(-sigma T_p))."""

    def __init__(self, dt, nsteps, fmax=1200e3, alias=1e-6):      # amendment 2: 1200 kHz (amendment 1: 800 kHz)
        self.dt, self.nsteps = dt, nsteps; self.Np = next_fast_len(2*nsteps); self.Tp = self.Np*dt
        self.sigma = math.log(1/alias)/self.Tp; self.M = int(math.floor(fmax*self.Tp+1e-9))
        self.omegas = 2*np.pi*np.arange(self.M+1)/self.Tp-1j*self.sigma; self.fmax = fmax; self.alias = alias

    def burst_spectrum(self, b):
        """B(z_m) = sum_k b_k z_m^-k for sampled burst b (k = 0 ..)."""
        b = np.asarray(b, float); k = np.flatnonzero(b); out = np.zeros(self.M+1, complex)
        for i0 in range(0, len(k), 4096):
            kk = k[i0:i0+4096]; out += np.exp(-1j*np.outer(self.omegas, kk*self.dt))@b[kk]
        return out

    def records(self, U, B):
        """U: (M+1, ...) transforms at the grid; B: (M+1,) burst spectrum -> processed records (nsteps, ...)."""
        z = np.exp(1j*self.omegas*self.dt); Y = (z*B).reshape((-1,)+(1,)*(U.ndim-1))*U
        full = np.zeros((self.Np//2+1,)+U.shape[1:], complex); full[:self.M+1] = Y
        y = irfft(full, n=self.Np, axis=0)[:self.nsteps]
        return y*np.exp(self.sigma*self.dt*np.arange(self.nsteps)).reshape((-1,)+(1,)*(U.ndim-1))

    def meta(self):
        return dict(Np=self.Np, Tp_s=self.Tp, sigma_per_s=self.sigma, fmax_hz=self.fmax, n_freq=self.M+1, alias=self.alias)
