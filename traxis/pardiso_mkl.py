"""Intel MKL PARDISO for complex symmetric / unsymmetric sparse systems (ctypes; pypardiso supports real float64 only).

Used by traxis.axisym_fd for A(omega) = K + diag(d(omega)), K real symmetric: the sparsity pattern is the same at every
frequency, so the symbolic analysis (phase 11, METIS ordering) is done once per matrix pattern and only the numerical
factorisation (phase 22) and solve (phase 33) are repeated per frequency.

mtype 6  = complex symmetric (upper triangle, Bunch-Kaufman pivoting with 1e-8 pivot perturbation + iterative refinement);
mtype 13 = complex unsymmetric (full matrix, scaling + weighted matching), the fallback.
Protocol: docs/dataset-step2-protocol-amendment-4.md.
"""
import ctypes
import glob
import os
import sys

import numpy as np
from scipy import sparse

_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        path = os.environ.get('PYPARDISO_MKL_RT')
        if path is None:
            c = sorted(glob.glob(os.path.join(sys.prefix, 'Library', 'bin', 'mkl_rt*.dll')) + glob.glob(os.path.join(sys.prefix, 'lib', 'libmkl_rt.so*')), key=len)
            if not c: raise ImportError('mkl_rt not found (pip install mkl)')
            path = c[0]
        L = ctypes.CDLL(path); i32 = ctypes.POINTER(ctypes.c_int32)
        L.pardiso.argtypes = [ctypes.POINTER(ctypes.c_int64), i32, i32, i32, i32, i32, ctypes.c_void_p, i32, i32, i32, i32, i32, i32,
                              ctypes.c_void_p, ctypes.c_void_p, i32]
        L.pardiso.restype = None
        L.MKL_Set_Num_Threads.argtypes = [ctypes.c_int]; L.MKL_Get_Max_Threads.restype = ctypes.c_int
        _LIB = L
    return _LIB


def set_threads(n):
    lib().MKL_Set_Num_Threads(int(n))


def max_threads():
    return int(lib().MKL_Get_Max_Threads())


class Pardiso:
    """Factor/solve A = K + diag(d) for many diagonal shifts d (complex), fixed pattern."""

    def __init__(self, K, mtype=6):
        self.mtype = mtype; K = sparse.csr_matrix(K, dtype=float); n = K.shape[0]
        S = sparse.triu(K, format='csr') if mtype == 6 else K.copy()
        S = (S + sparse.csr_matrix((np.full(n, 1.0), (np.arange(n), np.arange(n))), shape=(n, n))).tocsr()   # explicit diagonal
        S.sort_indices()
        # values of K at S's pattern (diagonal entries were shifted by +1 above, undo exactly)
        self.n = n; self.ia = S.indptr.astype(np.int32); self.ja = S.indices.astype(np.int32)
        rows = np.repeat(np.arange(n), np.diff(S.indptr)); self.diag_pos = np.flatnonzero(rows == S.indices)
        assert len(self.diag_pos) == n
        base = S.data.copy(); base[self.diag_pos] -= 1.0; self.kdata = base
        self.pt = np.zeros(64, np.int64); self.iparm = np.zeros(64, np.int32); ip = self.iparm
        ip[0] = 1; ip[1] = 2; ip[7] = 0; ip[34] = 1                       # user iparm, METIS, auto refinement, zero-based
        if mtype == 6: ip[9] = 8; ip[10] = 0; ip[12] = 0                  # perturbation 1e-8, no scaling/matching (pattern-only analysis)
        else: ip[9] = 13; ip[10] = 1; ip[12] = 1                         # unsymmetric: scaling + matching
        ip[17] = -1                                                      # report factor nnz
        self.data = np.zeros(len(self.ja), complex); self._analysed = False; self.factor_nnz = 0
        self.mem_kb = dict(analysis_peak=0, factor_permanent=0, total_peak=0)

    def _call(self, phase, b=None, x=None, nrhs=1):
        err = ctypes.c_int32(0); i32 = ctypes.c_int32
        p = lambda v: ctypes.byref(i32(v))
        lib().pardiso(self.pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), p(1), p(1), p(self.mtype), p(phase), p(self.n),
                      self.data.ctypes.data, self.ia.ctypes.data_as(ctypes.POINTER(i32)), self.ja.ctypes.data_as(ctypes.POINTER(i32)),
                      None, p(nrhs), self.iparm.ctypes.data_as(ctypes.POINTER(i32)), p(0),
                      None if b is None else b.ctypes.data, None if x is None else x.ctypes.data, ctypes.byref(err))
        if err.value != 0: raise RuntimeError(f'PARDISO phase {phase} error {err.value}')

    def factor(self, d):
        self.data[:] = self.kdata; self.data[self.diag_pos] += d
        if not self._analysed:
            if self.mtype == 13: self._call(12)          # matching uses values: analyse + factor together
            else: self._call(11); self._call(22)
            self._analysed = self.mtype == 6
            ip = self.iparm; self.mem_kb = dict(analysis_peak=int(ip[14]), factor_permanent=int(ip[15]), total_peak=int(ip[15]+ip[16]))
            self.factor_nnz = int(ip[17])
        else:
            self._call(22)
        self.perturbed = int(self.iparm[13])

    def solve(self, f):
        f = np.asarray(f, complex); one = f.ndim == 1; F = f.reshape(self.n, -1); nrhs = F.shape[1]
        b = np.ascontiguousarray(F.T); x = np.zeros_like(b)             # (nrhs, n) C-order == column-major (n, nrhs)
        self._call(33, b, x, nrhs); self.refinement_steps = int(self.iparm[6])
        X = x.T; return X[:, 0] if one else X.reshape(f.shape)

    def release(self):
        if self.pt.any():
            try: self._call(-1)
            except RuntimeError: pass
            self.pt[:] = 0; self._analysed = False

    def __del__(self):
        try: self.release()
        except Exception: pass
