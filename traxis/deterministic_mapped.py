"""Deterministic-order variant of the mapped-GLL elasticity kernel (new module; the original
gpu_mapped_tensor kernel is untouched and stays the default everywhere).

The original kernel scatters element results with atomicAdd, whose summation order varies from run
to run. Here each element writes its local result to a buffer (no atomics) and a gather kernel sums
each node's contributions in a fixed order (ascending element index), so results are bitwise
reproducible, and nodes whose element lists are identical in two meshes get bitwise identical sums.
Cost: one extra buffer write/read per application.
"""
import numpy as np

from traxis.gpu_mapped_tensor import KERNEL
from traxis.tensor_hex import line_rule

_ELEM = KERNEL.replace('mapped_tensor_apply', 'mapped_tensor_local').replace(
    'const double* x, double* y, int order, long long ns,', 'const double* x, double* contrib, int order, long long ns,').replace(
    'atomicAdd(y+node+c*ns,scale*value);', 'contrib[((long long)e*3+c)*n+t]=scale*value;')
_GATHER = r'''
extern "C" __global__ void gather(const long long* ptr, const long long* base, const double* contrib, double* y,
                                  long long ns, int n) {
    long long r = (long long)blockIdx.x*blockDim.x + threadIdx.x; if (r >= 3*ns) return;
    long long node = r % ns; int c = (int)(r / ns); double s = 0.;
    for (long long k = ptr[node]; k < ptr[node+1]; ++k) s += contrib[base[k] + (long long)c*n];
    y[r] = s;
}
'''


class DeterministicMappedStorage:
    def __init__(self, cp, system, ns):
        if 'atomicAdd' in _ELEM: raise RuntimeError('kernel rewrite failed')
        self.cp = cp; mesh = system.mesh; self.order = mesh.order; q = self.order+1; n = q**3; self.n = n
        ids = np.asarray(mesh.element_nodes, dtype=np.int64); self.ne = ne = len(ids); self.ns = ns
        self.derivative = cp.asarray(np.ascontiguousarray(line_rule(self.order)[2]), dtype=cp.float64)
        self.indices = cp.asarray(ids, dtype=cp.int32)
        self.inverse = cp.asarray(system.inverse_jacobians, dtype=cp.float64)
        self.volume = cp.asarray(system.volume_weights_m3, dtype=cp.float64)
        self.lam, self.mu = system.material.lame
        flat = ids.ravel(); e = np.repeat(np.arange(ne, dtype=np.int64), n); t = np.tile(np.arange(n, dtype=np.int64), ne)
        order = np.lexsort((e, flat))                          # by node, then ascending element (fixed order)
        ptr = np.zeros(ns+1, dtype=np.int64); np.add.at(ptr, flat+1, 1); ptr = np.cumsum(ptr)
        self.ptr = cp.asarray(ptr); self.base = cp.asarray(e[order]*3*n+t[order])
        self.contrib = cp.zeros(ne*3*n)
        self.k_elem = cp.RawKernel(_ELEM, 'mapped_tensor_local', options=('--std=c++11', f'-DLOCAL_NODES={n}'))
        self.k_gather = cp.RawKernel(_GATHER, 'gather')

    def _launch(self, values, result, stiffness_scale=0., mass_scale=0., *, inverse=False):
        if inverse or mass_scale != 0.: raise ValueError('stiffness only')
        self.k_elem((max(1, self.ne),), (256,), (self.derivative, self.indices, self.inverse, self.volume, values, self.contrib,
                                                np.int32(self.order), np.int64(self.ns), np.float64(self.lam), np.float64(self.mu),
                                                np.float64(stiffness_scale), np.int32(self.ne)))
        self.k_gather(((3*self.ns+255)//256,), (256,), (self.ptr, self.base, self.contrib, result, np.int64(self.ns), np.int32(self.n)))
