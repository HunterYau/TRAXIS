"""Opt-in, FP64 operations for the round scattering table study."""
from time import perf_counter

import numpy as np
from scipy import sparse

from traxis import axisym_harmonic as ax, pardiso_mkl as pm


def flat_weights(mesh):
    """Healthy lumped mass only, with the same GLJ/GLL weights as assembly."""
    xg, wg, _ = ax.gll_rule(mesh.order)
    _, wj, _ = ax.glj01_rule(mesh.order)
    radius = np.diff(mesh.r_edges)/2
    rq = mesh.r_edges[:-1, None]+(xg+1)*radius[:, None]
    wr = wg*radius[:, None]*rq
    wr[0] = wj*radius[0]**2
    dz = np.diff(mesh.z_edges)
    # Respect the baseline element assembly's equal-thickness cache key.
    for j, delta in enumerate(dz):
        first = next(k for k in range(j+1) if round(dz[k], 15) == round(delta, 15))
        dz[j] = dz[first]
    wz = dz[:, None]*wg/2
    mass = np.zeros(mesh.nodes)
    for nodes, (i,j) in zip(mesh.elements, mesh.el_ij, strict=True):
        mass[nodes] += mesh.rho*np.kron(wr[i], wz[j])
    return mass


def assemble_order(mesh, order, *, defect, clamp_r, curved_element=None, batch_size=96):
    """Assemble one order directly, grouping one radial column at a time.

    The element, quadrature, damping and constraint maps are shared with
    the original solver. Moving the order polynomial inside assembly can
    change floating-point summation order.
    """
    active = ~mesh.recess_el if defect else np.ones(len(mesh.elements), bool)
    chosen = np.flatnonzero(active)
    mass = np.zeros(mesh.nodes)
    shape = (3*mesh.nodes,)*2
    blocks = []
    batch = []
    cached = {}
    old_radial = -1

    def flush():
        values, rows, columns = (np.concatenate(v) for v in zip(*batch, strict=True))
        blocks.append(sparse.coo_matrix((values, (rows, columns)), shape=shape).tocsr())
        batch.clear()

    for element in chosen:
        i, j = mesh.el_ij[element]
        if i != old_radial:
            cached.clear()
            old_radial = i
        nodes = mesh.elements[element]
        if defect and hasattr(mesh, "moved_el") and mesh.moved_el[element]:
            matrices = curved_element(mesh.points_def[nodes], lam=mesh.lam, mu=mesh.mu,
                                      order=mesh.order)[:4]
            key = None
        else:
            z_bottom, z_top = mesh.z_edges[j:j+2]
            key = round(z_top-z_bottom, 15)
            matrices = None if key in cached else ax.element_matrices(
                *mesh.r_edges[i:i+2], z_bottom, z_top, axis=(i == 0),
                lam=mesh.lam, mu=mesh.mu, order=mesh.order)
        if matrices is not None:
            k0, k1, k2, weights = matrices
            stiffness = k0 if order == 0 else k0+order*k1+(order*order)*k2
            row, col = np.nonzero(stiffness)
            local = (stiffness[row, col], row, col, weights)
            if key is not None:
                cached[key] = local
        else:
            local = cached[key]
        values, row, column, weights = local
        dofs = (3*nodes[:, None]+np.arange(3)).ravel().astype(np.int32)
        batch.append((values, dofs[row], dofs[column]))
        mass[nodes] += mesh.rho*weights
        if len(batch) >= batch_size:
            flush()
    if batch:
        flush()
    # Pairwise summation avoids rescanning one nearly full CSR for each batch.
    while len(blocks) > 1:
        combined = [a+b for a,b in zip(blocks[::2], blocks[1::2])]
        if len(blocks) % 2:
            combined.append(blocks[-1])
        blocks = combined
    stiffness = blocks[0]
    stiffness.eliminate_zeros()
    return mesh.reduce_system(order, stiffness, mass, defect=defect, clamp_r=clamp_r)


def residual_real(stiffness, diagonal, solution, load):
    """Complex residual with one real CSR multiplication on split RHS columns."""
    x = np.ascontiguousarray(solution)
    real_columns = x.reshape(x.shape[0], -1).view(np.float64)
    stiffness_x = (stiffness@real_columns).view(np.complex128).reshape(x.shape)
    shift = diagonal if x.ndim == 1 else diagonal[:, None]
    return load-(stiffness_x+shift*x)


class TimedPardiso(pm.Pardiso):
    """Measure actual MKL phases without altering matrix data or acceptance."""
    def __init__(self, stiffness, ordering=2, factor_mode=0):
        start = perf_counter()
        super().__init__(stiffness)
        self.iparm[1] = ordering
        self.iparm[23] = factor_mode
        self.phase_seconds = {"setup": perf_counter()-start}
        self.phase_calls = {}

    def _call(self, phase, *args):
        start = perf_counter()
        result = super()._call(phase, *args)
        key = str(phase)
        self.phase_seconds[key] = self.phase_seconds.get(key, 0.0)+perf_counter()-start
        self.phase_calls[key] = self.phase_calls.get(key, 0)+1
        return result
