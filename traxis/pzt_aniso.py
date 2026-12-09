"""Anisotropic-order piezoelectric hexahedra: GLL Lagrange of order ``pxy`` in-plane and ``pz``
through the thickness (displacement and potential), Gauss integration with consistent mass.
With pxy = pz this is identical to ``spectral_piezoelectric.element_matrices``."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from numpy.polynomial import Polynomial
from scipy import sparse

from traxis.tensor_hex import line_rule


@lru_cache(maxsize=None)
def _line(order, nq):
    nodes = line_rule(order)[0]; x, w = np.polynomial.legendre.leggauss(nq)
    polys = [Polynomial.fromroots(np.delete(nodes, i))/np.prod(nodes[i]-np.delete(nodes, i)) for i in range(order+1)]
    return np.array([p(x) for p in polys]).T, np.array([p.deriv()(x) for p in polys]).T, w


@lru_cache(maxsize=None)
def basis(pxy, pz):
    Nx, Gx, wx = _line(pxy, pxy+2); Nz, Gz, wz = _line(pz, pz+2)
    def prod(a, b, c): return np.einsum('ai,bj,ck->abcijk', a, b, c).reshape(len(a)*len(b)*len(c), -1)
    shape = prod(Nx, Nx, Nz); grad = np.stack([prod(Gx, Nx, Nz), prod(Nx, Gx, Nz), prod(Nx, Nx, Gz)], axis=1)
    return shape, grad, np.einsum('a,b,c->abc', wx, wx, wz).ravel()


def element_matrices(points, material, pxy=5, pz=5):
    N, ref, w = basis(pxy, pz); nl = N.shape[1]
    J = ref@points; det = np.linalg.det(J)
    if np.any(det <= 0): raise ValueError('inverted PZT element')
    grad = np.linalg.inv(J)@ref; weight = w*det
    strain = np.zeros((len(w), 6, 3*nl))
    for i in range(3): strain[:, i, i*nl:(i+1)*nl] = grad[:, i]
    for row, i, j in [(3, 1, 2), (4, 0, 2), (5, 0, 1)]:
        strain[:, row, i*nl:(i+1)*nl] = grad[:, j]; strain[:, row, j*nl:(j+1)*nl] = grad[:, i]
    c, e, eps = material.stress_charge
    K = np.einsum('qji,jk,qkl,q->il', strain, c, strain, weight, optimize=True)
    B = np.einsum('qji,jk,qkl,q->il', strain, e.T, grad, weight, optimize=True)
    D = np.einsum('qji,jk,qkl,q->il', grad, eps, grad, weight, optimize=True)
    M = material.density_kg_m3*N.T@(weight[:, None]*N)
    return K, M, B, D, float(weight.sum())


def assemble(mesh, material, pxy, pz):
    """Sparse global K (3n), M (3n, component blocks), B (3n x n), D (n x n) like spectral_piezoelectric."""
    n = len(mesh.points_m); parts = [[], [], [], []]; volume = 0.
    for el in mesh.hexahedra:
        K, M, B, D, v = element_matrices(mesh.points_m[el], material, pxy, pz); volume += v
        ids = np.concatenate([el+i*n for i in range(3)])
        for k, (A, r, c) in enumerate([(K, ids, ids), (M, el, el), (B, ids, el), (D, el, el)]):
            parts[k].append((np.repeat(r, len(c)), np.tile(c, len(r)), A.ravel()))
    out = []
    for k, shape in enumerate([(3*n, 3*n), (n, n), (3*n, n), (n, n)]):
        r, c, d = (np.concatenate(x) for x in zip(*parts[k]))
        out.append(sparse.coo_matrix((d, (r, c)), shape=shape).tocsc())
    return SimpleNamespace(stiffness=out[0], mass=sparse.kron(sparse.eye(3), out[1], format='csc'),
                           coupling=out[2], dielectric=out[3], volume_m3=volume)
