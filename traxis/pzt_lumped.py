"""GLL-lumped (diagonal) mass for the anisotropic-order PZT hexahedra of traxis.pzt_aniso (speedup (a), 2026-12-11).

The body basis is GLL Lagrange of order pxy in-plane and pz through the thickness. pzt_aniso integrates the mass with
Gauss rules (consistent, the reference). Here the same mass integral is evaluated with the tensor GLL rule on the
element's own nodes, so the basis is collocated and the matrix is diagonal:
    M_ii = rho * sum over elements containing node i of  w_i^GLL * det J(x_i).
For affine elements this equals the row sum of the exactly integrated consistent mass (GLL quadrature integrates each
basis function exactly); for curved rim elements it is the standard spectral-element lumping. Off by default
(sparse_pzt.build_body(..., body_mass='lumped')); the consistent-mass body stays the reference.
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial
from scipy import sparse

from traxis.tensor_hex import line_rule


@lru_cache(maxsize=None)
def _nodal(order):
    """Derivatives of the GLL Lagrange basis at the GLL nodes, G[q, i] = l_i'(x_q), and the GLL weights."""
    nodes, weights = line_rule(order)[:2]
    polys = [Polynomial.fromroots(np.delete(nodes, i))/np.prod(nodes[i]-np.delete(nodes, i)) for i in range(order+1)]
    return np.array([p.deriv()(nodes) for p in polys]).T, np.asarray(weights, float)


@lru_cache(maxsize=None)
def nodal_basis(pxy, pz):
    """Reference gradients at the element nodes (same node ordering as pzt_aniso.basis) and tensor GLL weights."""
    Gx, wx = _nodal(pxy); Gz, wz = _nodal(pz); Ix, Iz = np.eye(pxy+1), np.eye(pz+1)
    def prod(a, b, c): return np.einsum('ai,bj,ck->abcijk', a, b, c).reshape(len(a)*len(b)*len(c), -1)
    grad = np.stack([prod(Gx, Ix, Iz), prod(Ix, Gx, Iz), prod(Ix, Ix, Gz)], axis=1)
    return grad, np.einsum('a,b,c->abc', wx, wx, wz).ravel()


def lumped_diagonal(mesh, material, pxy, pz):
    """Per-node lumped mass (length n) of the body mesh (points_m, hexahedra)."""
    ref, w = nodal_basis(pxy, pz); m = np.zeros(len(mesh.points_m))
    for el in mesh.hexahedra:
        det = np.linalg.det(ref@mesh.points_m[el])
        if np.any(det <= 0): raise ValueError('inverted PZT element')
        np.add.at(m, el, w*det)
    return material.density_kg_m3*m


def lumped_mass(mesh, material, pxy, pz):
    """3n x 3n diagonal mass in the component-block layout of pzt_aniso.assemble (kron(I3, M_scalar))."""
    return sparse.kron(sparse.eye(3), sparse.diags(lumped_diagonal(mesh, material, pxy, pz)), format='csc')
