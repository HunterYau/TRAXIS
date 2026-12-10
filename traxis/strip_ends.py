"""2-D plane-strain strip with independent end conditions (new module; plane_strain_sem is untouched).

build_strip_ends(...) generalizes plane_strain_sem.build_strip: the left and right ends each get their own absorbing
layer length and eta_max; a layer length of 0 makes that end a traction-free edge at x = 0 or x = plate_length.
With equal layers it reproduces build_strip exactly (unit-tested). Elements inside [-left, plate_length] depend only
on the breakpoints there, so a free-edge strip and a long-layer reference strip share that mesh node for node.
"""
import time

import numpy as np
from scipy import sparse

from .plane_strain_sem import RHO, Strip, element_stiffness, segment_edges
from .tensor_hex import line_rule


def default_eta_max(layer_m):
    return 9*5400*4/layer_m


def build_strip_ends(order, h, z_edges, *, breakpoints_x, plate_length=.5, notch=None, left_layer_m=.36, right_layer_m=.36,
                     eta_max_left=None, eta_max_right=None, max_dofs=600000):
    tick = time.perf_counter(); p = order; q = p+1
    ends = [-left_layer_m, 0., plate_length, plate_length+right_layer_m]
    xb = sorted(set(ends+list(breakpoints_x)+([notch[0], notch[1]] if notch else [])))
    xe = segment_edges(xb, h); ze = np.asarray(z_edges, float)
    if notch and min(abs(ze-notch[2])) > 1e-12: raise ValueError('Notch depth must be a z edge')
    nxe, nze = len(xe)-1, len(ze)-1
    nodes1, *_ = line_rule(p)
    gx = np.concatenate([xe[i]+(nodes1[:-1]+1)/2*(xe[i+1]-xe[i]) for i in range(nxe)]+[[xe[-1]]])
    gz = np.concatenate([ze[i]+(nodes1[:-1]+1)/2*(ze[i+1]-ze[i]) for i in range(nze)]+[[ze[-1]]])
    if 2*len(gx)*len(gz) > max_dofs: raise MemoryError('Strip exceeds the DOF cap')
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
    eta = np.zeros(len(points))
    if left_layer_m > 0:
        el = default_eta_max(left_layer_m) if eta_max_left is None else eta_max_left
        eta += el*np.clip(-points[:, 0]/left_layer_m, 0, 1)**3
    else: el = 0.
    if right_layer_m > 0:
        er = default_eta_max(right_layer_m) if eta_max_right is None else eta_max_right
        eta += er*np.clip((points[:, 0]-plate_length)/right_layer_m, 0, 1)**3
    else: er = 0.
    return Strip(p, xe, ze, kept, points, K, np.repeat(mass, 2), np.repeat(eta, 2),
                 dict(order=p, h_m=h, z_edges_m=list(ze), notch=notch, left_layer_m=left_layer_m, right_layer_m=right_layer_m,
                      eta_max_left=el, eta_max_right=er, dofs=2*len(points), nnz=int(K.nnz), elements=int(kept.sum()),
                      max_element_dx_m=float(np.diff(xe).max()), build_s=time.perf_counter()-tick))
