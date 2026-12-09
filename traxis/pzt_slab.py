"""Small-slab PZT studies (new module; existing solvers untouched).

* ``spectral_disk_mesh`` / ``attach_spectral_disk``: an all-hex Qp GLL PZT disk (default Q5)
  with the outer boundary nodes EXACTLY on the circle (transfinite map), tied to the plate by
  the same surface-interpolation constraint as ``pzt_body.attach_disk`` and returned as the
  same ``BodyAttachment``, so ``gpu_pzt_body.couple_gpu_bodies`` accepts it unchanged.
* ``SlabRun``: device-resident global central difference for a uniform Q5 ``TensorLayout``
  host plus coupled PZT bodies, with a mass-proportional absorbing frame on the host.

Tie (both body types): every body node on the bonded face is ELIMINATED,
u_body(x_node) = sum_j N_j(x_node) u_host,j, where N_j are the host's Q5 GLL basis functions
of the host cell containing x_node, restricted to that cell's bonded-face nodes. Body
stiffness, mass and electrical coupling are projected by that map (T' K T, T' M T, T' g).
This is a one-sided collocation (master/slave) tie: not conforming and not a mortar.
"""
import math
from types import SimpleNamespace

import numpy as np

from traxis.piezoelectric import PiezoSystem, electrode_port
from traxis.pzt_body import BodyAttachment
from traxis.pzt_receiver import _point_weights
from traxis.spectral_piezoelectric import assemble as spectral_assemble
from traxis.tensor_hex import line_rule


def spectral_disk_mesh(geometry, *, side_cells=2, radial_cells=1, layers=1, order=5):
    """Square core + four annular blocks; annular GLL nodes mapped transfinitely so that
    every outer-boundary node lies on the circle (isoparametric curved boundary)."""
    R, T = geometry.radius_m, geometry.thickness_m; a = .45*R
    g = (line_rule(order)[0]+1)/2
    U, V = (x.ravel() for x in np.meshgrid(g, g, indexing='ij'))
    maps = []; edges = np.linspace(-a, a, side_cells+1)
    for i in range(side_cells):
        for j in range(side_cells):
            maps.append(np.c_[edges[i]+(edges[i+1]-edges[i])*U, edges[j]+(edges[j+1]-edges[j])*V])
    for side in range(4):
        c, s = math.cos(side*math.pi/2), math.sin(side*math.pi/2); rot = np.array([[c, -s], [s, c]])
        for i in range(radial_cells):
            for j in range(side_cells):
                u = (i+U)/radial_cells; v = -1+2*(j+V)/side_cells
                inner = np.c_[np.full_like(v, a), a*v]; outer = R*np.c_[np.cos(np.pi*v/4), np.sin(np.pi*v/4)]
                maps.append(((1-u)[:, None]*inner+u[:, None]*outer)@rot.T)
    points, index, elements = [], {}, []
    for xy in maps:
        for k in range(layers):
            z = (k+g)*T/layers
            xyz = np.c_[np.repeat(xy, len(z), axis=0), np.tile(z, len(xy))]
            local = []
            for x in xyz:
                key = tuple(np.rint(x/R*1e9).astype(np.int64))
                if key not in index: index[key] = len(points); points.append(x)
                elif np.linalg.norm(points[index[key]]-x) > R*1e-11: raise ArithmeticError('node merge mismatch')
                local.append(index[key])
            elements.append(local)
    p = np.array(points); o = order
    predicted = ((side_cells*o+1)**2+4*side_cells*radial_cells*o*o)*(layers*o+1)
    if len(p) != predicted: raise ArithmeticError('all-hex topology count mismatch')
    return SimpleNamespace(points_m=p, hexahedra=np.array(elements, dtype=int), order=order,
                           side_cells=side_cells, radial_cells=radial_cells, layers=layers)


def tie_map(layout, xyz, contact, surface):
    """Rows: body contact DOFs (component-major, n body nodes); cols: host DOFs. Q5 surface trace."""
    n = len(xyz); host = layout.screen['vector_dofs']; nz = layout.cells[2]*layout.order+1
    z = layout.plate.thickness_m if surface == 'top' else 0.
    rows, cols, vals = [], [], []
    for node in contact:
        ids, w = _point_weights(layout, (*xyz[node, :2], z))
        keep = ids % nz == (nz-1 if surface == 'top' else 0); ids, w = ids[keep], w[keep]
        if abs(w.sum()-1) > 1e-11: raise ArithmeticError('surface interpolation lost partition of unity')
        for c in range(3):
            rows.extend([node+c*n]*len(ids)); cols.extend(ids+c*host//3); vals.extend(w)
    return rows, cols, vals


def attach_spectral_disk(layout, material, geometry, *, first_dof=None, electrical='open', order=5,
                         side_cells=2, radial_cells=1, layers=1, input_capacitance_f=0.,
                         max_workspace_mib=3072):
    from scipy import sparse
    if electrical not in ('open', 'voltage'): raise ValueError('electrical state must be open or voltage')
    if not np.array_equal(layout.transform, np.eye(3)) or geometry.in_plane_angle_rad != 0:
        raise ValueError('aligned plate and material axes required')
    center = np.asarray(geometry.center_xy_m); R = geometry.radius_m; T = geometry.thickness_m
    if np.any(center-R < 0) or np.any(center+R > [layout.plate.width_m, layout.plate.height_m]):
        raise ValueError('entire disk must lie on plate')
    mesh = spectral_disk_mesh(geometry, side_cells=side_cells, radial_cells=radial_cells, layers=layers, order=order)
    n = len(mesh.points_m); host = layout.screen['vector_dofs']
    first_dof = host if first_dof is None else first_dof
    if first_dof < host: raise ValueError('body DOFs must follow the plate')
    forecast = 6*(3*n)**2*8
    if forecast > max_workspace_mib*2**20: raise MemoryError('spectral PZT dense workspace exceeds budget')
    zl = mesh.points_m[:, 2]; lower = np.flatnonzero(abs(zl) < 1e-9*T); upper = np.flatnonzero(abs(zl-T) < 1e-9*T)
    contact = lower if geometry.surface == 'top' else upper
    xyz = mesh.points_m.copy(); xyz[:, :2] += center
    xyz[:, 2] += layout.plate.thickness_m if geometry.surface == 'top' else -T
    tied = np.concatenate([contact+c*n for c in range(3)]); free = np.setdiff1d(np.arange(3*n), tied)
    rows, cols, vals = tie_map(layout, xyz, contact, geometry.surface)
    rows.extend(free); cols.extend(first_dof+np.arange(len(free))); vals.extend(np.ones(len(free)))
    indices = np.unique(cols)
    Tm = sparse.coo_matrix((vals, (rows, np.searchsorted(indices, cols))), shape=(3*n, len(indices))).tocsr()
    a = spectral_assemble(mesh, material, max_workspace_mib=max_workspace_mib)
    port = electrode_port(PiezoSystem(a.stiffness.toarray(), a.mass.toarray(), a.coupling.toarray(),
                                      a.dielectric.toarray(), a.volume_m3), lower, upper)
    def project(m):
        x = Tm.T@(Tm.T@m.T).T; return (x+x.T)/2
    K = project(port.stiffness_sc); M = project(port.mass)
    g = np.asarray(Tm.T@port.coupling_n_v)*geometry.poling_sign
    cap = port.capacitance_f+input_capacitance_f
    if electrical == 'open': K += np.outer(g, g)/cap
    report = dict(element=f'Q{order} GLL hexahedron, curved (transfinite) boundary, consistent mass',
                  nodes=n, hexahedra=len(mesh.hexahedra), side_cells=side_cells, radial_cells=radial_cells,
                  layers=layers, center_xy_m=center.tolist(), surface=geometry.surface, radius_m=R,
                  thickness_m=T, poling_sign=geometry.poling_sign, material_id=material.id,
                  volume_relative_error=a.volume_m3/(math.pi*R*R*T)-1, capacitance_f=port.capacitance_f,
                  electrical=electrical, bond='perfect tie (surface-interpolation constraint)')
    return BodyAttachment(indices, K, M, g, port.capacitance_f, cap, first_dof+len(free), Tm, xyz, free, report)


def probe_weights(layout, points_xyz):
    """(P, k) host-node ids and weights for scalar interpolation at arbitrary points."""
    out = [_point_weights(layout, tuple(p)) for p in points_xyz]
    k = max(len(i) for i, _ in out)
    ids = np.zeros((len(out), k), dtype=np.int64); w = np.zeros((len(out), k))
    for r, (i, v) in enumerate(out): ids[r, :len(i)] = i; w[r, :len(v)] = v
    return ids, w


class SlabRun:
    """Global CD on device: (1+c) u+ = 2u - (1-c) u- + dt^2 M^-1 (f - K u), c = eta dt / 2.

    ``coupled`` is a ``couple_gpu_bodies`` system. The absorbing frame acts on host DOFs only
    (diagonal mass there); PZT patches must lie where eta = 0 so the dense patch mass inverse
    is exact. Records host-point displacements (top/bottom) and open-circuit body voltages
    V = g.u / C (sign convention of piezoelectric.py).
    """
    def __init__(self, coupled, eta_host, dt, *, actuator=None, receivers=(), probes=None, fixed=None):
        import cupy as cp
        self.cp = cp; self.sys = coupled; self.st = coupled.stiffness.storage; self.dt = dt
        n = len(coupled.mass_diagonal); nh = self.st.host_dofs
        eta = np.zeros(n); eta[:nh] = eta_host
        for p in coupled.body_patches:
            if np.any(eta[p.indices] != 0): raise ValueError('PZT patch overlaps the absorbing frame')
        self.c = cp.asarray(eta*dt/2); self.n = n
        self.keep = None
        if fixed is not None:
            k = np.ones(n); k[:nh][fixed] = 0.; self.keep = cp.asarray(k)   # symmetry-plane host DOFs
        self.act = None if actuator is None else (cp.asarray(actuator.indices), cp.asarray(actuator.coupling))
        self.rec = [(cp.asarray(r.indices), cp.asarray(r.coupling), r.total_capacitance_f) for r in receivers]
        self.probes = None
        if probes is not None:
            ids, w = probes; ns = nh//3
            self.probes = [(cp.asarray(ids+c*ns), cp.asarray(w)) for c in range(3)]
        self.update = cp.ElementwiseKernel('float64 u, float64 uo, float64 a, float64 c, float64 dt2',
                                           'float64 un', 'un = (2*u - (1-c)*uo + dt2*a)/(1+c)', 'slab_cd')

    def run(self, signal_v, steps, *, energy_every=0):
        cp = self.cp; n = self.n; dt2 = self.dt**2
        u = cp.zeros(n); uo = cp.zeros(n); r = cp.zeros(n)
        P = 0 if self.probes is None else self.probes[0][0].shape[0]
        disp = cp.zeros((steps, 3, P)); volt = cp.zeros((steps, len(self.rec))); energy = []
        sig = np.zeros(steps); sig[:min(steps, len(signal_v))] = signal_v[:steps]
        for k in range(steps):
            self.st._launch(u, r, 1.)          # r = K u
            r *= -1.
            if self.act is not None and sig[k] != 0.:
                ids, g = self.act; r[ids] -= g*sig[k]       # f = -g V
            self.sys.inverse_mass_inplace(r)
            un = self.update(u, uo, r, self.c, dt2)
            if self.keep is not None: un *= self.keep
            if energy_every and k % energy_every == 0:
                v = (un-u)/self.dt; Kun = cp.zeros(n); self.st._launch(un, Kun, 1.)
                energy.append(float(.5*self.sys.mass_quadratic(v)+.5*(u*Kun).sum()))
            uo, u = u, un
            if self.probes is not None:
                for c, (ids, w) in enumerate(self.probes): disp[k, c] = (u[ids]*w).sum(axis=1)
            for j, (ids, g, cap) in enumerate(self.rec): volt[k, j] = (g*u[ids]).sum()/cap
        cp.cuda.Device().synchronize()
        return SimpleNamespace(disp=cp.asnumpy(disp), volt=cp.asnumpy(volt), energy=np.array(energy),
                               u=u)
