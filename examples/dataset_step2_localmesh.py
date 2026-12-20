"""Locally refined round (axisymmetric) fillet mesh: the fillet's graded thickness layers only near the recess corner.

Base: the NOMINAL 2-layer tensor mesh (z edges 0, d, T) on the fillet's r edges (nominal outside the grading zone
[R - 2 h_R, R + 2 H], graded toward the corner inside it), with its node numbering unchanged. In the zone columns the
two coarse elements are replaced by the fillet level's fine layers (per half-thickness; an even count is made odd by
splitting the thickest layer of that half, which only adds resolution). One transition column on each side (the next
nominal column) closes the fine layers onto the coarse ones with a conforming recursive strip template per half:
m -> m - 2 per stage, the last quad on the coarse edge (m = 3: the classic 3:1 quad template). Every element is a Q5
GLL element (diagonal lumped mass); rectangles use ax.element_matrices, transition quads and fillet-mapped quads the
isoparametric kernel (dataset_step2_fillet.curved_element_matrices). Replaced base elements stay in the arrays as
inactive (so ax.locate / receiver_operator keep their tensor indices; receivers, fit annuli and sources lie outside the
zone); their interior GLL nodes become inert (mass 0 -> fixed). Healthy = undeformed nodes; defect = fillet-mapped nodes.
"""
import math

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from traxis import axisym_harmonic as ax

TOL = 1e-9


def _odd_layers(z):
    """Split the thickest layer until the count is odd."""
    z = list(z)
    while (len(z)-1) % 2 == 0:
        j = int(np.argmax(np.diff(z))); z.insert(j+1, (z[j]+z[j+1])/2)
    return np.array(z)


def local_edges(D, d, rho, level, T, trans_width=None, zone=None):
    from examples.dataset_step2_fillet import H, fillet_edges
    R, dd, re, ze, fit1, fit2, rs, ls = fillet_edges(D, d, rho, level, T)
    hR = R/math.ceil(R/H); lo_r, hi_r = R-2*hR, R+2*H
    if zone is not None:                            # (a, b): zone [R - a, R + b] snapped to the nearest existing r edges
        lo_r = 0. if np.isinf(zone[0]) else float(re[int(-zone[0])]) if zone[0] < 0 else float(re[np.argmin(abs(re-(R-zone[0])))]); hi_r = float(re[np.argmin(abs(re-(R+zone[1])))])
    if lo_r == 0.: raise ValueError('a zone starting at the axis is not supported (axis column needs GLJ nodes; locate() serves base elements only)')
    if trans_width is not None:                     # narrow transition sub-columns: extra r edges next to the zone
        re = np.unique(np.r_[re, [lo_r-trans_width] if lo_r > 0 else [], hi_r+trans_width])
    i_lo = int(np.flatnonzero(abs(re-lo_r) < 1e-12)[0]); i_hi = int(np.flatnonzero(abs(re-hi_r) < 1e-12)[0])
    z_lo = _odd_layers(ze[ze <= dd+1e-12]); z_hi = _odd_layers(ze[ze >= dd-1e-12])
    return dict(R=R, dd=dd, re=re, ze_nom=np.array([0., dd, T]), z_lo=z_lo, z_hi=z_hi, fit1=fit1, fit2=fit2, rs=rs, ls=ls,
                i_lo=i_lo, i_hi=i_hi, ze_fillet=ze)


def transition_quads(zf, r_fine, r_coarse, s_frac=None):
    """Quads (corner lists CCW in (r, z): v0 (xi,eta = -1,-1), v1 (1,-1), v2 (1,1), v3 (-1,1)) closing fine edges zf
    (m + 1 values, m odd) at r_fine onto one coarse edge zf[0]..zf[-1] at r_coarse (recursive strip template)."""
    m = len(zf)-1
    if m % 2 == 0: raise ValueError('transition needs an odd number of fine layers')
    K = (m-1)//2; s = [k/(K+1) for k in range(K+1)] if s_frac is None else [0.]+list(s_frac); E, F = (1., zf[0]), (1., zf[-1]); quads = []
    for k in range(1, K+1):
        a, b = s[k-1], s[k]
        quads.append([(a, zf[k-1]), E, (b, zf[k]), (a, zf[k])])                         # bottom end
        for j in range(k, m-k): quads.append([(a, zf[j]), (b, zf[j]), (b, zf[j+1]), (a, zf[j+1])])
        quads.append([(a, zf[m-k]), (b, zf[m-k]), F, (a, zf[m-k+1])])                   # top end
    if K == 0: quads.append([(0., zf[0]), E, F, (0., zf[1])])
    else: quads.append([(s[K], zf[K]), E, F, (s[K], zf[K+1])])
    out = []
    for qd in quads:
        pts = [(r_fine+(r_coarse-r_fine)*u, z) for u, z in qd]
        if r_coarse < r_fine: pts = [pts[1], pts[0], pts[3], pts[2]]                   # mirrored: keep CCW, xi along +r
        out.append(np.array(pts))
    return out


def quad_nodes(c, order=ax.ORDER):
    """GLL nodes (q*q, 2) of a straight-sided quad with corners c (4, 2); local index a = i_xi q + i_eta."""
    xg = ax.gll_rule(order)[0]; X, Y = np.meshgrid(xg, xg, indexing='ij'); X, Y = X.ravel(), Y.ravel()
    N = np.c_[(1-X)*(1-Y), (1+X)*(1-Y), (1+X)*(1+Y), (1-X)*(1+Y)]/4; return N@c


class LocalMesh(ax.AxiMesh):
    """AxiMesh with inactive base elements and appended general Q5 elements (see module docstring)."""

    def locate(self, r, z):
        e, v = ax.AxiMesh.locate(self, r, z)
        if not self.active[e]: raise ValueError(f'point (r={r:g}, z={z:g}) lies in the refined region; locate() only serves base elements')
        return e, v

    def assemble(self, defect):
        key = bool(defect)
        if key in self._cache: return self._cache[key]
        from examples.dataset_step2_fillet import curved_element_matrices
        use = self.active & (~self.recess_el if defect else True); n3 = 3*self.nodes; mass = np.zeros(self.nodes)
        rows, cols, v0, v1, v2 = [], [], [], [], []; cache = {}; qual = []; nb = self.n_base
        for e in np.flatnonzero(use):
            nd = self.elements[e]
            if defect and self.moved_el[e]:
                K00, K01, K11, W, qu = curved_element_matrices(self.points_def[nd], lam=self.lam, mu=self.mu, order=self.order); qual.append(qu)
            elif e < nb or self.rect[e] is not None:
                if e < nb:
                    i, k = self.el_ij[e]; r0, r1, z0, z1 = self.r_edges[i], self.r_edges[i+1], self.z_edges[k], self.z_edges[k+1]; axis = (i == 0)
                else: r0, r1, z0, z1 = self.rect[e]; axis = False
                ck = (round(r0, 15), round(r1, 15), round(z1-z0, 15), axis)
                if ck not in cache: cache[ck] = ax.element_matrices(r0, r1, z0, z1, axis=axis, lam=self.lam, mu=self.mu, order=self.order)
                K00, K01, K11, W = cache[ck]
            else:
                K00, K01, K11, W, qu = curved_element_matrices(self.points[nd], lam=self.lam, mu=self.mu, order=self.order); qual.append(qu)
            dof = (3*nd[:, None]+np.arange(3)[None, :]).ravel()
            rows.append(np.repeat(dof, len(dof)).astype(np.int32)); cols.append(np.tile(dof, len(dof)).astype(np.int32))
            v0.append(K00.ravel()); v1.append(K01.ravel()); v2.append(K11.ravel()); np.add.at(mass, nd, self.rho*W)
        r = np.concatenate(rows); c = np.concatenate(cols); out = []
        for v in (v0, v1, v2):
            M = sparse.coo_matrix((np.concatenate(v), (r, c)), shape=(n3, n3)).tocsr(); M.sum_duplicates(); out.append(M)
        self.info[f'min_jacobian_ratio_{"defect" if defect else "healthy"}'] = float(min(qual)) if qual else 1.
        self._cache[key] = (*out, mass); return self._cache[key]


def parse_kind(kind):
    """'local' -> defaults; 'local_z<a>_<b>_w<w>' (micrometres) -> zone (a, b) around R and transition width w."""
    out = {}
    for part in kind.split('_')[1:]:
        if part == 'zaxis': out['zone'] = (np.inf, None)
        elif part.startswith('zcol'): out['zone'] = (-float(part[4:]), None)      # zone starts at r edge index k (k >= 2)
        elif part.startswith('z'): out['zone'] = (float(part[1:])*1e-6, None)
        elif part.startswith('w'): out['trans_width'] = float(part[1:])*1e-6
        else: out['zone'] = (out['zone'][0], float(part)*1e-6)
    return out


def local_mesh(D, d, rho, level, T, material=None, *, trans_cols=1, s_frac=None, trans_width=None, zone=None):
    from examples.dataset_step2_fillet import LAYER, fillet_map
    g = local_edges(D, d, rho, level, T, trans_width, zone); R, dd, re = g['R'], g['dd'], g['re']
    m = ax.build(re, g['ze_nom'], recess=(R, dd), layer_start=g['ls'], layer_m=LAYER, material=material)
    nb = len(m.elements); i_lo, i_hi = g['i_lo'], g['i_hi']
    t = int(trans_cols); cols = np.arange(i_lo-t, i_hi+t)                              # zone columns + transition columns (t per side)
    active = ~np.isin(m.el_ij[:, 0], cols)
    quads, rect = [], []
    for i in range(i_lo, i_hi):                                                        # zone: fine rectangles
        for zf in (g['z_lo'], g['z_hi']):
            for k in range(len(zf)-1):
                r0, r1, z0, z1 = re[i], re[i+1], zf[k], zf[k+1]
                quads.append(np.array([(r0, z0), (r1, z0), (r1, z1), (r0, z1)])); rect.append((r0, r1, z0, z1))
    sides = ([(re[i_lo], re[i_lo-t])] if i_lo > 0 else [])+[(re[i_hi], re[i_hi+t])]   # no inner transition when the zone starts at the axis
    for r_fine, r_coarse in sides:                                                     # transitions
        for zf in (g['z_lo'], g['z_hi']):
            for qd in transition_quads(zf, r_fine, r_coarse, s_frac): quads.append(qd); rect.append(None)
    X = np.array([quad_nodes(qd, m.order) for qd in quads]); flat = X.reshape(-1, 2)
    tree = cKDTree(m.points); dist, idx = tree.query(flat, distance_upper_bound=TOL)
    new = ~np.isfinite(dist); keys = np.rint(flat[new]/TOL).astype(np.int64)
    uk, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    newpts = flat[new][first]; ids = idx.copy(); ids[new] = len(m.points)+inv.ravel()
    points = np.r_[m.points, newpts]
    if len(cKDTree(points).query_pairs(TOL/10)): raise ArithmeticError('near-duplicate nodes: local mesh not conforming')
    el_new = ids.reshape(len(quads), -1)
    cen = X.mean(axis=1); rec_new = (cen[:, 0] < R) & (cen[:, 1] < dd)
    ls = m.info['layer_start_m']; s = np.clip((newpts[:, 0]-ls)/LAYER, 0, 1)
    m.__class__ = LocalMesh
    m.points = points; m.elements = np.r_[m.elements, el_new]; m.el_ij = np.r_[m.el_ij, -np.ones((len(quads), 2), int)]
    m.recess_el = np.r_[m.recess_el, rec_new]; m.eta_node = np.r_[m.eta_node, m.info['eta_max']*s**3]
    m.active = np.r_[active, np.ones(len(quads), bool)]; m.rect = [None]*nb+rect; m.n_base = nb
    m.points_def = fillet_map(points, R, dd, rho); mv = np.linalg.norm(m.points_def-points, axis=1) > 0
    m.moved_el = mv[m.elements].any(axis=1) & ~m.recess_el & m.active
    if (m.moved_el & ~np.r_[np.zeros(nb, bool), np.ones(len(quads), bool)]).any(): raise ArithmeticError('fillet map reaches a base element')
    used = np.zeros(len(points), bool); used[m.elements[m.active].ravel()] = True
    m.info.update(kind='local', rho_m=rho, level=level, nodes=len(points), dofs_full=3*len(points), dofs_active=3*int(used.sum()),
                  z_layers=len(g['ze_nom'])-1, zone_z_layers=[len(g['z_lo'])-1, len(g['z_hi'])-1], zone_r_mm=[re[i_lo]*1e3, re[i_hi]*1e3],
                  refined_region_r_mm=[re[max(i_lo-t, 0)]*1e3, re[i_hi+t]*1e3], trans_cols=t, trans_width_m=trans_width, zone_offsets_m=zone, new_elements=len(quads), transition_elements=sum(x is None for x in rect),
                  moved_nodes=int(mv.sum()), max_shift_m=float(np.linalg.norm(m.points_def-points, axis=1).max()))
    return m


def unit_local(out_path=None):
    """Structural checks of every local mesh (3 shapes x 3 levels): rigid modes (n = 0 axial, n = 1 translation) of the
    healthy and defect operators; int r dA of the healthy section vs the plate and of the defect section vs
    plate - recess + fillet sliver (analytic); conformity: strain energy of linear fields (u_r = z, u_z = r, u_r = r,
    u_theta = z; n = 0, 1, 3) on the healthy local mesh vs the nominal mesh of the same domain (a gap or hanging node is
    O(1); distorted-element quadrature is << 1e-6)."""
    import json
    from scipy.integrate import quad
    from examples.dataset_step2_fillet import LEVELS, RHO_F, T_PLATE, sharp_mesh, RES, jdump
    res = {}
    for D, d in ((30, 1.5), (20, .75), (40, 2.)):
        nom = sharp_mesh(D, d, 1); Kn = nom.assemble(False)
        for lv in LEVELS:
            m = local_mesh(D, d, RHO_F, lv, T_PLATE); o = {}; P = m.points
            for df in (False, True):
                K00, K01, K11, mass = m.assemble(df); u0 = np.zeros(3*m.nodes); u0[2::3] = 1.
                u1 = np.zeros(3*m.nodes); u1[0::3] = 1.; u1[1::3] = -1.
                o[f'rigid_{"defect" if df else "healthy"}'] = max(abs(u0@K00@u0)/abs(K00).sum(), abs(u1@(K00+K01+K11)@u1)/abs(K00).sum())
            rmax = m.r_edges[-1]; R, dd = m.recess; cr = R-RHO_F
            sl = quad(lambda r: r*(RHO_F-math.sqrt(max(RHO_F**2-(r-cr)**2, 0.))), R-RHO_F, R, epsabs=0, epsrel=1e-13, limit=200)[0]
            plate = rmax**2/2*T_PLATE; o['int_r_dA_healthy_rel'] = abs(m.assemble(False)[3].sum()/m.rho-plate)/plate
            dsec = plate-R**2/2*dd+sl; o['int_r_dA_defect_rel'] = abs(m.assemble(True)[3].sum()/m.rho-dsec)/dsec
            Kl = m.assemble(False); e = {}
            for nm, f in (('u_r=z', lambda r, z: (z, 0*r, 0*r)), ('u_z=r', lambda r, z: (0*r, 0*r, r)), ('u_r=r', lambda r, z: (r, 0*r, 0*r)),
                          ('u_t=z', lambda r, z: (0*r, z, 0*r))):
                for n in (0, 1, 3):
                    vals = []
                    for mesh, K in ((m, Kl), (nom, Kn)):
                        u = np.zeros(3*mesh.nodes); u[0::3], u[1::3], u[2::3] = f(mesh.points[:, 0], mesh.points[:, 1])
                        vals.append(u@(K[0]+n*K[1]+n*n*K[2])@u)
                    e[f'{nm} n={n}'] = abs(vals[0]-vals[1])/abs(vals[1])
            o['linear_energy_vs_nominal_max_rel'] = max(e.values()); o['dofs_active'] = m.info['dofs_active']
            o['min_jacobian_ratio'] = m.info['min_jacobian_ratio_healthy']; res[f'{D:g}x{d:g}_L{lv}'] = o
            print(f'{D:g}x{d:g} L{lv}:', {k: (f'{v:.1e}' if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
    jdump(out_path or RES/'local_unit.json', res); return res


if __name__ == '__main__':
    unit_local()
