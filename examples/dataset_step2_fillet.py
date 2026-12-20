"""Rounded recess corner (fillet) for the round/table model, graded curved-Q5 mesh, and its convergence checks.
Protocol: docs/dataset-step2-fillet-protocol.md (committed before any run). Research code; nothing existing is modified;
the 3D solver is not touched.

python -m examples.dataset_step2_fillet unit                                   # step 0: element / mesh verification
python -m examples.dataset_step2_fillet run fillet|sharp D d level [W T [n0 n1]]   # orders 0..N_max (or n0..n1) at the 10 study frequencies
python -m examples.dataset_step2_fillet check1 D d                             # convergence (fillet levels 1-3)
python -m examples.dataset_step2_fillet check2 D d                             # rounded vs sharp (information)
python -m examples.dataset_step2_fillet cost level [W T]                       # one table order (n = 8), all 404 bins
python -m examples.dataset_step2_fillet project level                          # projected table / convergence-check times

Geometry (ASSUMPTION, protocol): fillet radius RHO_F = 0.25 mm at the inside corner where the recess wall (r = R) meets the
recess floor (z = d; the recess opens on the bottom face z = 0); the wall / bottom-surface edge stays sharp.

Mesh: the table mesh of examples.dataset_step2_tables.geometry (nominal H, layer at R + 80 mm, fit annuli unchanged) with
(i) graded r lines in [R - 2 h_R, R + 2 H] (two nominal elements each side of the wall): k = 2^(level-1) equal intervals
on [R - rho, R], geometric growth (ratio 2) from there outward; (ii) global graded z lines: k intervals on [d - rho, d],
growth (ratio 2) downward to 0 and from d upward to T; (iii) a smooth map that bends the material nodes within LB = 0.8 mm
of the corner onto the fillet (wall segment [d - rho, d] -> arc 0..45 deg, floor segment [R - rho, R] -> arc 45..90 deg,
blended into the material with w(t) = (1 - t)^3 (1 + 3 t)); the arc carries 2k elements (>= 2). Curved elements use the
isoparametric Q5 map of their GLL nodes. The healthy plate is solved on the undeformed grid (a flat plate), the defect
plate on the deformed grid with the recess elements removed; nodes outside the 0.8 mm corner zone coincide.
"""
import json
import math
import sys
import time

import numpy as np

from examples.dataset_step2_axisym import DOCS, OUT, T_PLATE, jdump
from examples.dataset_step2_fdtables import BINS, FDShape, LAB
from examples.dataset_step2_tables import H, LAYER, fit_nodes, geometry, sources
from traxis import axisym_fd as fd, axisym_harmonic as ax, axisym_waves as aw

RHO_F = .25e-3                  # fillet radius (ASSUMPTION)
REFINE_STEPS = 3                # iterative refinement steps with the same factorisation (fillet study solver)
BACKWARD_TOL = 1e-13           # acceptance of a solve that stays above RES_TOL after refinement and fallbacks (flagged)
REFINED = [0, 0]                # (total refinement steps, most steps for one solve) in this process (not added to fd.STATS: worker STATS snapshots)


def _pardiso_iparm_override():
    """Optimization study only (O2): TRAXIS_PARDISO_IPARM='1=3,23=1' sets those iparm entries on every new mtype-6 Pardiso
    object in this process (pool workers inherit the environment). Unset: no change."""
    import os
    spec = os.environ.get('TRAXIS_PARDISO_IPARM', '')
    if not spec: return
    from traxis import pardiso_mkl as pm
    if getattr(pm.Pardiso, '_iparm_override', None) == spec: return
    orig = getattr(pm.Pardiso, '_orig_init', pm.Pardiso.__init__); pm.Pardiso._orig_init = orig
    sets = [tuple(int(v) for v in kv.split('=')) for kv in spec.split(',')]
    def init(self, K, mtype=6):
        orig(self, K, mtype)
        if mtype == 6:
            for k, v in sets: self.iparm[k] = v
    pm.Pardiso.__init__ = init; pm.Pardiso._iparm_override = spec


_pardiso_iparm_override()
for _k in ('t_factor', 't_solve', 't_refine_solve', 't_residual', 'pardiso_internal_refine'): fd.STATS.setdefault(_k, 0.)   # timing only


def solve_refined(system, omegas, dt, load_full, gather, *, check_residual=True, solver=None, residual_vector=None):
    """traxis.axisym_fd.solve (PARDISO path) plus up to REFINE_STEPS steps of iterative refinement with the same
    factorisation before the existing fallbacks; RES_TOL unchanged. Installed (fd.solve = solve_refined) only in processes
    that import this module (the fillet study's main process and its pool workers)."""
    from traxis import pardiso_mkl as pm
    if (solver or fd.SOLVER) != 'pardiso': return _solve_orig(system, omegas, dt, load_full, gather, check_residual=check_residual, solver=solver)
    f = system.reduce_load(load_full).astype(complex); g = np.asarray(gather); red = system.red[g]; coef = system.coef[g]
    use = red >= 0; out = np.zeros((len(omegas), len(g))+f.shape[1:], complex); res = 0.; nf = max(np.linalg.norm(f), 1e-300)
    if residual_vector is None:
        def residual_vector(K, d, x, f):
            r = fd.kx(K, x); r += d[:, None]*x if x.ndim == 2 else d*x    # O2b: f - (K x + d x), same operation order,
            return np.subtract(f, r, out=r)                                  # real-split product and in place (bit-identical)
    P = getattr(system, '_pardiso', None)
    if P is None: P = pm.Pardiso(system.K); system._pardiso = P
    S = fd.STATS; pc = time.perf_counter
    for i, w in enumerate(omegas):
        t = pc(); d = fd.shift(system, w, dt); P.factor(d); S['t_factor'] += pc()-t
        t = pc(); x = P.solve(f); S['t_solve'] += pc()-t; S['pardiso_internal_refine'] += P.refinement_steps
        t = pc(); residual = residual_vector(system.K, d, x, f); r = float(np.linalg.norm(residual)/nf); steps = 0; S['t_residual'] += pc()-t
        while r > .1*fd.RES_TOL and steps < REFINE_STEPS:
            t = pc(); x = x+P.solve(residual); S['t_refine_solve'] += pc()-t
            t = pc(); residual = residual_vector(system.K, d, x, f); r = float(np.linalg.norm(residual)/nf); steps += 1; S['t_residual'] += pc()-t
        REFINED[0] += steps; REFINED[1] = max(REFINED[1], steps)
        eta = None
        if r > fd.RES_TOL:          # rounding floor? normwise backward error after refinement (study only; RES_TOL unchanged)
            if not hasattr(system, '_anorm'): system._anorm = float(abs(system.K).sum(axis=1).max())
            eta = float(np.linalg.norm(residual)/((system._anorm+float(abs(d).max()))*np.linalg.norm(x)+nf))
            if eta <= BACKWARD_TOL:
                print(f'FLAG n={system.n} defect={system.defect} f={w.real/2/np.pi:.1f} Hz residual {r:.2e} backward error {eta:.2e} (after refinement)', flush=True)
                res = max(res, r); out[i][use] = (coef[use]*x[red[use]].T).T; continue
        if r > fd.RES_TOL:
            Q = pm.Pardiso(system.K, mtype=13); Q.factor(d); x = Q.solve(f); Q.release(); r = fd._residual(system, d, x, f, nf); fd.STATS['pardiso_mtype13'] += 1
        if r > fd.RES_TOL:
            x, r = fd._superlu(system, w, dt, f, nf); fd.STATS['superlu_fallback'] += 1
        if r > fd.RES_TOL:          # rounding floor: accept on the normwise backward error, flagged (study only; RES_TOL unchanged)
            if not hasattr(system, '_anorm'): system._anorm = float(abs(system.K).sum(axis=1).max())
            dx = d[:, None]*x if x.ndim == 2 else d*x; an = system._anorm+float(abs(d).max())
            eta = float(np.linalg.norm(fd.kx(system.K, x)+dx-f)/(an*np.linalg.norm(x)+nf))
            if eta > BACKWARD_TOL: raise ArithmeticError(f'residual {r:.1e}, backward error {eta:.1e} at omega {w}')
            print(f'FLAG n={system.n} defect={system.defect} f={w.real/2/np.pi:.1f} Hz residual {r:.2e} backward error {eta:.2e}', flush=True)
        res = max(res, r); out[i][use] = (coef[use]*x[red[use]].T).T
    return out, res


_solve_orig = fd.solve; fd.solve = solve_refined

LB = .8e-3                      # blending length of the fillet map
RATIO = 2.                      # geometric growth of the graded layers
LEVELS = (1, 2, 3)              # k = 1, 2, 4 elements per half arc
FREQ_K = (45, 90, 135, 180, 225, 270, 315, 360, 405, 422)
FREQS_C = np.array(FREQ_K)/900e-6           # 50, 100, ..., 450, 468.9 kHz (on the 900 us table grid)
DT_FIX = 4.793342380662675e-09               # one CD time step for every mesh of the study (the check (b) dt)
B_ORDERS = 21                               # check (b) receivers: orders 0..20 (scattered rule of check (b))
LIMIT = 3e-3; JUDGE = 1e-3
FDIR = OUT/'fillet'; RES = DOCS/'fillet'


def n_max(D):
    """Orders 0..N_max: N_D + 2 with N_D = ceil(25 D / 30) (pilot decay at 468.9 kHz)."""
    return int(math.ceil(25*D/30))+2


# -------------------------------------------------------------------------------------------------- edges
def grow(L, s, ratio=RATIO, hmax=H):
    """Interval sizes filling L from the fine end: s, ratio s, ... (capped at hmax); a remainder < half the last interval
    is merged into it."""
    sizes, tot, h = [], 0., s
    while tot+h < L-1e-12:
        sizes.append(h); tot += h; h = min(h*ratio, hmax)
    rem = L-tot
    if sizes and rem < .5*sizes[-1]: sizes[-1] += rem
    else: sizes.append(rem)
    return np.array(sizes)


def fillet_edges(D, d, rho, level, T=T_PLATE):
    R, dd, re0, ze0, fit1, fit2, rs, ls, hp = geometry(D, d, False, T); k = 2**(level-1); s = rho/k
    hR = R/math.ceil(R/H-1e-9); rL, rR = R-2*hR, R+2*H
    if min(abs(re0-rL)) > 1e-12 or min(abs(re0-rR)) > 1e-12: raise RuntimeError('grading zone not on nominal edges')
    left = rL+np.r_[0., np.cumsum(grow(R-rho-rL, s*RATIO)[::-1])]                 # fine end at R - rho
    mid = R-rho+s*np.arange(k+1); right = R+np.r_[0., np.cumsum(grow(rR-R, s))]
    re = np.unique(np.round(np.r_[re0[re0 < rL-1e-12], left, mid, right, re0[re0 > rR+1e-12]], 12))
    zb = (dd-rho)-np.r_[0., np.cumsum(grow(dd-rho, s*RATIO))]                         # below d - rho, fine end at the top
    ze = np.unique(np.round(np.r_[zb, dd-rho+s*np.arange(k+1), dd+np.r_[0., np.cumsum(grow(T-dd, s))]], 12))
    ze[0], ze[-1] = 0., T
    return R, dd, re, ze, fit1, fit2, rs, R+.08


def sharp_edges(D, d, level, T=T_PLATE):
    """Sharp corner, uniform refinement: level 1 = nominal table mesh, 2 = the C2 refined mesh, 3 = H/4 and 8 layers."""
    R, dd, re0, ze0, fit1, fit2, rs, ls, hp0 = geometry(D, d, False, T); m = 2**(level-1); hp = H/m
    re = np.r_[ax.segment_edges([0., R]+fit1+fit2+[R+.06, R+.08], hp), ax.segment_edges([R+.08, R+.08+LAYER], H)[1:]]
    ze = np.r_[np.linspace(0., dd, m+1), np.linspace(dd, T, m+1)[1:]]
    if level <= 2:
        g = geometry(D, d, level == 2, T)
        if not (np.allclose(g[2], re, rtol=0, atol=1e-15) and np.allclose(g[3], ze, rtol=0, atol=1e-15)): raise RuntimeError('sharp level != table geometry')
    return R, dd, re, ze, fit1, fit2, rs, R+.08, hp


# -------------------------------------------------------------------------------------------------- curved elements
def curved_element_matrices(X, *, lam, mu, order=ax.ORDER):
    """(K00, K01, K11, mass weights) of one non-axis element with GLL node coordinates X (q*q, 2), local index
    a = i_r q + i_z (i_r along xi); isoparametric Q5 map, GLL quadrature. Same convention as ax.element_matrices."""
    q = order+1; xg, wg, D = ax.gll_rule(order); Iq = np.eye(q); Dxi, Deta = np.kron(D, Iq), np.kron(Iq, D)
    r, z = X[:, 0], X[:, 1]; r_xi, r_eta, z_xi, z_eta = Dxi@r, Deta@r, Dxi@z, Deta@z; J = r_xi*z_eta-r_eta*z_xi
    if (J <= 0).any() or (r <= 0).any(): raise ValueError('non-positive Jacobian or radius in a curved element')
    dr = (z_eta/J)[:, None]*Dxi+(-z_xi/J)[:, None]*Deta; dz = (-r_eta/J)[:, None]*Dxi+(r_xi/J)[:, None]*Deta
    ov = np.diag(1/r); W = np.kron(wg, wg)*J*r
    nl = q*q; B0 = np.zeros((nl, 6, 3*nl)); B1 = np.zeros((nl, 6, 3*nl)); R_, T_, Z_ = slice(0, None, 3), slice(1, None, 3), slice(2, None, 3)
    B0[:, 0, R_] = dr; B0[:, 1, R_] = ov; B0[:, 2, Z_] = dz; B0[:, 3, R_] = dz; B0[:, 3, Z_] = dr; B0[:, 4, T_] = dr-ov; B0[:, 5, T_] = dz
    B1[:, 1, T_] = ov; B1[:, 4, R_] = -ov; B1[:, 5, Z_] = -ov
    C = ax._cmat(lam, mu); CB0 = np.einsum('st,ptb->psb', C, B0)*W[:, None, None]; CB1 = np.einsum('st,ptb->psb', C, B1)*W[:, None, None]
    F0, F1 = B0.reshape(-1, 3*nl), B1.reshape(-1, 3*nl); G0, G1 = CB0.reshape(-1, 3*nl), CB1.reshape(-1, 3*nl)
    K00 = F0.T@G0; K11 = F1.T@G1; Xm = F0.T@G1; K01 = Xm+Xm.T
    return K00, K01, K11, W, float(J.min()/J.max())


def fillet_map(P, R, dd, rho, lb=LB):
    """Deformed positions of the material nodes (a = r - R >= 0 or b = z - d >= 0); void-only nodes unchanged."""
    a, b = P[:, 0]-R, P[:, 1]-dd; c = np.array([R-rho, dd-rho]); out = P.copy(); tol = 1e-13
    w = lambda t: np.where(t < 1, (1-np.minimum(t, 1))**3*(1+3*np.minimum(t, 1)), 0.)
    arc = lambda phi: c[None, :]+rho*np.c_[np.cos(phi), np.sin(phi)]
    q1 = (a >= -tol) & (b >= -tol); q4 = (a >= -tol) & (b < -tol) & (b >= -rho-tol); q2 = (a < -tol) & (b >= -tol) & (a >= -rho-tol)
    if q1.any():
        dC = arc(np.array([math.pi/4]))[0]-np.array([R, dd]); out[q1] += dC[None, :]*w(np.hypot(np.maximum(a[q1], 0), np.maximum(b[q1], 0))/lb)[:, None]
    if q4.any():
        bb = np.clip(b[q4], -rho, 0.); dl = arc(math.pi/4*(1+bb/rho))-np.c_[np.full_like(bb, R), dd+bb]; out[q4] += dl*w(np.maximum(a[q4], 0)/lb)[:, None]
    if q2.any():
        aa = np.clip(a[q2], -rho, 0.); dl = arc(math.pi/4*(1-aa/rho))-np.c_[R+aa, np.full_like(aa, dd)]; out[q2] += dl*w(np.maximum(b[q2], 0)/lb)[:, None]
    return out


class FilletMesh(ax.AxiMesh):
    """AxiMesh whose DEFECT operator uses the deformed (filleted) node positions; healthy = undeformed grid."""

    def assemble(self, defect):
        if not defect: return super().assemble(False)
        if True in self._cache: return self._cache[True]
        from scipy import sparse
        q = self.order+1; keep = ~self.recess_el; n3 = 3*self.nodes; mass = np.zeros(self.nodes); rows, cols, v0, v1, v2 = [], [], [], [], []
        re, ze = self.r_edges, self.z_edges; cache = {}; qual = []
        for e in np.flatnonzero(keep):
            nd = self.elements[e]
            if self.moved_el[e]:
                K00, K01, K11, W, qu = curved_element_matrices(self.points_def[nd], lam=self.lam, mu=self.mu, order=self.order); qual.append(qu)
            else:
                i, k = self.el_ij[e]; ck = (i, round(ze[k+1]-ze[k], 15))
                if ck not in cache:
                    cache[ck] = ax.element_matrices(re[i], re[i+1], ze[k], ze[k+1], axis=(i == 0 and re[0] == 0.), lam=self.lam, mu=self.mu, order=self.order)
                K00, K01, K11, W = cache[ck]
            dof = (3*nd[:, None]+np.arange(3)[None, :]).ravel()
            rows.append(np.repeat(dof, len(dof)).astype(np.int32)); cols.append(np.tile(dof, len(dof)).astype(np.int32))
            v0.append(K00.ravel()); v1.append(K01.ravel()); v2.append(K11.ravel()); np.add.at(mass, nd, self.rho*W)
        r = np.concatenate(rows); c = np.concatenate(cols); out = []
        for v in (v0, v1, v2):
            M = sparse.coo_matrix((np.concatenate(v), (r, c)), shape=(n3, n3)).tocsr(); M.sum_duplicates(); out.append(M)
        self.info['curved_elements'] = len(qual); self.info['min_jacobian_ratio'] = float(min(qual)) if qual else 1.
        self._cache[True] = (*out, mass); return self._cache[True]


def fillet_mesh(D, d, rho=RHO_F, level=1, T=T_PLATE, material=None):
    R, dd, re, ze, fit1, fit2, rs, ls = fillet_edges(D, d, rho, level, T)
    m = ax.build(re, ze, recess=(R, dd), layer_start=ls, layer_m=LAYER, material=material); m.__class__ = FilletMesh
    m.points_def = fillet_map(m.points, R, dd, rho); mv = np.linalg.norm(m.points_def-m.points, axis=1) > 0
    m.moved_el = mv[m.elements].any(axis=1) & ~m.recess_el
    m.info.update(kind='fillet', rho_m=rho, level=level, k_per_half_arc=2**(level-1), arc_elements=2**level, blend_m=LB,
                  z_layers=len(ze)-1, r_elements=len(re)-1, min_dr_m=float(np.diff(re).min()), min_dz_m=float(np.diff(ze).min()),
                  max_dz_m=float(np.diff(ze).max()), moved_nodes=int(mv.sum()), max_shift_m=float(np.linalg.norm(m.points_def-m.points, axis=1).max()))
    return m


def sharp_mesh(D, d, level=1, T=T_PLATE, material=None):
    R, dd, re, ze, *_ , ls, hp = sharp_edges(D, d, level, T)
    m = ax.build(re, ze, recess=(R, dd), layer_start=ls, layer_m=LAYER, material=material); m.info.update(kind='sharp', level=level, z_layers=len(ze)-1); return m


def study_mesh(kind, D, d, level, rho=RHO_F, T=T_PLATE):
    if kind == 'graded':            # diagnostic: the fillet's graded grid with a SHARP recess (map off)
        m = fillet_mesh(D, d, rho, level, T); m.points_def = m.points.copy(); m.moved_el[:] = False; m.info.update(kind='graded', moved_nodes=0, max_shift_m=0.); return m
    if kind.startswith('local'):    # fillet layers only near the corner (examples.dataset_step2_localmesh); variants local_z<a>_<b>_w<w> (um)
        from examples.dataset_step2_localmesh import local_mesh, parse_kind
        return local_mesh(D, d, rho, level, T, **parse_kind(kind))
    return fillet_mesh(D, d, rho, level, T) if kind == 'fillet' else sharp_mesh(D, d, level, T)


# -------------------------------------------------------------------------------------------------- study shape
def tag(kind, D, d, level, rho=RHO_F):
    return f'{kind}_D{D:g}_d{d:g}_L{level}'+(f'_rho{rho*1e3:g}' if (kind in ('fillet', 'graded') or kind.startswith('local')) and rho != RHO_F else '')


def clamp_radii(D, d, orders, T=T_PLATE):
    """Clamp radius per order from the NOMINAL sharp table mesh at DT_FIX (applied as the same physical radius to every
    mesh of the study; amendment 3 rule, safety 1.0). Cached."""
    path = FDIR/f'clamp_D{D:g}_d{d:g}.json'; FDIR.mkdir(parents=True, exist_ok=True)
    cl = {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else {}
    miss = [n for n in orders if n not in cl]
    if miss:
        m = sharp_mesh(D, d, 1, T)
        for n in miss: cl[n] = ax.clamp_radius(m, n, DT_FIX, safety=1.0) if n >= 2 else 0.
        jdump(path, {str(k): v for k, v in sorted(cl.items())})
    return cl


class StudyShape(FDShape):
    """Table split (FDShape.split_fd) + check (b) receivers on a fillet / sharp study mesh at the study frequencies."""

    def __init__(self, kind, D, d, level, pool=None, freqs=FREQS_C, rho=RHO_F, T=T_PLATE, label='',
                 *, mesh=None, load_weights=None):
        from examples.dataset_step2b_accuracy import base_meta, point_loads, receivers
        self.kind, self.D, self.d, self.level, self.rho, self.T = kind, D, d, level, rho, T
        self.mesh = study_mesh(kind, D, d, level, rho, T) if mesh is None else mesh
        if kind in ('fillet', 'graded') or kind.startswith('local'): self.R, self.dd, _, _, self.fit1, self.fit2, self.rs, _ = fillet_edges(D, d, rho, level, T); self.hp = H
        else: self.R, self.dd, _, _, self.fit1, self.fit2, self.rs, _, self.hp = sharp_edges(D, d, level, T)
        self.ze = self.mesh.z_edges; n1, n2 = fit_nodes(self.mesh, self.fit1), fit_nodes(self.mesh, self.fit2); self.nz = len(n1[0])
        weights = None if load_weights is None else load_weights(self.mesh)
        self.nodes = np.concatenate(n1+n2); self.n1 = len(self.fit1)*self.nz; self.F = sources(self.mesh, self.rs, T, weights=weights)
        self.cells = {k: aw.cell(5, self.hp, self.ze, self.mesh.lam, self.mesh.mu, self.mesh.rho, k) for k in ('lamb', 'sh')}
        self.freqs = np.asarray(freqs, float); self.nb = len(self.freqs); self._mf = {}; self.dt = DT_FIX; self.pool = pool
        _, _, probes = base_meta(); self.rnames, self.rz, self.th = receivers(probes); self.rnodes, self.Wr = ax.receiver_operator(self.mesh, self.rz)
        self.Pm, self.Fm = point_loads(); self.spec = ('examples.dataset_step2_fillet:study_mesh', (kind, D, d, level, rho, T))
        self.gfit = np.array([3*j+c for j in self.nodes for c in range(3)]); self.grec = np.array([3*j+c for j in self.rnodes for c in range(3)])
        self.gather = np.r_[self.gfit, self.grec]; self.tag = tag(kind, D, d, level, rho)+label; self.fdir = FDIR/self.tag; self.fdir.mkdir(parents=True, exist_ok=True)

    def load(self, n):
        from examples.dataset_step2b_accuracy import axi_load
        Fb = axi_load(self.mesh, n, self.Pm, self.Fm) if n < B_ORDERS else np.zeros(3*self.mesh.nodes)
        return np.c_[self.F, Fb]

    def run_order(self, n, clamp_r):
        path = self.fdir/f'n{n}.npz'
        if path.exists(): return np.load(path)
        tick = time.perf_counter(); om = 2*np.pi*self.freqs; Fall = self.load(n)
        res2 = self.pool.map_jobs([(self.spec, n, which == 'defect', clamp_r, self.dt, om, Fall, self.gather) for which in ('healthy', 'defect')])
        X, meta, rec = {}, {}, {}; nf = len(self.gfit)
        for which, (x_, m_) in zip(('healthy', 'defect'), res2):
            X[which] = x_[:, :nf, :6]; meta[which] = m_
            U = np.einsum('qj,mjc->mqc', self.Wr, x_[:, nf:, 6].reshape(len(om), len(self.rnodes), 3))
            rec[which] = np.stack([np.stack(ax.cartesian(U[:, q, 0], U[:, q, 1], U[:, q, 2], self.th[q], n), axis=-1) for q in range(len(self.rnames))], axis=1)
        sp = self.split_fd(n, X, self.dt); allm = meta['healthy']+meta['defect']
        st = dict(wall_s=time.perf_counter()-tick, cpu_s=sum(m['wall_s'] for m in allm), max_residual=max(m['residual'] for m in allm),
                  peak_worker_rss=max(m['rss'] for m in allm), workers=self.pool.workers, threads=self.pool.threads)
        fd.atomic_savez(path, **sp, rec_h=rec['healthy'], rec_d=rec['defect'], clamp_r=clamp_r, dt=self.dt, stats=json.dumps(st))
        print(f'  {self.tag} n={n}: {st["wall_s"]:.0f} s wall, residual {st["max_residual"]:.1e}, worker RSS {st["peak_worker_rss"]/1e9:.2f} GB, '
              f'max|T1| {np.nanmax(abs(sp["T1"])):.3e}', flush=True)
        return np.load(path)


def run(kind, D, d, level, argv, orders=None, rho=RHO_F):
    W, T_ = (int(argv[0]), int(argv[1])) if len(argv) > 1 else (4, 3)
    pool = fd.Pool(W, 'pardiso', T_); sh = StudyShape(kind, D, d, level, pool, rho=rho); ords = list(range(n_max(D)+1)) if orders is None else orders
    print(f'{sh.tag}: {sh.mesh.info["dofs_full"]:,} DOFs, {sh.mesh.info["z_layers"]} z layers, orders {ords[0]}..{ords[-1]}, {len(sh.freqs)} frequencies', flush=True)
    cl = clamp_radii(D, d, ords); t0 = time.perf_counter()
    try:
        for n in ords: sh.run_order(n, cl[n])
    finally:
        pool.close()
    info = dict(sh.mesh.info, tag=sh.tag, run_s=time.perf_counter()-t0, swap_peak=fd.Pool.peak_swap)
    p = sh.fdir/'mesh.json'; old = json.loads(p.read_text()) if p.exists() else {}; info['run_s_total'] = old.get('run_s_total', 0)+info['run_s']; jdump(p, info)


# -------------------------------------------------------------------------------------------------- analysis
def mode_conv(kind, D, d, level, rho=RHO_F, T=T_PLATE):
    """Unit factors c (nf, 5) taking each level's modes to ONE mesh-independent convention: in-plane displacement at the
    top surface (z = T) real positive. aw.ModeSet phases a mode by its largest |in-plane| node; for A0 the top and bottom
    surface values are a near-tie, so different thickness meshes can pick opposite signs (a convention flip, not physics).
    T in the top-surface convention: T'_ij = c_i T_ij / c_j. Cached in FDIR."""
    path = FDIR/f'conv_{tag(kind, D, d, level, rho)}.npy'
    if path.exists(): return np.load(path)
    m = study_mesh(kind, D, d, level, rho, T); hp = H if (kind in ('fillet', 'graded') or kind.startswith('local')) else sharp_edges(D, d, level, T)[8]
    cells = {k: aw.cell(5, hp, m.z_edges, m.lam, m.mu, m.rho, k) for k in ('lamb', 'sh')}; c = np.full((len(FREQS_C), 5), np.nan+0j)
    for i, f in enumerate(FREQS_C):
        ms = aw.ModeSet(cells, hp, float(f), DT_FIX)
        for j, lab in enumerate(ms.labels):
            if lab in LAB:
                u = ms.prof[j][-1, 0 if ms.kind[j] == 'lamb' else 1]; c[i, LAB.index(lab)] = u/abs(u)
    np.save(path, c); return c


def collect(kind, D, d, level, rho=RHO_F, conv=True):
    """T1 (orders, nf, 5, 5) and the check (b) scattered receiver field (nf, 4, 3) summed over orders 0..20.
    conv=True: T1 in the top-surface mode convention (mode_conv); conv=False: as stored (aw.ModeSet convention)."""
    fdir = FDIR/tag(kind, D, d, level, rho); N = n_max(D); T1 = []; S = 0.
    for n in range(N+1):
        z = np.load(fdir/f'n{n}.npz'); T1.append(z['T1'][:len(FREQS_C)])
        if n < B_ORDERS: S = S+(z['rec_d']-z['rec_h'])
    T1 = np.array(T1)
    if conv:
        c = np.where(np.isfinite(c := mode_conv(kind, D, d, level, rho)), c, 1.); T1 = T1*c[None, :, :, None]/c[None, :, None, :]
    return T1, S


def judged(Eref, axis_f):
    """Mask of entries >= JUDGE x the largest |entry| at the same frequency (NaN = non-propagating: excluded)."""
    A = np.abs(Eref); A = np.where(np.isfinite(A), A, 0.); mx = np.moveaxis(A, axis_f, 0).reshape(A.shape[axis_f], -1).max(axis=1)
    sh = [1]*A.ndim; sh[axis_f] = -1; return A >= JUDGE*mx.reshape(sh)


def richardson(L1, L2, L3, mask):
    """Measured rate (median of log2 |L1-L2| / |L2-L3| over judged entries) and per-level extrapolated relative errors."""
    d12, d23 = np.abs(L1-L2)[mask], np.abs(L2-L3)[mask]; ok = (d23 > 0) & (d12 > 0); b = np.log2(d12[ok]/d23[ok])
    beta = float(np.median(b)) if len(b) else float('nan'); q = 2**beta-1 if np.isfinite(beta) and beta > 0 else np.nan
    Linf = L3+(L3-L2)/q; ref = np.abs(Linf); err = {f'L{i}': np.abs(L-Linf)/np.where(ref > 0, ref, np.inf) for i, L in ((1, L1), (2, L2), (3, L3))}
    pct = lambda p: float(np.percentile(b, p)) if len(b) else float('nan')
    return dict(beta_median=beta, beta_p10=pct(10), beta_p90=pct(90), n_entries=int(mask.sum()), n_rate=int(len(b))), Linf, err


def _per_freq(err, mask, axis_f):
    out = []
    for i in range(err.shape[axis_f]):
        e = np.take(err, i, axis=axis_f); m = np.take(mask, i, axis=axis_f); out.append(float(e[m].max()) if m.any() else None)
    return out


def check1(D, d, kind='fillet'):
    T = [collect(kind, D, d, lv) for lv in LEVELS]; out = dict(shape=f'{D:g} x {d:g}', kind=kind, rho_m=RHO_F, limit=LIMIT, judge=JUDGE,
                                                                 freqs_hz=FREQS_C.tolist(), orders=n_max(D))
    for part, idx, axis_f in (('a_far_field', 0, 1), ('b_receivers', 1, 0)):
        L = [t[idx] for t in T]; mask = judged(L[2], axis_f); rate, Linf, err = richardson(*L, mask)
        tail = None
        if part == 'a_far_field':
            A = np.where(np.isfinite(np.abs(L[2])), np.abs(L[2]), 0.); mxf = A.max(axis=(0, 2, 3)); tail = float((A[-1].max(axis=(1, 2))/mxf).max())
        out[part] = dict(rate, worst={k: float(v[mask].max()) for k, v in err.items()}, per_freq={k: _per_freq(v, mask, axis_f) for k, v in err.items()},
                         last_order_max_rel=tail, passed_L3=bool(err['L3'][mask].max() <= LIMIT),
                         beta_ok=bool(np.isfinite(rate['beta_median']) and rate['beta_median'] >= .5))
        np.savez(FDIR/f'{kind}_D{D:g}_d{d:g}_{part}_Linf.npz', Linf=Linf, mask=mask)
    passing = [lv for lv in LEVELS if all(out[p]['worst'][f'L{lv}'] <= LIMIT for p in ('a_far_field', 'b_receivers'))]
    out['table_level'] = passing[0] if passing else None
    out['passed'] = all(out[p]['passed_L3'] and out[p]['beta_ok'] for p in ('a_far_field', 'b_receivers'))
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/f'check1_{kind}_D{D:g}_d{d:g}.json', out)
    for p in ('a_far_field', 'b_receivers'):
        o = out[p]; print(f'{kind} {D:g} x {d:g} {p}: beta {o["beta_median"]:.2f} (p10 {o["beta_p10"]:.2f}, p90 {o["beta_p90"]:.2f}, {o["n_entries"]} entries); '
                          f'extrapolated error L1 {100*o["worst"]["L1"]:.4f} %, L2 {100*o["worst"]["L2"]:.4f} %, L3 {100*o["worst"]["L3"]:.4f} %', flush=True)
    print(f'CHECK 1 {D:g} x {d:g}: {"PASS" if out["passed"] else "FAIL"}; table level {out["table_level"]}', flush=True); return out


def check2(D, d):
    """Rounded vs sharp, information: converged fillet vs converged sharp far-field coefficients; the sharp corner's own error
    at the nominal mesh (sharp level 1) and at the C2 refined mesh (level 2)."""
    s = check1(D, d, 'sharp'); f = json.loads((RES/f'check1_fillet_D{D:g}_d{d:g}.json').read_text())
    zf, zs = np.load(FDIR/f'fillet_D{D:g}_d{d:g}_a_far_field_Linf.npz'), np.load(FDIR/f'sharp_D{D:g}_d{d:g}_a_far_field_Linf.npz')
    mask = zs['mask'] & zf['mask']; ref = np.abs(zs['Linf']); diff = np.abs(zf['Linf']-zs['Linf'])/np.where(ref > 0, ref, np.inf)
    T1n = collect('fillet', D, d, 1)[0]                                           # fillet level 1 vs sharp converged
    out = dict(shape=f'{D:g} x {d:g}', sharp_rate=s['a_far_field']['beta_median'], sharp_error_nominal=s['a_far_field']['worst']['L1'],
               sharp_error_C2_refined=s['a_far_field']['worst']['L2'], sharp_error_L3=s['a_far_field']['worst']['L3'],
               sharp_error_nominal_per_freq=s['a_far_field']['per_freq']['L1'],
               rounded_vs_sharp_converged_worst=float(diff[mask].max()), rounded_vs_sharp_converged_median=float(np.median(diff[mask])),
               rounded_vs_sharp_per_freq=_per_freq(diff, mask, 1), fillet_rate=f['a_far_field']['beta_median'],
               sharp_receivers_error_nominal=s['b_receivers']['worst']['L1'], sharp_receivers_rate=s['b_receivers']['beta_median'])
    zfb, zsb = np.load(FDIR/f'fillet_D{D:g}_d{d:g}_b_receivers_Linf.npz'), np.load(FDIR/f'sharp_D{D:g}_d{d:g}_b_receivers_Linf.npz')
    mb = zfb['mask'] & zsb['mask']; rb = np.abs(zsb['Linf']); db = np.abs(zfb['Linf']-zsb['Linf'])/np.where(rb > 0, rb, np.inf)
    out['rounded_vs_sharp_receivers_worst'] = float(db[mb].max()); out['note'] = 'information only (no pass/fail)'
    jdump(RES/f'check2_D{D:g}_d{d:g}.json', out)
    print(f'CHECK 2 {D:g} x {d:g} (information): sharp rate {out["sharp_rate"]:.2f}; sharp error at the nominal mesh {100*out["sharp_error_nominal"]:.3f} %, '
          f'C2 refined {100*out["sharp_error_C2_refined"]:.3f} %; rounded vs sharp (converged) worst {100*out["rounded_vs_sharp_converged_worst"]:.3f} %, '
          f'median {100*out["rounded_vs_sharp_converged_median"]:.3f} %', flush=True)
    return out



def check2_detail(D=30, d=1.5):
    """Information beyond check2 (diagnostic runs: graded = fillet grid with a sharp recess, levels 1-2; fillet rho = 0.125 mm
    level 1): error distributions by entry size, per-frequency errors, positions of every model along the sharp
    convergence direction (S3 - S2), a 5-level sharp fit, and the scaling of the rounding effect with rho."""
    from scipy.optimize import curve_fit
    out = dict(shape=f'{D:g} x {d:g}', note='information only (no pass/fail); graded/rho0.125 runs are diagnostics added after check 2')
    for part, key, ax_ in ((0, 'a_far_field', 1), (1, 'b_receivers', 0)):
        S = [collect('sharp', D, d, l)[part] for l in LEVELS]; F = [collect('fillet', D, d, l)[part] for l in LEVELS]
        G = [collect('graded', D, d, l)[part] for l in (1, 2)]; F125 = collect('fillet', D, d, 1, rho=.125e-3)[part]
        m = judged(S[2], ax_) & judged(F[2], ax_)
        rich = lambda a, b, c: (lambda be: (c+(c-b)/(2**be-1), float(be)))(np.nanmedian(np.log2(np.abs(a-b)[m]/np.abs(b-c)[m])))
        Sinf, bs = rich(*S); Finf, bf = rich(*F)
        A = np.abs(Sinf); fmax = np.moveaxis(np.where(m, A, 0), ax_, 0).reshape(len(FREQS_C), -1).max(1)
        fm = np.expand_dims(fmax, [i for i in range(A.ndim) if i != ax_]); strong = m & (A >= .1*fm)
        o = dict(beta_sharp=bs, beta_fillet=bf, judged=int(m.sum()), strong=int(strong.sum()))
        for lab, x, ref in (('sharp_S1_nominal', S[0], Sinf), ('sharp_S2_C2', S[1], Sinf), ('sharp_S3', S[2], Sinf), ('graded_sharp_G1', G[0], Sinf),
                            ('graded_sharp_G2', G[1], Sinf), ('fillet_L1', F[0], Finf), ('rounded_vs_sharp_converged', Finf, Sinf),
                            ('rounded_rho0.125_L1_vs_sharp_converged', F125, Sinf)):
            e = np.abs(x-ref)/np.abs(ref); en = np.abs(x-ref)/fm
            o[lab] = dict(rel_entry_median=float(np.median(e[m])), rel_entry_p90=float(np.percentile(e[m], 90)), rel_entry_max=float(e[m].max()),
                          strong_rel_entry_max=float(e[strong].max()), rel_freqmax_max=float(en[m].max()), rel_freqmax_median=float(np.median(en[m])),
                          rel_freqmax_per_freq=[float(np.nanmax(np.moveaxis(np.where(m, en, np.nan), ax_, 0)[i])) for i in range(len(FREQS_C))])
        Dv = np.where(np.isfinite(S[2]-S[1]), S[2]-S[1], 0).ravel()
        co = lambda x: float((np.vdot(Dv, np.where(np.isfinite(x), x, 0).ravel())/np.vdot(Dv, Dv)).real)
        pos = dict(S1=co(S[0]-S[2]), S2=co(S[1]-S[2]), S3=0., G1=co(G[0]-S[2]), G2=co(G[1]-S[2]), S_inf_richardson=co(Sinf-S[2]),
                   fillet_rho0p25_L1=co(F[0]-S[2]), fillet_rho0p25_Linf=co(Finf-S[2]), fillet_rho0p125_L1=co(F125-S[2]))
        hs = np.array([1.5, .75, .375, .25, .125]); y = np.array([pos['S1'], pos['S2'], 0., pos['G1'], pos['G2']])
        pf, _ = curve_fit(lambda h, ci, A_, be: ci+A_*h**be, hs, y, p0=(.86, -1, 1.1))
        ok = np.isfinite(Sinf) & np.isfinite(F[0]) & np.isfinite(F125); d25, d125 = (F[0]-Sinf)[ok], (F125-Sinf)[ok]
        o['positions_along_S3_minus_S2'] = pos; o['corner_size_mm'] = dict(S1=1.5, S2=.75, S3=.375, G1=.25, G2=.125)
        o['sharp_5level_fit'] = dict(limit=float(pf[0]), beta=float(pf[2]), residuals=(y-(pf[0]+pf[1]*hs**pf[2])).tolist())
        o['rho_scaling'] = dict(ratio_0p125_over_0p25=float(np.linalg.norm(d125)/np.linalg.norm(d25)), theory_rho_2lambda=.5**1.09,
                                direction_cosine=float(abs(np.vdot(d25, d125))/np.linalg.norm(d25)/np.linalg.norm(d125)))
        out[key] = o
    T = [collect('fillet', D, d, l, conv=False)[0] for l in LEVELS]; m = judged(T[2], 1)     # stored convention (addendum 1)
    be = np.nanmedian(np.log2(np.abs(T[0]-T[1])[m]/np.abs(T[1]-T[2])[m])); Li = T[2]+(T[2]-T[1])/(2**be-1)
    out['fillet_check1_stored_convention'] = dict(beta=float(be), **{f'L{l}': float((np.abs(T[l-1]-Li)/np.abs(Li))[m].max()) for l in LEVELS})
    jdump(RES/f'check2_detail_D{D:g}_d{d:g}.json', out); return out

# -------------------------------------------------------------------------------------------------- cost and projection
def cost(level, argv, D=30, d=1.5, n=8, kind='fillet'):
    """One table order (n = 8, as the PARDISO pilot) with all 404 bins on the fillet level-`level` mesh, both fields."""
    W, T_ = (int(argv[0]), int(argv[1])) if len(argv) > 1 else (6, 2)
    pool = fd.Pool(W, 'pardiso', T_); sh = StudyShape(kind, D, d, level, pool, freqs=BINS, label='_cost404')
    cl = clamp_radii(D, d, [n]); t0 = time.perf_counter(); sh.run_order(n, cl[n]); wall = time.perf_counter()-t0; pool.close()
    st = json.loads(str(np.load(sh.fdir/f'n{n}.npz')['stats'])); nnz = sh.mesh.system(n, defect=True).K.nnz
    out = dict(kind=kind, level=level, shape=f'{D:g} x {d:g}', order=n, bins=len(BINS), workers=W, threads=T_, order_wall_s=wall, solve_cpu_s=st['cpu_s'],
               peak_worker_rss=st['peak_worker_rss'], dofs=sh.mesh.info['dofs_full'], dofs_active=sh.mesh.info.get('dofs_active'), nnz=nnz, z_layers=sh.mesh.info['z_layers'])
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/(f'cost_L{level}.json' if kind == 'fillet' else f'cost_{kind}_D{D:g}_d{d:g}_L{level}.json'), out); print(out, flush=True); return out


def project(level, cost_level=None):
    """Projected wall time: 9 nominal tables (orders N_D + 4, as the v5 projection) and the table convergence check, scaled
    from the measured 404-bin order by nnz(A) per shape; and the 10-frequency convergence study per shape (measured).
    cost_level: the level whose measured cost order is scaled (default: `level`)."""
    c = json.loads((RES/f'cost_L{cost_level or level}.json').read_text()); rows = {}; tot = 0.
    for D in (20, 30, 40):
        for d in (.75, 1.5, 2.):
            m = fillet_mesh(D, d, RHO_F, level); nnz = m.system(8, defect=True).K.nnz; N = int(math.ceil(25*D/30))
            t = c['order_wall_s']*nnz/c['nnz']*(N+4); rows[f'{D:g}x{d:g}'] = dict(nnz=nnz, dofs=m.info['dofs_full'], orders=N+4, projected_s=t); tot += t
            del m
    nominal = json.loads((DOCS/'fd_pilot_v5.json').read_text())['projection']
    nominal_tables = sum(v for k, v in nominal.items() if k.startswith('table_'))
    study = {}
    for p in sorted(FDIR.glob('fillet_D*_L*/mesh.json')):
        j = json.loads(p.read_text()); study[j['tag']] = j.get('run_s_total')
    out = dict(level=level, measured_order=c, tables=rows, tables_total_s=tot, nominal_sharp_tables_total_s_v5=nominal_tables,
               convergence_study_measured_s=study, note='tables: 404 bins, both fields, orders N_D + 4; scaled by nnz(A)')
    out['cost_level'] = cost_level or level; jdump(RES/f'projection_L{level}.json', out); print(json.dumps({k: v for k, v in out.items() if k != 'measured_order'}, indent=1)); return out


# -------------------------------------------------------------------------------------------------- step 0: verification
def unit():
    """Step 0 (verification, not a protocol check): (1) curved element == rectangle element on a rectangle; (2) rigid
    modes of the deformed defect operator (n = 0 axial, n = 1 translation) are zero-energy; (3) Jacobians positive on
    every fillet mesh of the study; (4) the defect cross-section integral int r dA equals the analytic filleted section."""
    lam, mu = ax.lame(); out = {}
    r0, r1, z0, z1 = .0151, .0163, .0009, .0021; xg = ax.gll_rule()[0]
    X = np.array([[r0+(a+1)/2*(r1-r0), z0+(b+1)/2*(z1-z0)] for a in xg for b in xg])
    A = ax.element_matrices(r0, r1, z0, z1, axis=False, lam=lam, mu=mu); B = curved_element_matrices(X, lam=lam, mu=mu)
    out['rect_vs_curved_max_rel'] = float(max(abs(a-b).max()/abs(a).max() for a, b in zip(A, B[:4])))
    for (D, d) in ((30, 1.5), (20, .75), (40, 2.)):
        for lv in LEVELS:
            m = fillet_mesh(D, d, RHO_F, lv); K00, K01, K11, mass = m.assemble(True); R, dd = D/2e3, d/1e3
            live = mass > 0; u = np.zeros(3*m.nodes); u[2::3] = live; e0 = float(abs(K00@u).max()/abs(K00).max())
            u1 = np.zeros(3*m.nodes); u1[0::3] = live; u1[1::3] = -live.astype(float); K1 = K00+K01+K11; e1 = float(abs(K1@u1).max()/abs(K1).max())
            area = float(mass.sum()/m.rho); ref = section_integral(R, dd, RHO_F, m.r_edges[-1], T_PLATE)
            out[f'{D:g}x{d:g}_L{lv}'] = dict(dofs=m.info['dofs_full'], z_layers=m.info['z_layers'], curved=m.info['curved_elements'],
                                            min_jacobian_ratio=m.info['min_jacobian_ratio'], rigid_n0=e0, rigid_n1=e1, int_r_dA_rel_err=abs(area-ref)/ref,
                                            max_shift_m=m.info['max_shift_m'], min_dz_m=m.info['min_dz_m'], arc_elements=m.info['arc_elements'])
            print(f'{D:g}x{d:g} L{lv}: {out[f"{D:g}x{d:g}_L{lv}"]}', flush=True); del m
    RES.mkdir(parents=True, exist_ok=True); jdump(RES/'unit_checks.json', out); return out


def patch_test():
    """Step 0 addition (after check 2): distorted-interior patch test of curved_element_matrices. A 2 x 2 element block on a
    rectangle whose interior nodes are moved by a bump that vanishes on the block boundary (min Jacobian ratio ~0.08);
    the strain energy of linear fields (exactly representable) must equal the undistorted block's for orders n = 0, 1, 3.
    Catches Jacobian-inverse errors that the rectangle and rigid-mode checks cannot see."""
    lam, mu = 5.1e10, 2.6e10; q = ax.ORDER+1; xg = (ax.gll_rule(ax.ORDER)[0]+1)/2; r0, r1, z0, z1 = .010, .012, .001, .0025
    def nodes(i, k, dist):
        R_, Z_ = np.meshgrid(r0+(r1-r0)*(i+xg)/2, z0+(z1-z0)*(k+xg)/2, indexing='ij'); R_, Z_ = R_.ravel(), Z_.ravel()
        s_, t = (R_-r0)/(r1-r0), (Z_-z0)/(z1-z0); b = np.sin(np.pi*s_)*np.sin(np.pi*t)
        return np.c_[R_+dist*.3*(r1-r0)*b*np.cos(3*t), Z_+dist*.3*(z1-z0)*b*np.sin(2*s_+1)]
    def energy(dist, f, n):
        E = 0.
        for i in range(2):
            for k in range(2):
                X = nodes(i, k, dist); K00, K01, K11, W, _ = curved_element_matrices(X, lam=lam, mu=mu); u = np.zeros(3*q*q)
                u[0::3], u[1::3], u[2::3] = f(X[:, 0], X[:, 1]); E += u@(K00+n*K01+n*n*K11)@u
        return E
    fields = {'u_r=z': lambda r, z: (z, 0*r, 0*r), 'u_z=r': lambda r, z: (0*r, 0*r, r), 'u_r=r': lambda r, z: (r, 0*r, 0*r),
              'u_t=z': lambda r, z: (0*r, z, 0*r), 'mixed': lambda r, z: (2*r-z, r+.5*z, 3*z-r)}
    rel = {f'{nm} n={n}': abs(energy(1, f, n)-energy(0, f, n))/abs(energy(0, f, n)) for nm, f in fields.items() for n in (0, 1, 3)}
    out = dict(max_rel=max(rel.values()), rel=rel, min_jacobian_ratio=min(curved_element_matrices(nodes(i, k, 1), lam=lam, mu=mu)[4] for i in range(2) for k in range(2)),
               note='GLL quadrature is inexact on distorted elements: differences at quadrature level (<< 1e-3) pass; a Jacobian error gives O(1)')
    jdump(RES/'unit_patch_test.json', out); print(f'patch test: max rel {out["max_rel"]:.1e} (min J ratio {out["min_jacobian_ratio"]:.2f})', flush=True); return out


def sliver_test():
    """Step 0 addition: the fillet sliver alone. int r dA over the moved (curved) elements minus the same elements undeformed
    must equal the analytic sliver int r (rho - sqrt(rho^2 - (r - c_r)^2)) dr over [R - rho, R] (a sharper test than the whole
    section, where the sliver is ~1e-3 of the total)."""
    from scipy.integrate import quad
    out = {}
    for D, d in ((30, 1.5), (20, .75), (40, 2.)):
        R, dd = D/2e3, d/1e3; cr = R-RHO_F
        sl = quad(lambda r: r*(RHO_F-math.sqrt(max(RHO_F**2-(r-cr)**2, 0.))), R-RHO_F, R, epsabs=0, epsrel=1e-13, limit=200)[0]
        for lv in LEVELS:
            m = fillet_mesh(D, d, RHO_F, lv); und = dfm = 0.
            for e in np.flatnonzero(m.moved_el):
                i, k = m.el_ij[e]; und += ax.element_matrices(m.r_edges[i], m.r_edges[i+1], m.z_edges[k], m.z_edges[k+1], axis=(i == 0), lam=m.lam, mu=m.mu)[3].sum()
                dfm += curved_element_matrices(m.points_def[m.elements[e]], lam=m.lam, mu=m.mu)[3].sum()
            out[f'{D:g}x{d:g}_L{lv}'] = dict(mesh=dfm-und, analytic=sl, rel=abs(dfm-und-sl)/sl)
    jdump(RES/'unit_sliver.json', out); print('sliver test: max rel %.1e' % max(v['rel'] for v in out.values()), flush=True); return out


def section_integral(R, dd, rho, rmax, T):
    """Analytic int r dA over the filleted defect section 0 <= r <= rmax, 0 <= z <= T (the fillet sliver by 1-D quadrature)."""
    from scipy.integrate import quad
    full = rmax**2/2*T; recess = R**2/2*dd; c = (R-rho, dd-rho)
    sliver = quad(lambda r: r*(rho-math.sqrt(max(rho**2-(r-c[0])**2, 0.))), R-rho, R, epsabs=0, epsrel=1e-13, limit=200)[0]   # z from arc to d
    return full-recess+sliver


if __name__ == '__main__':
    cmd = sys.argv[1]; a = sys.argv[2:]
    if cmd == 'unit': unit()
    elif cmd == 'run':          # optional trailing rho=<mm> (diagnostic fillet radius; default RHO_F)
        rr = [x for x in a if x.startswith('rho=')]; a = [x for x in a if not x.startswith('rho=')]; rho = float(rr[0][4:])*1e-3 if rr else RHO_F
        run(a[0], float(a[1]), float(a[2]), int(a[3]), a[4:6], list(range(int(a[6]), int(a[7])+1)) if len(a) > 7 else None, rho)
    elif cmd == 'check1': check1(float(a[0]), float(a[1]))
    elif cmd == 'check2': check2(float(a[0]), float(a[1]))
    elif cmd == 'patch': patch_test()
    elif cmd == 'sliver': sliver_test()
    elif cmd == 'check2_detail': check2_detail(float(a[0]), float(a[1]))
    elif cmd == 'cost': cost(int(a[0]), a[1:3], *( (float(a[4]), float(a[5])) if len(a) > 5 else ()), **({'kind': a[3]} if len(a) > 3 else {}))
    elif cmd == 'project': project(int(a[0]), int(a[1]) if len(a) > 1 else None)
