"""Part B, N6: regular-wave fits of map patches without repeating the basis work. NEW module (dsm_assemble unchanged).

Plain patches are the same point set relative to their centre, and that set is symmetric, so one factorisation per frequency
serves every position, plate and symmetry image. The least-squares problem splits by thickness parity (A0 against S0 / SH0).
  one-off (material + patch):  Q = orthonormal bases of all bases' column spaces (per parity, in-plane / out-of-plane rows);
                               P(f) = pinv(Q^T A(f))
  per patch:                   y(t) -> Q^T y (few hundred channels) -> spectra -> P(f) x
Patches with another mesh use a subset of their own nodes and a direct solve per frequency.

  python -m examples.dsm_fits_fast build [workers]     one-off data of the plain patch
"""
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_rw_walls as rw, dsm_stage6 as s6, dsm_stage6_second_hits as sh

VERSION = 'fits-fast-1'; GRID = 'g1800'; NM = da.NMAX+1; OUT = Path('outputs/dsm/plate_fast/plain_patch'); FAM = {'c': 0, 's': 1}
PAR = ((1,), (0, 2))                     # wave types per parity: antisymmetric, symmetric


def waves(f):
    from examples.dsm_stage1 import DT0
    from traxis import dsm_method as dmm
    return dmm.Waves(dmm.plate_cells(), f, DT0)


def pair_nodes(p):
    """Index arrays (top, bottom) of nodes with equal (x, y); p (n, 3)."""
    from scipy.spatial import cKDTree
    t = np.flatnonzero(p[:, 2] > 1e-3); b = np.flatnonzero(p[:, 2] <= 1e-3); d, j = cKDTree(p[b, :2]).query(p[t, :2])
    m = d < 1e-9; return t[m], b[j[m]]


def parity_rows(y, t, b, nn):
    """(antisym in-plane, antisym z, sym in-plane, sym z) rows of a component-major array y (..., 3 nn)."""
    c = 1/math.sqrt(2); X = lambda a, o: y[..., o*nn+a]
    H = lambda s: np.concatenate([(X(t, 0)+s*X(b, 0))*c, (X(t, 1)+s*X(b, 1))*c], -1); Z = lambda s: (X(t, 2)+s*X(b, 2))*c
    return H(-1), Z(1), H(1), Z(-1)


def basis(wv, xy, N):
    """Columns per parity on top-surface points: [(in-plane rows, z rows, keys)] with the sqrt(2) weight of a symmetric pair."""
    from traxis import dsm_method as dmm
    n = len(xy); A, keys = dmm.basis_columns_fast(wv, N, xy, np.full(n, -1)); out = []
    for types in PAR:
        c = [j for j, q in enumerate(keys) if q[2] in types]; B = A[:, c]*math.sqrt(2); out.append((B[:2*n], B[2*n:], [keys[j] for j in c]))
    return out


def plain_points():
    run = s6.run('healthy_P1_map'); mn = run['map_nodes']; nm = 'A2'; c = np.r_[mn['centres_mm'][list(mn['names']).index(nm)]/1e3, 0]; return mn['points'][mn[f'group_{nm}']]-c


def _pinv(args):
    q, f, rmax = args; from traxis import dsm_method as dmm
    c0 = time.process_time(); z = np.load(OUT/'Q.npz'); wv = waves(f); N = dmm.n_incident_waves(wv, rmax); r = {}
    for p, (H, Z, keys) in enumerate(basis(wv, z['xy'], N)):
        A = np.concatenate([z[f'QH{p}'].T@H, z[f'QZ{p}'].T@Z]); s = np.linalg.norm(A, axis=0); s[s == 0] = 1.; lost = np.linalg.norm(np.concatenate([H-z[f'QH{p}']@(z[f'QH{p}'].T@H), Z-z[f'QZ{p}']@(z[f'QZ{p}'].T@Z)]), axis=0)/s
        r[f'P{p}'] = (np.linalg.pinv(A/s, rcond=1e-15)/s[:, None]).astype(np.complex64); r[f'k{p}'] = np.array([(n, FAM[fm], i) for n, fm, i in keys]); r[f'lost{p}'] = lost.max(); r[f'cond{p}'] = np.linalg.cond(A/s)
    np.savez(OUT/f'P_{rw.fkey(f)}.npz', **r); return float(max(r['lost0'], r['lost1'])), float(max(r['cond0'], r['cond1'])), time.process_time()-c0


def build(workers=5, nf=28, tol=1e-9):
    import multiprocessing as mp
    from traxis import dsm_method as dmm
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
    c0 = time.process_time(); OUT.mkdir(parents=True, exist_ok=True); p = plain_points(); t, b = pair_nodes(p); xy = p[t, :2]; rmax = float(np.hypot(p[:, 0], p[:, 1]).max()); F = rw.grid_freqs(GRID)
    print('pairs', len(t), 'of', len(p), 'rmax', rmax, flush=True); G = [[0., 0.], [0., 0.]]
    for f in np.linspace(F[0], F[-1], nf):
        wv = waves(f); N = dmm.n_incident_waves(wv, rmax)
        for q, (H, Z, _) in enumerate(basis(wv, xy, N)):
            for r, B in enumerate((H, Z)):
                nz = np.linalg.norm(B, axis=0); B = B[:, nz > 0]/np.linalg.norm(np.concatenate([H, Z]), axis=0)[nz > 0]
                R = np.concatenate([B.real, B.imag], 1); G[q][r] = G[q][r]+R@R.T
    D = dict(xy=xy, rmax=rmax)
    for q in (0, 1):
        for r, nm in enumerate(('QH', 'QZ')):
            w, V = np.linalg.eigh(G[q][r]); keep = w > tol**1*w.max(); D[f'{nm}{q}'] = V[:, keep]; print(nm, q, G[q][r].shape, 'rank', int(keep.sum()), flush=True)
    np.savez(OUT/'Q.npz', **D); cq = time.process_time()-c0; print(f'Q: {cq:.0f} CPU-s', flush=True)
    with mp.get_context('spawn').Pool(workers) as P: res = P.map(_pinv, [(j, float(f), rmax) for j, f in enumerate(F)], chunksize=8)
    R = np.array(res); print('worst column loss', R[:, 0].max(), 'cond', R[:, 1].max(), 'CPU-h', (R[:, 2].sum()+cq)/3600, flush=True)


# ------------------------------------------------------------------------------------------------------------ per patch
def spectra_kernel(run, bins, t_split, charge, ns):
    """(parts, bins, ns): map samples -> spectra of the early / late parts, including the charge kernel if asked."""
    from examples.dsm_assemble import map_windows
    from traxis.dsm_maps import response
    mm = run['map_meta']; dt, D = mm['dt_s'], mm['decimation']; t = (np.arange(ns)+1)*D*dt; f = np.asarray(bins)
    E = np.exp(-2j*np.pi*f[:, None]*t[None, :])*(D/response(np.asarray(mm['sos']), dt, f))[:, None]; W = [w for w in map_windows(t, t_split, len(run['volt'])*run['dt'])]
    return np.stack([E*w[None, :] for w in W]).astype(np.complex64)


def to_charge(run, x):
    from traxis import dsm_method as dmm
    k, _ = da.charge_kernel_for(run, len(x)); return dmm.to_charge_driven(x, k).astype(np.float32)


class Plain:
    def __init__(self):
        from scipy.spatial import cKDTree
        z = np.load(OUT/'Q.npz'); self.xy = z['xy']; self.Q = [z[x].astype(np.float32) for x in ('QH0', 'QZ0', 'QH1', 'QZ1')]; self.tree = cKDTree(self.xy); self.F = rw.grid_freqs(GRID)
        self.P = None

    def pinvs(self):
        if self.P is None:
            self.P = []
            for f in self.F:
                z = np.load(OUT/f'P_{rw.fkey(f)}.npz'); self.P.append([(z[f'P{p}'], z[f'k{p}']) for p in (0, 1)])
        return self.P

    def matches(self, rel):
        t, b = pair_nodes(rel)
        if len(t) != len(self.xy): return None
        d, j = self.tree.query(rel[t, :2]); return None if d.max() > 1e-9 else (t[np.argsort(j)], b[np.argsort(j)])

    def solve(self, X):
        """X: 4 projected spectra (parts, nb, r) -> coef (nb, parts, NM, 2, 3)."""
        nb = len(self.F); P = X[0].shape[0]; out = np.zeros((nb, P, NM, 2, 3), complex)
        for q, pv in enumerate(self.pinvs()):
            for p, (Pi, key) in enumerate(pv):
                c = np.concatenate([X[2*p][:, q], X[2*p+1][:, q]], 1)@Pi.T; out[q][:, key[:, 0], key[:, 1], key[:, 2]] = c
        return out


def load_patch(run, name, transform):
    """(y (samples, 3 nn) float32 with vectors rotated, points relative to the target centre)."""
    mn = run['map_nodes']; idx = mn[f'group_{name}']; nn = len(mn['nodes']); rec = np.load(run['dir']/'map.npy', mmap_mode='r'); lo, hi = int(idx.min()), int(idx.max())+1
    y = np.concatenate([np.asarray(rec[:, c*nn+lo:c*nn+hi])[:, idx-lo] for c in range(3)], 1); pts = mn['points'][idx]; m = len(idx)
    if transform is not None:
        R, fpt = transform[0], transform[1]; pts = np.c_[fpt(pts[:, :2]), pts[:, 2]]; vx, vy = y[:, :m].copy(), y[:, m:2*m].copy(); y[:, :m] = R[0, 0]*vx+R[0, 1]*vy; y[:, m:2*m] = R[1, 0]*vx+R[1, 1]*vy
    return y, pts


def fit(plain, run, name, centre, charges, *, t_split, transform=None, max_pairs=1000, info=None):
    """Coefficient arrays (nb, parts, NMAX+1, 2, 3), one per entry of charges, on the 1800 us grid."""
    y, pts = load_patch(run, name, transform); rel = pts-np.r_[np.asarray(centre, float), 0.]; nn = len(pts); F = plain.F; ns = len(y); m = plain.matches(rel); E = spectra_kernel(run, F, t_split, False, ns); out = []
    if info is not None: info[name] = 'plain' if m is not None else 'own mesh'
    if m is not None:
        x = [r@q for r, q in zip(parity_rows(y, *m, nn), plain.Q)]
        for ch in charges:
            z = [to_charge(run, v) for v in x] if ch else x; out.append(plain.solve([E.real@v+1j*(E.imag@v) for v in z]))
        return out
    return own_mesh(run, y, rel, E, charges, F, max_pairs)


def own_mesh(run, y, rel, E, charges, F, max_pairs):
    from traxis import dsm_method as dmm
    t, b = pair_nodes(rel); rmax = float(np.hypot(rel[:, 0], rel[:, 1]).max()); s = np.random.default_rng(0).permutation(len(t))[:max_pairs]; t, b = t[s], b[s]; xy = rel[t, :2]; nn = len(rel)
    rows = [r.astype(np.float32) for r in parity_rows(y, t, b, nn)]; data = []
    for ch in charges: z = [to_charge(run, v) for v in rows] if ch else rows; data.append([E.real@v+1j*(E.imag@v) for v in z])
    P = E.shape[0]; out = [np.zeros((len(F), P, NM, 2, 3), complex) for _ in charges]
    for q, f in enumerate(F):
        wv = waves(f); N = dmm.n_incident_waves(wv, rmax)
        for p, (H, Z, keys) in enumerate(basis(wv, xy, N)):
            A = np.concatenate([H, Z]); s = np.linalg.norm(A, axis=0); s[s == 0] = 1.; A = A/s; Y = np.concatenate([np.concatenate([d[2*p][:, q], d[2*p+1][:, q]], 1) for d in data]).T
            c = np.linalg.solve(A.conj().T@A, A.conj().T@Y)/s[:, None]; key = np.array([(n, FAM[fm], i) for n, fm, i in keys])
            for j in range(len(charges)): out[j][q][:, key[:, 0], key[:, 1], key[:, 2]] = c[:, j*P:(j+1)*P].T
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'build': build(*(int(x) for x in sys.argv[2:]))
