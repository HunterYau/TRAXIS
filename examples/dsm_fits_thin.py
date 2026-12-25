"""Fits from thin whole-plate healthy maps ("1 in 4": even x and y node lines, both faces). Fit V1 of the thin-map test.

DECISION (user, 2026-12-24): V1 FAILED the full 0.2 % test (worst 0.56 %, defect centres off the grid) and is accepted ONLY for defect centres on the
2.5 mm mesh grid, where its worst difference was 0.10 %. Every entry point calls check_centre(), which rejects any other centre.

  python -m examples.dsm_fits_thin tables [workers]     fit tables of the four possible grid positions in the 5 mm pattern
  python -m examples.dsm_fits_thin recut P1|P2          map file sorted by node (one patch = few short reads)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_data as dd, dsm_fits_fast as ff, dsm_plate_run as pr, dsm_rw_walls as rw, dsm_stage6 as s6
from examples.dsm_sim import BIG, L_MM, grid_lines

OUT = dd.TABLES/'fits'; GRID_MM = 2.5; PHASES = ((0., 0.), (2.5, 0.), (0., 2.5), (2.5, 2.5)); F = rw.grid_freqs('g1800')


class OffGrid(ValueError): pass


def check_centre(c_mm):
    """Rejects a defect centre that is not on the 2.5 mm mesh grid (thin maps are not accepted there)."""
    c = np.asarray(c_mm, float)
    if c.shape != (2,) or not np.isfinite(c).all() or np.abs(c/GRID_MM-np.rint(c/GRID_MM)).max()*GRID_MM > 1e-6: raise OffGrid(f'defect centre {tuple(np.ravel(c_mm))} mm is not on the {GRID_MM} mm mesh grid: thin maps failed their test there')
    return np.rint(c/GRID_MM)*GRID_MM


def phase(c_mm): c = check_centre(c_mm); u = tuple(float(x) for x in np.round(np.mod(c, 5.), 6)); return PHASES.index(u)


def ring(p):
    from examples.dsm_thin_maps import points
    return points(PHASES[p])


# ------------------------------------------------------------------------------------------------------------ tables
def _scalar(p):
    k0, k1 = min(ff.waves(F[0]).k.real), max(ff.waves(F[-1]).k.real); return ff.Scalar(ring(p), k0*.98, k1*1.02)


def _table(a):
    """Least squares of V1 (unweighted, L2's wave set and order limits at L2's ring radius) in the scalar basis of the kept nodes."""
    from traxis import dsm_method as dmm
    p, qs = a; S = _scalar(p); rmax = float(np.load(ff.OUT/'Q.npz')['rmax']); out = {}; worst = 0.
    for q in qs:
        wv = ff.waves(float(F[q])); M = S.matrix(wv, dmm.n_incident_waves(wv, rmax))
        for s, (A, k) in enumerate(M):
            n = np.linalg.norm(A, axis=0); n[n == 0] = 1.; sv = np.linalg.svd(A/n, compute_uv=False); worst = max(worst, float(sv[0]/sv[-1])); P = np.linalg.pinv(A/n)/n[:, None]; out[f'{q}_{s}'] = P.imag.astype(np.float32); out[f'k{q}_{s}'] = k          # the wave columns are i x real
            if np.abs(P.real).max() > 1e-5*np.abs(P.imag).max(): raise ArithmeticError('wave columns are not imaginary')
    OUT.mkdir(parents=True, exist_ok=True); np.savez(OUT/f'P{p}_{qs[0]//50:02d}.npz', **out); return p, int(qs[0]), worst


def tables(workers=3):
    import multiprocessing as mp
    OUT.mkdir(parents=True, exist_ok=True); t = time.time()
    for p in range(4): S = _scalar(p); np.savez(OUT/f'Q{p}.npz', Q=S.Q.astype(np.float32), xy=ring(p)); print('position', PHASES[p], 'pairs', len(ring(p)), 'rank', S.r, flush=True)
    jobs = [(p, list(range(a, min(a+50, len(F))))) for p in range(4) for a in range(0, len(F), 50)]
    with mp.get_context('spawn').Pool(int(workers)) as P: w = [r[2] for r in P.imap_unordered(_table, jobs)]
    print('worst condition number', max(w), f'{time.time()-t:.0f} s', flush=True)


class Tables:
    """Solves many patches together; the tables are read 50 frequencies at a time."""

    def __init__(self): self.Q = [np.load(OUT/f'Q{p}.npz')['Q'] for p in range(4)]; self.F = F

    def solve(self, X):
        """X: list of (phase, [(parts, nb, 3 r) per parity]) -> list of (nb, parts, NM, 2, 3) complex64."""
        out = [np.zeros((len(F), 2, ff.NM, 2, 3), np.complex64) for _ in X]
        for p in sorted({x[0] for x in X}):
            e = [i for i, x in enumerate(X) if x[0] == p]; Y = [np.concatenate([X[i][1][s] for i in e]) for s in (0, 1)]
            for a in range(0, len(F), 50):
                z = np.load(OUT/f'P{p}_{a//50:02d}.npz')
                for q in range(a, min(a+50, len(F))):
                    for s in (0, 1):
                        k = z[f'k{q}_{s}']; y = Y[s][:, q]; c = np.concatenate([y.real, y.imag])@z[f'{q}_{s}'].T; c = 1j*c[:len(y)]-c[len(y):]
                        for n, i in enumerate(e): out[i][q][:, k[:, 0], k[:, 1], k[:, 2]] = c[2*n:2*n+2]
        return out

    def solve_one(self, p, Y):
        """As solve() for patches of one position type p, already in one array per parity (2 x patches, nb, 3 r): same products, half the memory."""
        m = len(Y[0])//2; out = [np.zeros((len(F), 2, ff.NM, 2, 3), np.complex64) for _ in range(m)]
        for a in range(0, len(F), 50):
            z = np.load(OUT/f'P{p}_{a//50:02d}.npz')
            for q in range(a, min(a+50, len(F))):
                for s in (0, 1):
                    k = z[f'k{q}_{s}']; y = Y[s][:, q]; c = np.concatenate([y.real, y.imag])@z[f'{q}_{s}'].T; c = 1j*c[:len(y)]-c[len(y):]
                    for i in range(m): out[i][q][:, k[:, 0], k[:, 1], k[:, 2]] = c[2*i:2*i+2]
        return out


# ------------------------------------------------------------------------------------------------------------ maps
def recut(tx, block_gb=.8):
    """map.npy (samples, channels) -> map_by_node.npy (channels, samples); checked against the original on random entries."""
    from examples import dsm_ram as ram
    d = BIG/f'thin_{tx}'; a = np.load(d/'map.npy', mmap_mode='r'); ns, nc = a.shape; ram.wait(2*block_gb+.3, f'recut {tx}'); b = open(d/'map_by_node.tmp.npy', 'wb'); np.lib.format.write_array_header_1_0(b, dict(descr='<f4', fortran_order=False, shape=(nc, ns))); n = int(block_gb*2**30/4/ns); t = time.time(); buf = np.empty((ns, n), np.float32)
    raw = open(d/'map.npy', 'rb'); off = a.offset
    for c in range(0, nc, n):
        m = min(n, nc-c)
        for r in range(ns): raw.seek(off+4*(r*nc+c)); buf[r, :m] = np.frombuffer(raw.read(4*m), np.float32)
        buf[:, :m].T.tofile(b); print(f'{min(c+n, nc)}/{nc} {time.time()-t:.0f} s', flush=True)
    g = np.random.default_rng(3); r, c = g.integers(0, ns, 4000), g.integers(0, nc, 4000); b.close(); raw.close(); b = np.load(d/'map_by_node.tmp.npy', mmap_mode='r'); ok = b.shape == (nc, ns) and bool(np.array_equal(a[r, c], b[c, r])); del a, b
    if not ok: raise RuntimeError('recut differs from the map')
    os.replace(d/'map_by_node.tmp.npy', d/'map_by_node.npy'); print('recut verified', tx, flush=True)


class Map:
    """One thin whole-plate map (transmitter P1 or P2) with a (face, x line, y line) index."""

    def __init__(self, tx):
        from examples import dsm_assemble as da
        d = BIG/f'thin_{tx}'; self.run = da.load_run(d); mn = self.run['map_nodes']; self.nn = len(mn['nodes']); ij = mn['lines']//2; T = float(mn['points'][:, 2].max()); self.index = np.full((2, 501, 501), -1, np.int64)
        self.index[(mn['points'][:, 2] > T/2).astype(int), ij[:, 0], ij[:, 1]] = np.arange(self.nn); self.file = d/'map_by_node.npy'; self.shape = np.load(self.file, mmap_mode='r').shape; self.x = grid_lines()[::2]

    def patch(self, c_mm, j):
        """(samples, 3 x 2n) of the kept ring nodes about the centre c as seen after the symmetry operation j (vectors rotated); nodes: top, then bottom."""
        c = check_centre(c_mm); xy = ring(phase(c))+c/1e3; T = pr.transform(j); src = xy if T is None else np.array([s6.g_inv(j, q*1e3) for q in xy])/1e3; i = np.array([np.clip(np.searchsorted(self.x, src[:, a]), 1, 500) for a in (0, 1)])
        for a in (0, 1): i[a] -= np.abs(self.x[i[a]-1]-src[:, a]) < np.abs(self.x[i[a]]-src[:, a])
        if max(np.abs(self.x[i[a]]-src[:, a]).max() for a in (0, 1)) > 1e-9: raise RuntimeError('ring nodes are not map nodes')
        n = np.concatenate([self.index[1, i[0], i[1]], self.index[0, i[0], i[1]]])
        if n.min() < 0: raise ValueError(f'rings about {tuple(c)} mm cross a PZT patch')
        return self.read(n, None if T is None else T[0])

    def read(self, n, R):
        o = np.argsort(n); m = len(n); y = np.empty((3, m, self.shape[1]), np.float32); rec = np.load(self.file, mmap_mode='r')          # opened per patch: its pages leave the RAM again
        for c in range(3): y[c, o] = rec[c*self.nn+n[o]]
        if R is not None: vx, vy = y[0].copy(), y[1].copy(); y[0] = R[0, 0]*vx+R[0, 1]*vy; y[1] = R[1, 0]*vx+R[1, 1]*vy
        return y.reshape(3*m, -1).T


def project(tab, E, y, p):
    """Spectra (voltage, charge) of a patch y (samples, 3 x 2n; top then bottom nodes) in the scalar basis: [(phase, [per parity (parts, nb, 3 r)])] x 2."""
    Q = tab.Q[p]; n = len(Q); g = np.float32(1/np.abs(y).max()); H1, Z1, H2, Z2 = ff.parity_rows(y*g, np.arange(n), np.arange(n)+n, 2*n)
    x = np.concatenate([v.astype(np.float32)@Q for H, Z in ((H1, Z1), (H2, Z2)) for v in (H[:, :n], H[:, n:], Z)], 1); x[np.abs(x) < 1e-18] = 0.; nb = len(F); out = []
    for e in E: z = (np.ascontiguousarray(e)@np.ascontiguousarray(x)).reshape(2, 2, nb, -1)/g; z = z[:, 0]+1j*z[:, 1]; h = z.shape[2]//2; out.append((p, [z[:, :, :h], z[:, :, h:]]))
    return out


if __name__ == '__main__': dict(tables=tables, recut=recut)[sys.argv[1]](*sys.argv[2:])
