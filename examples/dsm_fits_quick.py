"""Step 4: quick version of L2's plain-mesh fits, all ring nodes, all transmitters at once, low memory. Same least squares as dsm_fits_fast.Plain:

  ring nodes -> projection Q -> spectra (time window and charge kernel in one matrix) -> L2's tables P(f), read one frequency at a time
Works for any position whose rings lie on plain plate mesh with the defect centre on an element corner. (The thin-map rebuild, V2, failed its test: not used.)
"""
import numpy as np

from examples import dsm_assemble as da, dsm_fits_fast as ff, dsm_rw_walls as rw, dsm_stage6 as s6


def kernels(run, F, ns):
    """[E_voltage, E_charge], float32 (parts x (re, im) x nb, ns), contiguous (BLAS): spectra of the windowed record, directly or after the charge kernel."""
    from scipy.fft import irfft, rfft
    E = ff.spectra_kernel(run, F, s6.T_SPLIT, False, ns); k, _ = da.charge_kernel_for(run, ns); N = len(k); H = np.conj(rfft(k))                    # transpose of the circular convolution
    g = lambda x: irfft(rfft(x.astype(np.float64), n=N, axis=-1)*H, n=N, axis=-1)[..., :ns]; Ec = np.stack([(g(e.real)+1j*g(e.imag)).astype(np.complex64) for e in E])
    out = [np.ascontiguousarray(np.concatenate([part(e) for e in X for part in (np.real, np.imag)])) for X in (E, Ec)]
    for e in out: e[np.abs(e) < 1e-18*np.abs(e).max()] = 0.
    return out


class Tables:
    def __init__(self):
        from scipy.spatial import cKDTree
        z = np.load(ff.OUT/'Q.npz'); self.xy = z['xy']; self.Q = [z[x].astype(np.float32) for x in ('QH0', 'QZ0', 'QH1', 'QZ1')]; self.F = rw.grid_freqs('g1800'); self.tree = cKDTree(self.xy)

    def weights(self, xy):
        """Q of the four groups (antisym in-plane, antisym z, sym in-plane, sym z) in the node order of a patch."""
        d, j = self.tree.query(xy); n = len(self.xy)
        if len(xy) != n or d.max() > 1e-7 or len(np.unique(j)) != n: raise ValueError('rings are not on plain mesh about an element corner')
        return [q[np.r_[j, j+n]] if len(q) == 2*n else q[j] for q in self.Q]

    def solve(self, X):
        """X: list of [4 groups of (parts, nb, r)] -> list of (nb, parts, NM, 2, 3) complex64."""
        out = [np.zeros((len(self.F), 2, ff.NM, 2, 3), np.complex64) for _ in X]; Y = [np.concatenate([np.concatenate([x[2*p], x[2*p+1]], 2) for x in X]) for p in (0, 1)]
        for q, f in enumerate(self.F):
            z = np.load(ff.OUT/f'P_{rw.fkey(f)}.npz')
            for p in (0, 1):
                k = z[f'k{p}']; c = Y[p][:, q]@z[f'P{p}'].T
                for e, o in enumerate(out): o[q][:, k[:, 0], k[:, 1], k[:, 2]] = c[2*e:2*e+2]
        return out


def spectra(tab, E, y, pts, centre):
    """Projected spectra (voltage, charge) of one patch y (ns, 3 nn; vectors already rotated), points pts (nn, 3)."""
    rel = pts-np.r_[np.asarray(centre, float), 0.]; t, b = ff.pair_nodes(rel); W = tab.weights(rel[t, :2]); g = 1/np.abs(y).max(); y = y*np.float32(g); y[np.abs(y) < 1e-18] = 0.   # motion ~1e-12 m: products would be subnormal (30 x slower)
    x = np.concatenate([r.astype(np.float32)@w for r, w in zip(ff.parity_rows(y, t, b, len(rel)), W)], 1); x[np.abs(x) < 1e-18] = 0.; cut = np.cumsum([w.shape[1] for w in W])[:-1]; nb = len(tab.F); out = []
    for e in E: z = (e@x).reshape(2, 2, nb, -1)/np.float32(g); out.append(np.split(z[:, 0]+1j*z[:, 1], cut, axis=2))
    return out
