"""Small PZT moves from the 30 um ring records (docs/dsm-move-protocol.md): waves around each PZT, value at the moved centre.

Around a PZT the plate motion is split into incoming (regular, Bessel J_n) and scattered (Hankel H_n) waves of S0, SH0 and A0, all angular orders. A round PZT gives a voltage only for order 0 of S0 and A0 about its own
centre, and order 0 about a moved centre is the value of the incoming wave field at that point. So V(d) = V(0) + sum over m = S0, A0 of receive_m [a_m(d) - a_m(0)], with the receiving strength of the 30 um PZT from the glue table.
"""
import json

import numpy as np
from scipy.linalg import lstsq
from scipy.special import hankel2, h2vp, jv, jvp

from examples import dsm_glue_table as gt

F = gt.F; K = gt.K; RMAX = .0325; NH = 6          # scattered waves up to order 6 (PZT radius 3.5 mm)
CON = np.array([complex(x) for x in json.loads((gt.g.RES/'pair.json').read_text())['split_at_B']['constants']])


def spectra(run, r):
    """(offsets (n, 2) from the centre of PZT r, in-plane motion (nf, n, 2) mean of both faces, vertical motion (nf, n) mean of both faces)."""
    from traxis import dsm_maps as dm
    n = np.load(run.dir/'nodes.npz'); i = n[f'group_{r}']; m = run.meta['map']; N = len(n['points']); y = np.load(run.dir/'map.npy', mmap_mode='r'); t = (np.arange(len(y))+1)*m['decimation']*m['dt_s']; e = len(run.volt)*run.dt
    w = np.where(t > e-1e-5, np.cos(.5*np.pi*np.clip((t-(e-1e-5))/1e-5, 0, 1))**2, 1.); X = dm.spectrum(np.concatenate([y[:, i+c*N] for c in range(3)], 1)*w[:, None], m, F).reshape(len(F), 3, len(i))
    p = n['points'][i]; d = p[:, :2]-gt.centre(p); k = np.rint(d*1e8).astype(np.int64); a, b = (np.lexsort(k[s].T) for s in (p[:, 2] > .0015, p[:, 2] <= .0015)); top, bot = np.flatnonzero(p[:, 2] > .0015)[a], np.flatnonzero(p[:, 2] <= .0015)[b]
    if not np.array_equal(k[top], k[bot]): raise ValueError('nodes of the two faces do not match')
    M = (X[:, :, top]+X[:, :, bot])/2; return d[top], np.moveaxis(M[:, :2], 1, 2), M[:, 2]


def orders(k): return np.arange(-(int(k*RMAX)+6), int(k*RMAX)+7)


def solve(B, y):
    s = np.linalg.norm(B, axis=0); s = np.where(s > 1e-9*s.max(), s, np.inf); x = lstsq(B/s, y, cond=1e-9, lapack_driver='gelsy', check_finite=False)[0]; return x/s[:, None]


def one(job):
    """Wave amplitudes at one frequency: (orders and amplitudes, misfit (2, runs), share of the scattered waves (2, runs))."""
    d, U, W, k = job; r = np.hypot(*d.T); th = np.arctan2(d[:, 1], d[:, 0]); c, s = np.cos(th)[:, None], np.sin(th)[:, None]; R = r[:, None]; ks, ka, kt = k; e = lambda n: np.exp(1j*np.outer(th, n)); nh = np.arange(-NH, NH+1); o = {m: orders(v) for m, v in (('S', ks), ('T', kt), ('A', ka))}; nm = lambda v: np.linalg.norm(v, axis=0)
    dil = lambda n, f, fp: np.concatenate([fp(n, ks*R)*e(n), 1j*n*f(n, ks*R)/(ks*R)*e(n)]); she = lambda n, f, fp: np.concatenate([1j*n*f(n, kt*R)/(kt*R)*e(n), -fp(n, kt*R)*e(n)])          # potentials times 1/k
    B = np.concatenate([dil(o['S'], jv, jvp), she(o['T'], jv, jvp), dil(nh, hankel2, h2vp), she(nh, hankel2, h2vp)], 1); y = np.concatenate([U[:, 0]*c+U[:, 1]*s, U[:, 1]*c-U[:, 0]*s]); x = solve(B, y); C = np.concatenate([jv(o['A'], ka*R)*e(o['A']), hankel2(nh, ka*R)*e(nh)], 1); z = solve(C, W)
    i = len(o['S']); j = i+len(o['T']); l = len(o['A']); return (o['S'], x[:i], o['A'], z[:l], x[j:], z[l:]), np.stack([nm(B@x-y)/nm(y), nm(C@z-W)/nm(W)]), np.stack([nm(B[:, j:]@x[j:])/nm(y), nm(C[:, l:]@z[l:])/nm(W)])


class Waves:
    """Incoming and scattered waves around PZTs whose ring nodes lie at the same offsets. S0 potential p: u = grad p; SH0 potential s: u = (ds/dy, -ds/dx); A0: vertical motion w."""

    def __init__(self, d, U, W3, workers=1, sel=None):
        """d (n, 2); U (nf, n, 2, runs); W3 (nf, n, runs). sel: only these frequencies (tests)."""
        Q = np.arange(len(F)) if sel is None else np.asarray(sel); nr = U.shape[-1]; jobs = [(d, U[q], W3[q], K[q]) for q in Q]
        if workers == 1: X = [one(j) for j in jobs]
        else:
            import multiprocessing as mp
            with mp.get_context('spawn').Pool(workers) as pool: X = pool.map(one, jobs, chunksize=8)
        self.c = [None]*len(F); self.mis = np.zeros((len(F), 2, nr)); self.scat = np.zeros((len(F), 2, nr))
        for q, (c, m, sc) in zip(Q, X): self.c[q], self.mis[q], self.scat[q] = c, m, sc

    def at(self, shift, run):
        """(2, nf): order-0 amplitude of S0 and A0 about the centre moved by shift (m), in the basis of the glue table (radial motion J_1, vertical motion J_0)."""
        r, th = np.hypot(*shift), np.arctan2(shift[1], shift[0]); a = np.zeros((2, len(F)), complex)
        for q, (ns, x, na, z, *_) in enumerate(self.c): a[0, q] = -(jv(ns, K[q, 0]*r)*np.exp(1j*ns*th))@x[:, run]; a[1, q] = (jv(na, K[q, 1]*r)*np.exp(1j*na*th))@z[:, run]
        return a

    def change(self, shift, run, T): return ((self.at(shift, run)-self.at((0., 0.), run))*T.R30*CON[:, None]).sum(0)


# ------------------------------------------------------------------------------------------------------------ all PZTs, stored once
TABLE = gt.g.OUT.parent/'move/move_30um.npz'


def build(workers=6):
    """Incoming waves around the 7 receivers of R30 and R30_P2 -> TABLE."""
    k = []; U = []; W3 = []; d0 = None
    for n in ('R30', 'R30_P2'):
        R = gt.Run(n)
        for r in [q for q in R.ids if q != R.tx]:
            d, u, w = spectra(R, r); d0 = d if d0 is None else d0
            if not np.allclose(d, d0, atol=1e-9): raise ValueError(f'{n} {r}: other node positions')
            k.append((R.tx, r)); U.append(u); W3.append(w)
    w = Waves(d0, np.stack(U, -1), np.stack(W3, -1), workers); ns, na = (max(len(c[i]) for c in w.c)//2 for i in (0, 2)); S = np.zeros((len(F), 2*ns+1, len(k)), complex); A = np.zeros((len(F), 2*na+1, len(k)), complex)
    for q, c in enumerate(w.c): a, b = len(c[0])//2, len(c[2])//2; S[q, ns-a:ns+a+1] = c[1]; A[q, na-b:na+b+1] = c[3]
    TABLE.parent.mkdir(parents=True, exist_ok=True); np.savez(TABLE, S0=S, A0=A, transmitter=np.array([x for x, _ in k]), receiver=np.array([x for _, x in k]), frequency_hz=F, misfit=w.mis, scattered=w.scat, runs=json.dumps({n: json.loads((gt.g.OUT/n/'result.json').read_text())['records_sha256'] for n in ('R30', 'R30_P2')}))
    print('saved', TABLE, 'misfit 100-300 kHz: S0/SH0 %.3f, A0 %.3f; scattered share %.3f, %.3f' % (*w.mis[gt.MAIN].max((0, 2)), *w.scat[gt.MAIN].max((0, 2))))


class Move:
    """Change of the healthy 30 um voltage for a moved receiver; stored transmitters P1 and P2."""

    def __init__(self, path=TABLE): z = np.load(path); self.S, self.A = z['S0'], z['A0']; self.ix = {k: i for i, k in enumerate(zip(z['transmitter'].tolist(), z['receiver'].tolist()))}; self.C = gt.Table().R30*CON[:, None]

    def at(self, tx, rx, d):
        """(2, nf) S0 and A0 part of the voltage with the receiver moved by d (m)."""
        r, th = np.hypot(*d), np.arctan2(d[1], d[0]); i = self.ix[(tx, rx)]; o = []
        for X, m, s in ((self.S, 0, -1), (self.A, 1, 1)): n = np.arange(X.shape[1])-X.shape[1]//2; o.append(s*(jv(n, K[:, m:m+1]*r)*np.exp(1j*n*th)*X[:, :, i]).sum(1))
        return np.stack(o)*self.C

    def change(self, tx, rx, d): return (self.at(tx, rx, d)-self.at(tx, rx, (0., 0.))).sum(0)


if __name__ == '__main__': build()
