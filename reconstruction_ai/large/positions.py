"""PZTs that sit a little beside their place. One setting decides how this is made: position_errors.method.

  exact       The simulator session's method (branch research/glue-table, dataset510/POSITION.md, examples/dsm_move_tool.py), on the GPU. Healthy signals only: the signal of the holes gets the glue but stays
              at the planned positions. The tested plate and the plate of the healthy scan each get their own random x and y error for every PZT, up to position_errors.exact_mm, together with their own glue.
  imitation   sensors.Moved: a finished recording is shifted in time, every moment by its own amount. Only for datasets without glue parts, and for the stress test (1.5 mm), which the exact method can't do.

The AI is never told the errors. It only knows the planned positions."""
from math import factorial

import numpy as np
import torch

from .core import HERE, OPT

METHODS = ('imitation', 'exact'); MAX_MM = .3; DEGREE = 6; PAIRS = [(a, b) for a in range(8) for b in range(8) if a != b]
LEFT_OUT = 'The change of the hole signal is left out here: about 9% of it at 0.2 mm per plate. The real errors would be somewhat larger than in this check.'
TURNS = [np.array(v, float) for v in ([[1, 0], [0, 1]], [[0, 1], [1, 0]], [[-1, 0], [0, 1]], [[1, 0], [0, -1]], [[-1, 0], [0, -1]], [[0, -1], [1, 0]], [[0, 1], [-1, 0]], [[0, -1], [-1, 0]])]          # in the tool's order


def method(settings):
    c = settings.get('position_errors', {}); m = c.get('method', 'imitation')
    if m not in METHODS: raise SystemExit(f'position_errors.method: one of {METHODS}')
    if m == 'exact' and max(c['exact_mm'], c['check_mm'])*2**.5 > MAX_MM: raise SystemExit(f'the exact method works up to {MAX_MM} mm: x and y may be at most {MAX_MM/2**.5:.2f} mm')
    return m


class Exact:
    """Around every PZT the arriving waves are known as Bessel waves J_n(kr) exp(i n angle), for S0 and A0. A round PZT measures the value at its centre, so a moved PZT measures the value at the moved
    centre. For moves far below a wavelength this is a short polynomial in x and y, whose numbers are worked out once. A moved sender is calculated as a moved receiver of the opposite path.
    Two senders were simulated; the symmetry of the square plate gives the others."""

    def __init__(self, device='cuda'):
        z = np.load(HERE/'glue_tables/move.npz'); xy = OPT.sensors-250.; known = list(zip(z['transmitter'].tolist(), z['receiver'].tolist())); at, turn = [], []; same = lambda a, b: np.allclose(a, b)
        for a, b in PAIRS:
            s, R = next((s, R) for s in (0, 1) for R in TURNS if same(R@xy[s], xy[a])); at.append(known.index((f'P{s+1}', f'P{next(q for q in range(8) if same(R@xy[q], xy[b]))+1}'))); turn.append(R.T)
        self.powers = [(a, b) for a in range(DEGREE+1) for b in range(DEGREE+1) if 0 < a+b <= DEGREE and abs(a-b) <= 5]; P = np.zeros((len(known), len(self.powers), 2, len(z['frequency_hz'])), complex)          # (x + iy)^a (x - iy)^b, metres
        for m, (k, sign) in enumerate((('S0', -1), ('A0', 1))):
            half = z['wavenumber'][:, m]/2; X = z[k].astype(complex); mid = X.shape[1]//2
            for j, (a, b) in enumerate(self.powers): n, k_ = a-b, min(a, b); P[:, j, m] = (sign*(-1)**k_*((-1)**n if n < 0 else 1)/(factorial(a)*factorial(b))*half[:, None]**(a+b)*X[:, mid+n]*z['receive'][m][:, None]).T*1e-3**(a+b)          # millimetres
        still = np.stack([sign*z[k][:, z[k].shape[1]//2].astype(complex)*z['receive'][m][:, None] for m, (k, sign) in enumerate((('S0', -1), ('A0', 1)))]).transpose(2, 0, 1)
        put = lambda v, t: torch.tensor(np.asarray(v), dtype=t, device=device); self.P = put(P, torch.complex64).flatten(2); self.at = put(at, torch.long); self.X = put(still[at], torch.complex64); self.turn = put(np.stack(turn), torch.float32); self.back = put([PAIRS.index((b, a)) for a, b in PAIRS], torch.long); self.d = device

    def moved_receiver(self, pair, mm):
        """Change of the S0 and A0 part [R, 2, 807] when the receiver of path pair [R] is mm [R, 2] beside its place."""
        d = torch.einsum('rij,rj->ri', self.turn[pair], mm); z = torch.complex(d[:, 0], d[:, 1]); up = [torch.ones_like(z)]
        for _ in range(DEGREE): up.append(up[-1]*z)
        B = torch.stack([up[a]*up[b].conj() for a, b in self.powers], 1); g = self.at[pair]; order = g.argsort(stable=True); n = torch.bincount(g, minlength=len(self.P)); first = n.cumsum(0)-n; place = torch.empty_like(g); place[order] = torch.arange(len(g), device=self.d)-first[g[order]]          # paths with the same table together, so one multiplication does all
        Q = torch.zeros(len(self.P), int(n.max()), B.shape[1], dtype=B.dtype, device=self.d); Q[g, place] = B; return torch.bmm(Q, self.P)[g, place].reshape(len(g), 2, -1)

    def slopes(self, pair):
        """Change of the S0 and A0 part per mm of a small x error and of a small y error of the receiver: [R, 2 (x, y), 2, 807]."""
        P = self.P[self.at[pair]]; P = P.reshape(*P.shape[:2], 2, -1); plus, minus = (P[:, self.powers.index(k)] for k in ((1, 0), (0, 1))); z = torch.complex(self.turn[pair][:, 0], self.turn[pair][:, 1]); return z[:, :, None, None]*plus[:, None]+z.conj()[:, :, None, None]*minus[:, None]

    def healthy(self, glue, key, pair, sent, received):
        """Change of the S0 and the A0 part of the healthy response at 30 um glue: [R, 2, 807], complex; glue.py applies the glue to it. pair [R]: number of the path in PAIRS; sent, received [R, 2]: how far
        sender and receiver are beside their places, x and y in mm (true minus planned)."""
        if float(torch.stack([sent, received]).norm(dim=2).max()) > MAX_MM+1e-6: raise ValueError(f'the exact method works up to {MAX_MM} mm')
        return self.moved_receiver(pair, received)+self.moved_receiver(self.back[pair], sent)
