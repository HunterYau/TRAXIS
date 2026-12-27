"""Own position error and glue thickness for every PZT of a simulated plate (dataset510/POSITION.md). Nothing existing is written.

  python -m examples.dsm_move_tool example        small test, needs nothing but this repository; must end with PASS

  T = HealthyTool(r'<dataset folder>/shared/healthy_response.npz')
  e = T.draw(rng)                                 position errors (x and y each up to 0.1 mm) and glue thicknesses (10-60 um) of one real plate
  h = T.adjust(**e)                               56 healthy responses of that plate;  y = T.signals(h): bursts (56, 7, times)
  d = T.damaged(G, plate_file, parts_file, **e)   healthy and recess part of a plate with a recess, G = dsm_glue_tool.Glue(...)

moves_mm: true centre minus planned centre (x, y). Receiver moved: value of the arriving waves at the new centre. Sender moved: reciprocity. Both: the two changes are added.
The recess part gets the glue but NOT the position errors: that part is left out (POSITION.md, limits).
"""
import json
import sys
from pathlib import Path

import numpy as np

from examples import dsm_glue_table as gt, dsm_move_table as mt, dsm_stage6 as s6

ALL = tuple(f'P{i}' for i in range(1, 9)); PAIRS = [(a, b) for a in ALL for b in ALL if a != b]; MAX_MM = .3; SMALL = Path('dataset510/glue/move_30um.npz'); EXAMPLE = Path('dataset510/glue/move_example.npz')


class HealthyTool:
    def __init__(self, healthy, moves=SMALL, table=None):
        self.h = dict(np.load(healthy)); self.M = mt.Move(moves); self.T = gt.Table(table); self.k = {a: s6.source_of(a) for a in ALL}
        if list(zip(self.h['transmitter'].tolist(), self.h['receiver'].tolist())) != PAIRS or not np.allclose(self.h['frequency_hz'], mt.F): raise ValueError('healthy file has other pairs or frequencies')
        self.X = {p: self._at(*p, (0., 0.)) for p in PAIRS}

    def _at(self, a, b, d_mm):
        """(2, nf): S0 and A0 part at receiver b moved by d_mm while a sends, from the stored senders P1 and P2 by the symmetry of the plate."""
        s, j = self.k[a]; q = next(x for x in ALL if np.allclose(s6.g_apply(j, s6.PZT8[x]), s6.PZT8[b])); return self.M.at(s, q, s6.OPS[j][0].T@np.asarray(d_mm, float)/1e3)

    def change(self, a, b, da, db):
        """(2, nf): change of the S0 and A0 part for sender a moved by da and receiver b moved by db (mm)."""
        o = np.zeros((2, len(mt.F)), complex)
        if np.any(db): o = o+self._at(a, b, db)-self.X[(a, b)]
        if np.any(da): o = o+self._at(b, a, da)-self.X[(b, a)]
        return o

    def adjust(self, moves_mm=None, um=None):
        d = {p: np.zeros(2) for p in ALL} | {p: np.asarray(v, float) for p, v in (moves_mm or {}).items()}; g = dict.fromkeys(ALL, 30.) | dict(um or {})
        if set(d) != set(ALL) or set(g) != set(ALL): raise ValueError('only P1-P8')
        if any(v.shape != (2,) or not np.isfinite(v).all() or np.hypot(*v) > MAX_MM+1e-9 for v in d.values()): raise ValueError(f'a move must be (x, y) in mm, at most {MAX_MM} mm long')
        s, r = ({p: getattr(self.T, w)(g[p]) for p in ALL} for w in ('send', 'receive')); H = np.array(self.h['response'], complex)
        for i, (a, b) in enumerate(PAIRS): f = s[a]*r[b]; H[i] += ((f-1)*self.X[(a, b)]+f*self.change(a, b, d[a], d[b])).sum(0)
        return dict(response_healthy=H.astype(np.complex64), pzt=np.array(ALL), glue_um=np.array([g[p] for p in ALL]), move_mm=np.stack([d[p] for p in ALL]), transmitter=self.h['transmitter'], receiver=self.h['receiver'], frequency_hz=mt.F, note='healthy signals only; recess signals belong to the planned positions')

    def draw(self, rng, limit_mm=.1, um=(10., 60.)):
        """Independent errors for every PZT of one real plate: x and y uniform in +-limit_mm, thickness uniform in um."""
        return dict(moves_mm={p: tuple(map(float, rng.uniform(-limit_mm, limit_mm, 2))) for p in ALL}, um={p: float(rng.uniform(*um)) for p in ALL})

    def damaged(self, glue, plate, parts, moves_mm, um):
        """As adjust(), plus the recess part of a plate file with this glue. Full signal of the damaged plate = healthy + recess part."""
        a = self.adjust(moves_mm, um); d = glue.adjust(plate, parts, um); return dict(a, response=d['response'], meta=d['meta'], note='healthy part: position errors and glue; recess part: glue only')

    def signals(self, a, key='response_healthy'):
        from examples import dsm_response as rs
        return rs.rebuild(a[key], *(self.h[x] for x in ('burst_filter', 'frequency_hz', 't', 'scale')))


def small_table(orders=5):
    """dataset510/glue/move_30um.npz: only the wave orders that matter for moves up to MAX_MM."""
    z = np.load(mt.TABLE); c = lambda x: x[:, x.shape[1]//2-orders:x.shape[1]//2+orders+1].astype(np.complex64); np.savez(SMALL, S0=c(z['S0']), A0=c(z['A0']), **{k: z[k] for k in ('transmitter', 'receiver', 'frequency_hz', 'runs')})


def make_example(healthy):
    """Input (healthy responses, 8 position errors, 8 thicknesses) and expected signals of three pairs in one small file."""
    h = np.load(healthy); keep = {k: h[k] for k in ('response', 'transmitter', 'receiver', 'frequency_hz', 'burst_hz', 'burst_filter', 't', 'scale')}; T = HealthyTool(healthy); e = T.draw(np.random.default_rng(20261226)); a = T.adjust(**e); i = [PAIRS.index(p) for p in (('P1', 'P2'), ('P3', 'P8'), ('P6', 'P4'))]
    np.savez(EXAMPLE, **keep, example_move_mm=a['move_mm'], example_glue_um=a['glue_um'], example_pairs=np.array(i), example_signals=T.signals(a)[i].astype(np.float32))


def example():
    z = np.load(EXAMPLE); T = HealthyTool(EXAMPLE); e = dict(moves_mm=dict(zip(ALL, z['example_move_mm'])), um=dict(zip(ALL, z['example_glue_um']))); a = T.adjust(**e); i = z['example_pairs']; y, y0, s = T.signals(a)[i], T.signals(T.adjust())[i], z['example_signals']; n = lambda x: np.linalg.norm(x, axis=-1); err = float((n(y-s)/n(s)).max())
    print('PZT, position error x y (mm), glue (um):'); [print(' ', p, *np.round(e['moves_mm'][p], 3), round(float(e['um'][p]), 1)) for p in ALL]
    for k, q in enumerate(i): print(' -> '.join(PAIRS[q]), 'change of the healthy signal per burst (%):', (100*n(y[k]-y0[k])/n(y0[k])).round(1).tolist())
    zero = float(np.abs(T.adjust()['response_healthy']-z['response']).max()/np.abs(z['response']).max()); ok = err <= 1e-4 and zero <= 1e-6; print(f'difference from the expected signals {err:.1e} (limit 1e-4), without errors {zero:.1e} (limit 1e-6)'); print('PASS' if ok else 'FAIL'); return ok


if __name__ == '__main__': sys.exit(0 if example() else 1)
