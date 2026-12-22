"""Plate, sensors, the 280 measurement options, their geometry, and the 8 rotations/flips of the square plate."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_config(path=None):
    return json.loads(Path(path or HERE/'configs/default.json').read_text(encoding='utf-8'))


def seed_of(*parts):
    """Stable seed from names, so every method and rerun gets the same plates, noise and random choices."""
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8], 'little') >> 1


@dataclass(frozen=True)
class Options:
    """All directed options. `und` numbers the 140 options without direction; `pair` the 28 sensor pairs."""
    tx: np.ndarray
    rx: np.ndarray
    freq: np.ndarray       # frequency index
    und: np.ndarray
    pair: np.ndarray
    reverse: np.ndarray    # option number of the reverse
    sensors: np.ndarray    # mm
    khz: np.ndarray

    @property
    def n(self): return len(self.tx)

    def name(self, o): return f'P{self.tx[o]+1}>P{self.rx[o]+1}@{self.khz[self.freq[o]]:g}'

    def available(self, missing_sensors=(), missing_options=()):
        bad = np.isin(self.tx, list(missing_sensors)) | np.isin(self.rx, list(missing_sensors))
        bad[list(missing_options)] = True
        return ~bad


def build_options(cfg):
    s = np.asarray(cfg['setup']['sensors_mm'], float); khz = np.asarray(cfg['setup']['frequencies_khz'], float); n = len(s); nf = len(khz)
    pairs = {(a, b): i for i, (a, b) in enumerate((a, b) for a in range(n) for b in range(a+1, n))}
    rows = [(a, b, f) for a in range(n) for b in range(n) if a != b for f in range(nf)]
    where = {r: i for i, r in enumerate(rows)}; t = np.asarray(rows)
    pair = np.array([pairs[min(a, b), max(a, b)] for a, b, _ in rows])
    return Options(t[:, 0], t[:, 1], t[:, 2], pair*nf+t[:, 2], pair, np.array([where[b, a, f] for a, b, f in rows]), s, khz)


def und_table(opt):
    """(pair, frequency) sensors for the undirected options, in `und` order: a, b, f arrays of length 140."""
    first = np.array([np.flatnonzero(opt.und == u)[0] for u in range(opt.und.max()+1)])
    return opt.tx[first], opt.rx[first], opt.freq[first]


def grid_mm(size, plate=500.):
    line = (np.arange(size)+.5)*plate/size
    y, x = np.meshgrid(line, line, indexing='ij')
    return np.stack([x, y], -1)            # [row=y, column=x], as in reconstruction_ai


def symmetries(opt, plate=500.):
    """The 8 rotations/flips: list of (k quarter turns, flip, option permutation). A state's option o becomes perm[o].

    Map operation: m -> rot90(m, k) then flip along x if `flip`. Only valid while the sensor layout maps onto itself."""
    out = []; where = {(a, b, f): i for i, (a, b, f) in enumerate(zip(opt.tx, opt.rx, opt.freq))}
    for k in range(4):
        for flip in (False, True):
            p = opt.sensors-plate/2
            for _ in range(k): p = np.stack([p[:, 1], -p[:, 0]], 1)     # torch.rot90(m, 1, (-2, -1)) with row = y: (x, y) -> (y, -x)
            if flip: p = p*[-1, 1]
            d = np.linalg.norm(p[:, None]+plate/2-opt.sensors[None], axis=-1); to = d.argmin(1)
            if d.min(1).max() > 1e-6 or len(set(to)) != len(to): raise ValueError('sensor layout is not symmetric: rotations and flips are not allowed')
            out.append((k, flip, np.array([where[to[a], to[b], f] for a, b, f in zip(opt.tx, opt.rx, opt.freq)])))
    return out
