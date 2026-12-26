"""MADE-UP PLATES - ARTIFICIAL, NOT REALISTIC. Writes a dataset in the main program's format with the rehearsal's signal maker, to test commands, speed and memory.

  python -B -m rehearsal.made_up FOLDER [--plates 2000] [--seed 1] [--nine-shapes]       continues after a stop

About 60% of the plates have 8 senders, the others 1 to 4. One plate in 20 repeats the places of an earlier one with other sizes, turned or mirrored, so the split has something to find.
--nine-shapes: only the simulator's 9 defect shapes (20, 30, 40 mm wide, 0.75, 1.5, 2 mm deep), at most 2 defects, to test the shapes that only the final test sees."""
from functools import partial
import argparse
import time

import numpy as np

from reconstruction_ai.large.core import FREQ, Guard, KHZ, OPT, TX, load_settings, seed_of
from reconstruction_ai.large.store import LONG, Store, wave_speeds

from . import signals
from .plates import WORLD, layout
from .common import main

load_settings = partial(load_settings, **{'glue.on': False})          # these made-up and older plates have no glue parts


def layouts(n, seed):
    rng = np.random.default_rng(seed_of('made-up plates', seed)); out = []
    for i in range(n):
        if i > 20 and rng.random() < .05:
            c = np.array(out[int(rng.integers(len(out)))][0])[:, :2]-250
            for _ in range(rng.integers(4)): c = np.stack([c[:, 1], -c[:, 0]], 1)
            c = c*[rng.choice((-1, 1)), 1]+250; d = [(*p, float(rng.uniform(10, 25)), float(rng.uniform(.5, 2))) for p in c]
        else: d = layout(rng, int(rng.choice((1, 2, 3), p=(.4, .4, .2))))
        k = 8 if rng.random() < .6 else int(rng.integers(1, 5)); out.append(([list(map(float, q)) for q in d], sorted(rng.permutation(8)[:k].tolist())))
    return out


def nine_shapes(n, seed):
    rng = np.random.default_rng(seed_of('made-up plates with nine shapes', seed)); out = []
    while len(out) < n:
        k = int(rng.choice((1, 2), p=(.7, .3))); d = [[*p, float(rng.choice((20, 30, 40))), float(rng.choice((.75, 1.5, 2.)))] for p in (layout(rng, k) if rng.random() > .15 or not out else out[int(rng.integers(len(out)))][0]) for p in [list(map(float, p[:2]))]]
        if all(min(q[0], q[1], 500-q[0], 500-q[1]) > q[2]/2+30 and np.hypot(OPT.sensors[:, 0]-q[0], OPT.sensors[:, 1]-q[1]).min() > q[2]/2+8 for q in d) and (len(d) == 1 or np.hypot(d[0][0]-d[1][0], d[0][1]-d[1][1]) > (d[0][2]+d[1][2])/2+20): out.append((d, sorted(rng.permutation(8)[:8 if rng.random() < .6 else int(rng.integers(1, 5))].tolist())))
    return out


def make(folder, n, seed, nine=False):
    S = Store(folder); keep = signals.T
    with Guard(load_settings(), 'made-up plates') as g:
        signals.T = LONG
        try:
            M = signals.Maker(signals.load_fit()); H = M.healthy()[OPT.und].cpu().numpy(); t = time.time()
            if S.info is None: S.create('ARTIFICIAL - NOT REALISTIC', LONG, 'none', np.sqrt((H[:, :2000]**2).reshape(56, 5, 2000).mean((0, 2))), source=f'rehearsal.made_up, seed {seed}')
            S.add_healthy('made-up', H); v = wave_speeds()
            for i, (d, senders) in enumerate((nine_shapes if nine else layouts)(n, seed)):
                if f'made-up:{seed}-{i:04d}' in S.at: continue
                o = np.flatnonzero(np.isin(TX, senders)); S.add(f'made-up:{seed}-{i:04d}', d, o, M.change(d)[OPT.und[o]].cpu().numpy(), 'made-up', v); g.check()
                if i % 200 == 199: print(i+1, 'plates', round(time.time()-t), 's', flush=True)
        finally: signals.T = keep


if __name__ == '__main__': a = argparse.ArgumentParser(); a.add_argument('folder'); a.add_argument('--plates', type=int, default=2000); a.add_argument('--seed', type=int, default=1); a.add_argument('--nine-shapes', action='store_true'); v = a.parse_args(); main(lambda: make(v.folder, v.plates, v.seed, v.nine_shapes))
