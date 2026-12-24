"""Step 3: memory of the complete two-defect run (dsm_plate_timing two), stage by stage. Same objects in the same order; the wall operators are built
from few coarse frequencies (same stored size, far less time) and one bounce is applied, so the memory is that of the real run."""
import json
import sys

import numpy as np
import psutil

from examples import dsm_dataset_json as dj, dsm_full_method as fm, dsm_plate_fast as pf, dsm_plate_timing as pt


def size(o, seen=None):
    """Bytes of numpy arrays reachable from o."""
    seen = set() if seen is None else seen
    if id(o) in seen: return 0
    seen.add(id(o))
    if isinstance(o, np.memmap): return 0
    if isinstance(o, np.ndarray): return 0 if (o.base is not None and id(o.base) in seen) else (o.nbytes if o.base is None else size(o.base, seen) if isinstance(o.base, np.ndarray) else o.nbytes)
    if isinstance(o, dict): return sum(size(v, seen) for v in o.values())
    if isinstance(o, (list, tuple)): return sum(size(v, seen) for v in o)
    return sum(size(v, seen) for v in vars(o).values()) if hasattr(o, '__dict__') and not isinstance(o, type) else 0


if __name__ == '__main__':
    P = psutil.Process(); L = []; real = pf.Wall; init, app = real.__init__, real.apply; n = [0]

    def rec(k, **s):
        m = P.memory_info(); L.append(dict(stage=k, rss_gb=round(m.rss/2**30, 2), commit_gb=round(m.private/2**30, 2), peak_rss_gb=round(m.peak_wset/2**30, 2), peak_commit_gb=round(m.peak_pagefile/2**30, 2), free_gb=round(psutil.virtual_memory().available/2**30, 2), **s)); print(json.dumps(L[-1]), flush=True)
    d0 = fm.Dress.__init__

    def dress(self, *a, **k):
        f = sys._getframe(1).f_locals; rec('after fits', solver_tables_gb=round(size(f['plain'].P)/2**30, 2), fits_gb=round(size(f['fit'])/2**30, 2)); d0(self, *a, **k); rec('interaction ready', operators_gb=round(size(self.op)/2**30, 2))

    def winit(self, *a, **k): k['nodes'] = 8; init(self, *a, **k); n[0] += 1; rec(f'wall {n[0]} ready', wall_gb=round(size([self.conv, self.ch])/2**30, 2))

    def wapp(self, b): r = np.zeros_like(b); return r
    fm.Dress.__init__ = dress; real.__init__ = winit; real.apply = wapp
    fm.jdump = lambda *a, **k: None                                             # do not overwrite the real timing file
    try: pt.run('two')
    except Exception as e: print('ended:', repr(e))
    rec('end of first bounces'); dj.dump('S3_memory_before.json', L)
