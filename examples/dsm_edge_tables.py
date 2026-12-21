"""Tabulate the free-edge reflection R(kt) at every assembly bin (DSM stage 4d) -> outputs/dsm/edge/R_<bin>.npz.
  python -m examples.dsm_edge_tables [start stop]
"""
import sys
import time
from pathlib import Path

import numpy as np

from examples.dsm_stage1 import DT0
from traxis import dsm_edge as de, dsm_method as dmm

OUT = Path('outputs/dsm/edge'); BINS = np.arange(19, 423)/900e-6

if __name__ == '__main__':
    a = sys.argv[1:]; lo, hi = (int(a[0]), int(a[1])) if len(a) == 2 else (0, len(BINS))
    OUT.mkdir(parents=True, exist_ok=True); pc = dmm.plate_cells(); cell = de.EdgeCell(pc); t0 = time.time()
    for b in range(lo, hi):
        p = OUT/f'R_{b:03d}.npz'
        if p.exists(): continue
        tab = de.tabulate(pc, BINS[b], DT0, cell); np.savez(p, **tab)
        print(f'bin {b} {BINS[b]/1e3:.1f} kHz: power balance max {np.nanmax(tab["power"]):.1e}, missing {int(np.isnan(tab["R"][:, 0, 0]).sum())}, {time.time()-t0:.0f} s', flush=True)
