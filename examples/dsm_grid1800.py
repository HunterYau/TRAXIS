"""1800 us reference grid for the full-window check R2 (docs/dsm-stage6-ray-walls-protocol.md, user approval 2026-12-21):
recess-table D40_d2 at the 1800 us mid-bins in 25-320 kHz (label _mid1800), and P1 map fits at those bins (never written to the
900 us fit cache: the fit cache tag does not carry the bins). NEW module."""
import sys
import time
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da

LO, HI = 25e3, 320e3; LABEL = '_mid1800'
FITDIR = Path('outputs/dsm/fits_mid1800')


def mid_bins():
    k = np.arange(1, 2*500, 2); f = k/1800e-6; return f[(f >= LO) & (f <= HI)]


def build_table(workers=8):
    from examples.dataset_step2_tables_queue import shape_task
    t0 = time.time(); r = shape_task(40, 2., workers, orders=list(range(35)), label=LABEL, freqs=mid_bins())
    print('table done', r, f'{time.time()-t0:.0f} s', flush=True)


if __name__ == '__main__':
    {'table': lambda: build_table(int(sys.argv[2]) if len(sys.argv) > 2 else 8)}[sys.argv[1]]()
