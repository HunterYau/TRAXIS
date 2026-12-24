"""One sharp-corner recess table on the 1800 us grid (807 bins, 21.1-468.9 kHz), as D20_d2_g1800 (examples.dsm_table_d20): same table mesh rules, C1
order rule and integrity record. Resumes per order after an interruption.

  python -m examples.dsm_table_build build D_mm depth_mm [workers]
  python -m examples.dsm_table_build check D_mm depth_mm
"""
import json
import sys
import time

import numpy as np

LABEL = '_g1800'


def low_priority():
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)      # below normal; workers inherit it


def build(D, d, workers=6):
    from examples import dsm_rw_walls as rw
    from examples.dataset_step2_tables_queue import shape_task
    low_priority(); t0 = time.time(); r = shape_task(D, d, workers, orders=None, label=LABEL, freqs=rw.grid_freqs('g1800')); print('table done', r, f'{time.time()-t0:.0f} s', flush=True); return r


def check(D, d):
    from examples.dataset_step2_fdtables import FDIR
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_tables_queue import load_T
    t = tag(D, d)+LABEL; st, T1 = load_T(t); s = json.loads((FDIR/t/'state.json').read_text()); o = sorted(int(k) for k in s['orders']); mx = s.get('max_entry_at_rule_frequency', {}); top = max(mx.values()) if mx else float('nan')
    out = dict(tag=s['tag'], N=s.get('N'), orders=len(o), n_freqs=len(s['freqs_hz']), max_residual=max(s['orders'][str(n)]['max_residual'] for n in o), fallbacks=sum(s['orders'][str(n)]['fallbacks'] for n in o),
               tail_rel={k: v/top for k, v in mx.items() if int(k) >= o[-1]-3}, wall_s=s.get('shape_wall_s'))
    print(json.dumps(out, indent=1)); return out


if __name__ == '__main__':
    c, D, d, *w = sys.argv[1:]
    if c == 'build': build(int(D), float(d), int(w[0]) if w else 6)
    else: check(int(D), float(d))
