"""Part C: recess table 20 x 2 mm (user change 2026-12-22: was 20 x 0.75, never started), sharp corner (nominal table mesh, as D40_d2), on the 1800 us grid (807 bins,
21.1-468.9 kHz). NEW module; uses dataset_step2_tables_queue.shape_task unchanged (C1 order rule, integrity record).

  python -m examples.dsm_table_d20 build [workers]
  python -m examples.dsm_table_d20 check            integrity summary + order tail
"""
import json
import sys
import time

import numpy as np

LABEL = '_g1800'


def build(workers=6):
    from examples import dsm_rw_walls as rw
    from examples.dataset_step2_tables_queue import shape_task
    F = rw.grid_freqs('g1800'); t0 = time.time()
    r = shape_task(20, 2., workers, orders=None, label=LABEL, freqs=F)
    print('table done', r, f'{time.time()-t0:.0f} s', flush=True)
    return r


def check():
    from examples.dataset_step2_fdtables import FDIR
    d = next(p for p in FDIR.glob(f'*D20_d2{LABEL}') if p.is_dir()); st = json.loads((d/'state.json').read_text())
    ords = sorted(int(k) for k in st['orders']); mx = st.get('max_entry_at_rule_frequency', {})
    top = max(mx.values()) if mx else float('nan')
    out = dict(tag=st['tag'], N=st.get('N'), orders=len(ords), n_freqs=len(st['freqs_hz']),
               max_residual=max(st['orders'][str(n)]['max_residual'] for n in ords),
               fallbacks=sum(st['orders'][str(n)]['fallbacks'] for n in ords),
               tail_rel={k: v/top for k, v in mx.items() if int(k) >= ords[-1]-3}, wall_s=st.get('shape_wall_s'))
    print(json.dumps(out, indent=1)); return out


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'check'
    if cmd == 'build': build(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    else: check()
