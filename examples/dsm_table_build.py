"""One sharp-corner recess table on the 1800 us grid (807 bins, 21.1-468.9 kHz), as D20_d2_g1800 (examples.dsm_table_d20): same table mesh rules, C1
order rule and integrity record. Resumes per order after an interruption.

  python -m examples.dsm_table_build build D_mm depth_mm [workers]
  python -m examples.dsm_table_build check D_mm depth_mm
  python -m examples.dsm_table_build compare D_mm depth_mm      a table built again against the stored one of the data folder; changes nothing
  python -m examples.dsm_table_build install D_mm depth_mm      a finished, checked table into the data folder, in the form the plates use
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

LABEL = '_g1800'; PAUSE = Path('outputs/dsm/PAUSE_CPU')


def low_priority():
    if sys.platform != 'win32':
        import os
        return os.nice(10)
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)      # below normal; workers inherit it


class LowMemory(RuntimeError): pass


def _dt(*a):
    from traxis import axisym_harmonic as ax
    return ax.stable_dt(*a)


def dt_in_child(*a):
    """axisym_harmonic.stable_dt (the only GPU step of a table) in a short process, so that no GPU memory stays reserved during the build."""
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(1) as P:
        try: return P.apply_async(_dt, a).get(300)
        except mp.TimeoutError: raise LowMemory('time step')


def watch(seconds=3):
    """Constant check: less than 3 GB free for `seconds` in a row -> this build's own worker processes are ended (the order in progress is repeated later)."""
    import threading

    import psutil

    from examples import dsm_ram as ram

    def go():
        low = 0
        while True:
            time.sleep(1); low = low+1 if ram.free_gb() < ram.RESERVE_GB else 0
            if low >= seconds:
                k = [c for c in psutil.Process().children(recursive=True) if 'python' in c.name().lower()]
                if k: print(f'{time.strftime("%H:%M:%S")} free RAM {ram.free_gb():.2f} GB: ending {len(k)} own workers', flush=True)
                for c in k:
                    try: c.kill()
                    except psutil.Error: pass
                low = 0
    threading.Thread(target=go, daemon=True).start()


def build(D, d, workers=3, worker_gb=.6, main_gb=1.):
    """Resumable. Before every order: if less than 3 GB is free, the workers are closed (memory released) and the build waits."""
    from examples import dataset_step2_fdtables as ft, dsm_ram as ram, dsm_rw_walls as rw
    from traxis import axisym_fd as fd, axisym_harmonic as ax
    from examples.dataset_step2_tables_queue import shape_task
    low_priority(); t0 = time.time(); run_order = ft.FDShape.run_order; now = [workers, 0]; layout = fd.layout_for

    def layout_for(nnz, requested): W, T = layout(nnz, requested); now[:] = [W, 0]; return W, T
    fd.layout_for = layout_for; ax.stable_dt = dt_in_child

    def guarded(self, n):
        if (self.fdir/f'n{n}.npz').exists(): return run_order(self, n)
        more = now[1] >= 2 and now[0] < workers and ram.free_gb() > ram.RESERVE_GB+2*worker_gb and fd.available_commit() > 4e9     # room for another worker, judged with the present ones loaded
        if ram.free_gb() < ram.RESERVE_GB or PAUSE.exists() or more: raise LowMemory(n)
        r = run_order(self, n); now[1] += 1; return r
    ft.FDShape.run_order = guarded
    from concurrent.futures.process import BrokenProcessPool
    watch()
    while True:
        while PAUSE.exists(): time.sleep(5)                                              # set while a plate run builds its mesh
        ram.wait(main_gb+worker_gb, f'table {D} x {d}'); w = max(1, ram.workers(worker_gb, workers, main_gb)); print(f'{time.strftime("%H:%M:%S")} {w} workers, free {ram.free_gb():.2f} GB', flush=True)
        try: r = shape_task(D, d, w, orders=None, label=LABEL, freqs=rw.grid_freqs('g1800')); break
        except (LowMemory, BrokenProcessPool) as e: print(f'{time.strftime("%H:%M:%S")} workers closed before order {e} (memory short, pause, or room for one more): free {ram.free_gb():.2f} GB', flush=True); import gc; gc.collect(); time.sleep(8)
    print('table done', r, f'{time.time()-t0:.0f} s', flush=True); return r


def check(D, d):
    from examples.dataset_step2_fdtables import FDIR
    from examples.dataset_step2_tables import tag
    from examples.dataset_step2_tables_queue import load_T
    t = tag(D, d)+LABEL; st, T1 = load_T(t); s = json.loads((FDIR/t/'state.json').read_text()); o = sorted(int(k) for k in s['orders']); mx = s.get('max_entry_at_rule_frequency', {}); top = max(mx.values()) if mx else float('nan')
    out = dict(tag=s['tag'], N=s.get('N'), orders=len(o), n_freqs=len(s['freqs_hz']), max_residual=max(s['orders'][str(n)]['max_residual'] for n in o), fallbacks=sum(s['orders'][str(n)]['fallbacks'] for n in o),
               tail_rel={k: v/top for k, v in mx.items() if int(k) >= o[-1]-3}, wall_s=s.get('shape_wall_s'))
    print(json.dumps(out, indent=1)); return out


def compare(D, d):
    """Largest difference to the stored table, relative to the largest entry of the stored table."""
    from examples import dsm_dataset_plate as dp, dsm_sim30_cmp as sc
    p = dp.table_path(D, d)
    if not p.exists(): raise SystemExit(f'no stored table {p}')
    T = sc._generic(D, d); S = np.load(p)['T']; e = float(np.abs(T-S).max()/np.abs(S).max()); print(json.dumps(dict(table=p.name, largest_difference=e, shape=list(S.shape)))); return e


def install(D, d):
    from examples import dsm_dataset_plate as dp
    if (D, d) not in dp.NEW_SIZES: raise SystemExit(f'{D} x {d} is not one of the new sizes {dp.NEW_SIZES}')
    if dp.table_path(D, d).exists(): raise SystemExit('already there: stored tables are never overwritten')
    c = check(D, d)
    if c['N'] is None or not c['max_residual'] <= 1e-9 or not np.isfinite(list(c['tail_rel'].values())).all(): raise SystemExit('table not complete or not accurate enough: not installed')
    T, n = dp.table(D, d); print(f'installed {dp.table_path(D, d)}: {T.shape}, orders up to {int(n.max())}')


if __name__ == '__main__':
    c, D, d, *w = sys.argv[1:]; D = int(float(D)) if float(D).is_integer() else float(D)          # 22.5 stays 22.5; 20 stays 20 (file names)
    if c == 'build': build(D, float(d), int(w[0]) if w else 3)
    else: dict(check=check, compare=compare, install=install)[c](D, float(d))
