"""Many dataset plates in three stages, each job in its own process: walls (0.5 GB each), fits (1.3 GB), plates (1.45 GB).

run_jobs() keeps RESERVE_GB of RAM free at all times: a job starts only if its whole expected need fits beside what the running jobs may still take;
if free RAM falls below the reserve, the newest own job is ended and started again later. Only own processes are ever ended, by handle.
"""
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import psutil

from examples import dsm_dataset_plate as dp, dsm_ram as ram

NEED = dict(wall=.55, fit=1.4, plate1=.85, plate2=1.5); GB = 2.**30


def pt(q): return float(q['x']), float(q['y'])


def _job(kind, a, q):
    t = time.process_time(); w = time.time()
    try:
        if kind == 'wall': store, x, y = a; mat = dp.pf.Material(); L = dp.wall_limits(mat); dp.build_wall(mat, L, dp.wall_path(store, x, y, L), x, y); r = {}
        elif kind == 'fit': B = dp.Bench(fits=a[1]); B.fits(a[0], dp.pl.Clock()); r = {}
        else: name, D, folder, store, fits, rim = a; r = dp.make(dp.Bench(store, fits), name, D, folder, rim_pzt=rim); r.pop('signals', None)
        m = psutil.Process().memory_info(); q.put(dict(ok=True, cpu_s=time.process_time()-t, wall_s=time.time()-w, peak_gb=m.peak_wset/GB, result=r))
    except BaseException as e: q.put(dict(ok=False, error=f'{type(e).__name__}: {e}'))


def run_jobs(jobs, workers, log=print):
    """jobs [(kind, name, args)] -> {name: result}. A job that raises is reported, not repeated."""
    ctx = mp.get_context('spawn'); todo = list(jobs); run = []; out = {}; low = 99.; ended = 0; most = 0; t0 = time.time()
    while todo or run:
        for j in list(run):
            p, q, (kind, name, a) = j
            if not q.empty() or not p.is_alive():
                try: r = q.get(timeout=5)
                except Exception: r = dict(ok=False, error=f'process ended with code {p.exitcode}')
                p.join(30); run.remove(j); out[name] = r; log(f'{time.strftime("%H:%M:%S")} {len(out)}/{len(jobs)} {kind} {name} '+(f'{r["cpu_s"]:.0f} CPU-s, {r["peak_gb"]:.2f} GB' if r['ok'] else r['error']), flush=True)
        free = ram.free_gb(); low = min(low, free)
        if free < ram.RESERVE_GB and run: p, q, j = run.pop(); p.kill(); p.join(); todo.insert(0, j); ended += 1; log(f'free {free:.2f} GB: ended own job {j[1]}, runs again later', flush=True); time.sleep(5); continue
        grow = 0.
        for p, _, (kind, _, _) in run:
            try: grow += max(0., NEED[kind]-psutil.Process(p.pid).memory_info().rss/GB)
            except psutil.Error: pass
        if todo and len(run) < workers and free-grow-NEED[todo[0][0]] >= ram.RESERVE_GB: j = todo.pop(0); q = ctx.Queue(); p = ctx.Process(target=_job, args=(j[0], j[2], q)); p.start(); run.append((p, q, j)); most = max(most, len(run)); time.sleep(.3); continue
        time.sleep(.5)
    return out, dict(wall_s=time.time()-t0, cpu_s=sum(r.get('cpu_s', 0.) for r in out.values()), lowest_free_gb=low, ended=ended, most_workers=most, failed=[k for k, r in out.items() if not r['ok']])


def run(plates, folder, store=None, fits=None, workers=(8, 4, 4), log=print, rim_pzt=dp.RIM_PZT):
    """plates {name: [defects]}: missing walls, missing fits, then the plates. Returns (records, timing of the stages)."""
    store = Path(store or dp.OUT/'walls40'); store.mkdir(parents=True, exist_ok=True); fits = Path(fits or dp.OUT/'fits'); L = dp.wall_limits(dp.pf.Material()); W = {}; F = {}; T = {}
    for D in plates.values():
        dp.check_plate(D, rim_pzt)
        for a in D:
            F[pt(a)] = 1
            for b in D: W[dp.wall_class(pt(a), pt(b))[1:]] = 1
    jobs = [('wall', f'{x}->{y}', (store, x, y)) for x, y in W if not dp.wall_path(store, x, y, L).exists()]; _, T['walls'] = run_jobs(jobs, workers[0], log); T['walls'].update(built=len(jobs), needed=len(W))
    jobs = [('fit', f'{x}', (x, fits)) for x in F if not (fits/f'x{x[0]:g}_y{x[1]:g}.npy').exists()]; _, T['fits'] = run_jobs(jobs, workers[1], log); T['fits'].update(built=len(jobs), needed=len(F))
    out, T['plates'] = run_jobs([(f'plate{len(D)}', n, (n, D, folder, store, fits, rim_pzt)) for n, D in plates.items()], workers[2], log); return out, T
