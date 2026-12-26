"""Free-memory rule (user, 2026-12-24): at least 3 GB of RAM stays free for other programs; checked before every job."""
import time

import psutil

RESERVE_GB = 3.


def free_gb(): return psutil.virtual_memory().available/2**30


def peak_gb():
    """Largest memory of this process so far: peak working set on Windows, ru_maxrss (KiB) on Linux."""
    m = psutil.Process().memory_info()
    if hasattr(m, 'peak_wset'): return m.peak_wset/2**30
    import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20


def workers(per_worker_gb, want, main_gb=0.):
    """Largest number of workers (<= want) that keeps the reserve; 0 if none fits."""
    return max(0, min(want, int((free_gb()-RESERVE_GB-main_gb)//per_worker_gb)))


def wait(need_gb, what, poll_s=20, max_h=12.):
    """Returns once need_gb + reserve are free."""
    t = time.time(); said = False
    while free_gb() < need_gb+RESERVE_GB:
        if not said: print(f'{time.strftime("%H:%M:%S")} waiting for memory: {what} needs {need_gb:.1f} + {RESERVE_GB:.0f} GB, free {free_gb():.2f}', flush=True); said = True
        if time.time()-t > max_h*3600: raise MemoryError(f'{what}: not enough free memory for {max_h} h')
        time.sleep(poll_s)
    if said: print(f'{time.strftime("%H:%M:%S")} go on: {what}, free {free_gb():.2f} GB', flush=True)
