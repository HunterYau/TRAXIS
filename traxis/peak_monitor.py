"""Sampled peak host RAM and GPU memory during a run (background thread).

Records, every ``interval_s``: process RSS (psutil), the CuPy default pool's total bytes, and the
device-wide used memory (cudaMemGetInfo: total - free, includes other processes and the display).
Use as a context manager; ``peaks()`` returns the maxima in bytes, plus (Windows) the process-lifetime
peak working set, which also covers work done before the monitor started (e.g. mesh building).
"""
import threading

import psutil


class PeakMonitor:
    def __init__(self, interval_s=.05):
        self.interval_s = interval_s; self._stop = threading.Event(); self.samples = 0
        self.rss = self.pool = self.device_used = 0

    def _sample(self):
        import cupy as cp
        self.rss = max(self.rss, psutil.Process().memory_info().rss)
        self.pool = max(self.pool, cp.get_default_memory_pool().total_bytes())
        free, total = cp.cuda.runtime.memGetInfo(); self.device_used = max(self.device_used, total-free)
        self.samples += 1

    def _loop(self):
        while not self._stop.wait(self.interval_s):
            try: self._sample()
            except Exception: pass

    def __enter__(self):
        self._sample(); self._t = threading.Thread(target=self._loop, daemon=True); self._t.start(); return self

    def __exit__(self, *exc):
        self._stop.set(); self._t.join(); self._sample()

    def peaks(self):
        mi = psutil.Process().memory_info()
        return dict(peak_rss_bytes=int(self.rss), process_lifetime_peak_bytes=int(getattr(mi, 'peak_wset', 0)),
                    peak_cupy_pool_bytes=int(self.pool),
                    peak_device_used_bytes=int(self.device_used), samples=self.samples)
