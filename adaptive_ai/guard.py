"""Computer limits, checked between batches: RAM, GPU memory, other GPU jobs, and the total GPU-time budget."""
import json
import os
from pathlib import Path
import subprocess
import time

import psutil
import torch

from .setup import HERE

LEDGER = HERE/'results/gpu_ledger.jsonl'


class Stop(RuntimeError):
    """A planned stop. The caller saves what is finished; nothing is lowered or skipped silently."""


def used_seconds(path=LEDGER):
    return sum(json.loads(line)['seconds'] for line in path.read_text().splitlines()) if path.exists() else 0.


class Guard:
    """with Guard(cfg, 'name') as g: ... g.check() between batches. GPU time = the whole time the block is open."""

    def __init__(self, cfg, task, device='cuda', reserve=0., ledger=LEDGER):
        self.c = cfg['limits']; self.task = task; self.device = device; self.reserve = reserve; self.ledger = ledger
        self.peak_rss = self.peak_vram = self.peak_reserved = 0; self.min_free = 1e9; self.last = 0.; self.proc = psutil.Process(); self.status = 'completed'

    def __enter__(self):
        torch.set_num_threads(self.c['threads']); self.start = time.perf_counter(); self.before = used_seconds(self.ledger)
        if self.device == 'cuda':
            free, total = torch.cuda.mem_get_info(); self.other0 = (total-free)/2**20
            util = gpu_utilization()
            if self.other0 > 2500 or util > 60: raise Stop(f'GPU is busy: {self.other0:.0f} MiB used, {util}% load')
            # The CUDA context of this process is part of what later looks "used": measure it once.
            torch.zeros(1, device='cuda'); free, _ = torch.cuda.mem_get_info(); self.context = max(0., (total-free)/2**20-self.other0-torch.cuda.memory_reserved()/2**20)
            torch.cuda.set_per_process_memory_fraction(self.c['vram_mib']*2**20/total)
        self.check(force=True); return self

    def elapsed(self): return time.perf_counter()-self.start

    def left(self): return self.c['gpu_seconds']-self.reserve-self.before-self.elapsed()

    def check(self, force=False):
        now = time.perf_counter()
        if not force and now-self.last < .5: return
        self.last = now; rss = self.proc.memory_info().rss/2**20; free = psutil.virtual_memory().available/2**20
        self.peak_rss = max(self.peak_rss, rss); self.min_free = min(self.min_free, free)
        if rss > self.c['rss_mib']: raise Stop(f'this process uses {rss:.0f} MiB RAM')
        if free < self.c['free_ram_mib']: raise Stop(f'only {free:.0f} MiB system RAM free')
        if self.device == 'cuda':
            gfree, total = (v/2**20 for v in torch.cuda.mem_get_info()); mine = torch.cuda.memory_reserved()/2**20
            self.peak_vram = max(self.peak_vram, torch.cuda.max_memory_allocated()/2**20); self.peak_reserved = max(self.peak_reserved, mine+self.context)
            if mine+self.context > self.c['vram_mib']: raise Stop(f'this process uses {mine+self.context:.0f} MiB GPU memory')
            if gfree < self.c['free_vram_mib']: raise Stop(f'only {gfree:.0f} MiB GPU memory free')
            if total-gfree-mine-self.context > self.other0+self.c['other_gpu_mib']: raise Stop('another GPU job started')
            if self.left() < 0: raise Stop('GPU-time budget reached')

    def __exit__(self, kind, value, tb):
        if kind is not None: self.status = f'{kind.__name__}: {value}'[:300]
        if self.device == 'cuda':
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            row = dict(task=self.task, seconds=round(self.elapsed(), 1), status=self.status, finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                       peak_rss_mib=round(self.peak_rss), peak_vram_allocated_mib=round(self.peak_vram),
                       peak_vram_reserved_with_context_mib=round(self.peak_reserved), min_free_ram_mib=round(self.min_free), torch=torch.__version__)
            with self.ledger.open('a') as f: f.write(json.dumps(row)+'\n'); f.flush(); os.fsync(f.fileno())
        return False


def gpu_utilization():
    out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout
    return int(out.split()[0])
