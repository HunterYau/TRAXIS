"""Paths, settings, limits and small helpers shared by all steps."""
import copy
import ctypes
import json
import os
from pathlib import Path
import sys
import time

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import numpy as np
import torch

import adaptive_ai
import reconstruction_ai
from adaptive_ai.guard import Guard as _Guard, Stop
from adaptive_ai.setup import build_options, load_config, seed_of

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; RESULTS = HERE/'results'; OUT = Path('E:/TRAXIS Project Outputs/two-ai-rehearsal')
PHYSICS = OUT/'physics-simulated/five-plates/manifest.json'; FROZEN = RESULTS/'frozen.json'
DT = 2e-7; T = 2000; KHZ = (100, 150, 200, 250, 300)
for m in (adaptive_ai, reconstruction_ai):
    if not Path(m.__file__).resolve().is_relative_to(ROOT): raise RuntimeError(f'{m.__name__} comes from another folder: {m.__file__}')


def settings():
    """The adaptive AI's own settings with this rehearsal's targets and limits. Score weights and matching rules stay untouched."""
    c = copy.deepcopy(load_config()); c['targets'] = dict(location_mm=3., diameter_fraction=.1, diameter_mm=0., depth_mm=.2); c['limits'].update(gpu_seconds=36000., threads=2, rss_mib=2500, free_ram_mib=1024, vram_mib=6656); return c


CFG = settings(); OPT = build_options(CFG)


class Guard(_Guard):
    """The adaptive AI's limit checks with this rehearsal's own GPU-time ledger, at the lowest CPU priority."""

    def __init__(self, task, **k):
        if sys.platform == 'win32': h = ctypes.windll.kernel32; h.GetCurrentProcess.restype = ctypes.c_void_p; h.SetPriorityClass(ctypes.c_void_p(h.GetCurrentProcess()), 0x40)
        super().__init__(CFG, task, ledger=RESULTS/'gpu_ledger.jsonl', **k)


def main(run):
    """Exit code 75 = planned stop: finished parts are saved, run the same command again."""
    try: run()
    except Stop as e: print('STOPPED:', e, '- finished parts are saved; run the same command again', flush=True); raise SystemExit(75)


def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); t = path.with_suffix('.tmp'); t.write_text(json.dumps(value, indent=1, allow_nan=False, default=plain), encoding='utf-8'); os.replace(t, path)


def plain(v): return v.tolist() if hasattr(v, 'tolist') else str(v)


def clean(v):
    """NaN means "not measurable" and becomes null in the files."""
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, (np.ndarray, torch.Tensor)): return clean(v.tolist())
    if isinstance(v, (float, np.floating)): return None if not np.isfinite(v) else round(float(v), 6)
    return v.item() if isinstance(v, np.generic) else v


def save_torch(path, obj): path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); t = path.with_suffix('.tmp'); torch.save(obj, t); os.replace(t, path)


def scale_table(scale):
    """[5, 2] tensor: full-signal and change scale per frequency, from the loader's own scale record."""
    from reconstruction_ai.data import scale_factors
    return torch.tensor([scale_factors(scale, f*1000.) for f in KHZ], dtype=torch.float64)


def scaled(raw, base, freq, table):
    """Torch version of reconstruction_ai.data.scale_channels: raw [M, T], base [M, T] or None, freq index [M] -> [M, 2, T].
    base None = no healthy recording: the change channel is empty and the caller sets the baseline flag to 0."""
    t = table.to(raw.device, raw.dtype)[freq]; return torch.stack([raw/t[:, :1], (raw-base)/t[:, 1:] if base is not None else torch.zeros_like(raw)], 1)


def sealed_ok():
    if not FROZEN.exists(): raise PermissionError('S1, S2 and S1S3 stay unseen until everything is frozen (results/frozen.json)')


def now(): return time.strftime('%Y-%m-%d %H:%M:%S')
