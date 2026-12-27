"""Settings, limits, sensor layout and small helpers shared by all steps."""
import copy
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import numpy as np
import torch

from adaptive_ai.guard import Guard as _Guard, Stop
from adaptive_ai.setup import build_options, load_config, seed_of

HERE = Path(__file__).resolve().parent; RESULTS = HERE/'results'; GROUPS = 'ABCDE'
PARTS = ('reconstruction_training', 'reconstruction_checking', 'adaptive_training', 'adaptive_checking', 'final_test')
MODES = ('other plate', 'none', 'same plate'); DT = 2e-7; T = 2000; KHZ = (100, 150, 200, 250, 300); PLATE = 500.; THICK = 3.175


def score_settings():
    """The adaptive AI's own score with the agreed targets: centre 3 mm, diameter 10%, depth 0.2 mm (and Dice 0.80, see score.py)."""
    c = copy.deepcopy(load_config()); c['targets'] = dict(location_mm=3., diameter_fraction=.1, diameter_mm=0., depth_mm=.2); return c


CFG = score_settings(); OPT = build_options(CFG); TX, RX, FREQ = OPT.tx, OPT.rx, OPT.freq
WHERE = {(int(a), int(b), KHZ[f]): i for i, (a, b, f) in enumerate(zip(TX, RX, FREQ))}          # (sender, receiver, kHz) -> number of the recording


def load_settings(path=None, **changes):
    """settings.json. changes: 'training.steps': 100 and so on."""
    s = json.loads(Path(path or HERE/'settings.json').read_text(encoding='utf-8'))
    if changes.get('glue.on', s['glue']['on']) is False: changes = {**s['glue']['if_off'], **changes}
    for k, v in changes.items():
        d = s; *way, last = k.split('.')
        for w in way: d = d[w]
        if last not in d: raise KeyError(f'unknown setting {k}')
        d[last] = v
    e = s['every_example']; c, d = s['C'], s['D']; room = 1-e['free_of_C_and_D']
    if e['free_of_C_and_D'] < 1/3: raise ValueError('at least a third of the examples must stay free of C and D')
    if max(c['share_of_examples'], d['blocked_recordings'], d['missing_pzt'], d['missing_frequency'], d['broken_examples']) > room+1e-9: raise ValueError(f'a share in C or D is larger than the {room:.0%} of examples that may have them')
    if not 1 <= s['E']['most_repeats_of_missed_types'] <= 3: raise ValueError('a defect type may be shown at most 3 times as often')
    a, l = s['always_on'], s['lining_up']
    if a['temperature'] > l['largest_change'] or a['trigger_us']+3*a['recording_timing_us'] > l['largest_trigger_us']: raise ValueError('temperature, trigger or timing is larger than lining_up can correct')
    if s['healthy_scan']['mode'] not in MODES: raise ValueError(f'healthy_scan.mode: one of {MODES}')
    if s['lining_up']['method'] not in ('stretch', 'two_waves'): raise ValueError('lining_up.method: stretch or two_waves')
    return s


def need_always_on(settings):
    """The trial and the final training always use temperature and trigger differences."""
    a = settings.get('always_on', {})
    if not (a.get('temperature', 0) > 0 and a.get('trigger_us', 0) > 0): raise SystemExit('temperature and trigger must be on (always_on in settings.json); frozen settings from an older version need a new trial')


def switched(settings, on):
    """The same settings with exactly these groups switched on, for example 'BC'."""
    s = copy.deepcopy(settings); s['switches'] = {g: g in on for g in GROUPS}; return s


def places(settings):
    """All folders and files of the large dataset, from the one setting data_folder."""
    d = Path(settings['data_folder']); return dict(plates=d/'TRAXIS-dataset', extras=d/'TRAXIS-extras', parts=d/'TRAXIS-extras/glue_parts', unseen=d/settings['unseen_sizes']['folder'], healthy=[d/'TRAXIS-extras/shared/healthy_response.npz', d/'TRAXIS-dataset/shared/healthy_response.npz', d/'TRAXIS-dataset/healthy_response.npz', d/'TRAXIS-extras/healthy_response.npz'], work=d/'TRAXIS-ai', dataset=d/'TRAXIS-ai/plates')


def frozen_file(folder): return Path(folder)/'frozen_settings.json'


class Guard(_Guard):
    """The adaptive AI's limit checks (RAM, GPU memory, other GPU jobs, GPU hours) with this work's own ledger, at the lowest CPU priority."""

    def __init__(self, settings, task, ledger=None):
        if sys.platform == 'win32': k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x40)
        l = dict(settings['limits']); big = l.pop('large_gpu', None)
        if big and torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= big['from_vram_gib']*2**30: l.update(big)
        l['gpu_seconds'] = l.pop('gpu_hours')*3600.; super().__init__(dict(limits=l), task, ledger=Path(ledger) if ledger else RESULTS/'gpu_ledger.jsonl')

    def check(self, force=False):
        if self.device == 'cuda' and torch.cuda.memory_reserved() > 4.6*2**30: torch.cuda.empty_cache()                  # give unused, scattered memory back
        super().check(force)


def give_back_memory():
    """Lets Windows take back the parts of this program's memory that are not in use (mostly start-up data)."""
    if sys.platform != 'win32': return
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]; k.SetProcessWorkingSetSize(k.GetCurrentProcess(), ctypes.c_size_t(-1).value, ctypes.c_size_t(-1).value)


def plain(v): return v.tolist() if hasattr(v, 'tolist') else str(v)


def clean(v):
    """NaN means "not measurable" and becomes null in the files."""
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, (np.ndarray, torch.Tensor)): return clean(v.tolist())
    if isinstance(v, (float, np.floating)): return None if not np.isfinite(v) else round(float(v), 6)
    return v.item() if isinstance(v, np.generic) else v


def _replace(path, write):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); t = path.with_name(path.name+'.tmp'); write(t); os.replace(t, path)


def save_json(path, value): _replace(path, lambda t: t.write_text(json.dumps(clean(value), indent=1, allow_nan=False, default=plain), encoding='utf-8'))


def save_torch(path, value): _replace(path, lambda t: torch.save(value, t))


def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(*parts): return hashlib.sha256(json.dumps(parts, sort_keys=True, default=plain).encode()).hexdigest()[:16]


def now(): return time.strftime('%Y-%m-%d %H:%M:%S')
