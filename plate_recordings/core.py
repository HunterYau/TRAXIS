"""Burst, splitting, maps and file helpers. numpy only; one CPU thread at the lowest Windows priority."""
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import numpy as np

HERE = Path(__file__).resolve().parent
IDS = [f'P{i}' for i in range(1, 9)]


def stay_out_of_the_way():
    """Idle priority: Windows gives this process CPU time only when nothing else wants it."""
    if sys.platform == 'win32':
        k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x40): raise OSError('could not lower the priority')


def load_config(path=None): return json.loads(Path(path or HERE/'config.json').read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- burst and splitting
def burst(t, f, cycles=5, volts=1.):
    """Real tone burst [V]: sine at f under a Hann window, starts at t = 0, zero outside 0..cycles/f. Same formula as the simulator project."""
    t = np.asarray(t, float); T = cycles/f
    return np.where((t >= 0) & (t <= T), volts*np.sin(np.pi*t/T)**2*np.sin(2*np.pi*f*t), 0.)


def split(pulse_response, dt, f, times, cycles=5, volts=1.):
    """Signal [V] at `times` for the tone burst, from the answer to a 1 V pulse.

    pulse_response[k] is the voltage at (k+1)*dt after a pulse of 1 V lasting one step at t = 0 (the simulator's convention).
    A burst is a row of small pulses, so its answer is the same row of shifted, scaled pulse answers added up:
        y(t) = sum_k pulse_response[k] * burst(t - (k+1)*dt)
    `times` need not lie on the simulator's grid: the burst formula is evaluated exactly, nothing is interpolated.
    Refuses times later than the run, so nothing is ever padded."""
    h = np.asarray(pulse_response, float); one = h.ndim == 1; h = h[:, None] if one else h; times = np.asarray(times, float); n = len(h)
    if not np.isfinite(h).all(): raise ValueError('the run contains invalid numbers')
    if times.max() > n*dt*(1+1e-12): raise ValueError(f'run is only {n*dt*1e6:.1f} us long; {times.max()*1e6:.1f} us was asked for. Nothing is padded.')
    out = np.zeros((len(times), h.shape[1])); T = cycles/f
    for j, t in enumerate(times):
        a = max(0, int(np.ceil((t-T)/dt))-2); b = min(n, int(np.floor(t/dt))+1)
        if b > a: out[j] = burst(t-(np.arange(a, b)+1)*dt, f, cycles, volts) @ h[a:b]
    return out[:, 0] if one else out


def voltage_label(cfg):
    """The one text used everywhere for the voltage."""
    b = cfg['burst']; return f"{'real drive voltage' if b['voltage_is_real'] else 'normalized to'} {b['voltage_peak_v']:g} V peak"


def times_of(cfg):
    r = cfg['recording']; n = int(round(r['length_s']/r['dt_s']))
    if abs(n*r['dt_s']-r['length_s']) > 1e-12: raise ValueError('length must be a whole number of steps')
    return np.arange(n)*r['dt_s']


# ---------------------------------------------------------------- maps
def maps(plate_m, defects, size):
    """Maps [y, x], row 0 at y = 0. A cell belongs to a defect if its centre is inside the circle. Depth = removed thickness in mm."""
    x = (np.arange(size)+.5)*plate_m[0]/size; y = (np.arange(size)+.5)*plate_m[1]/size; X, Y = np.meshgrid(x, y)
    m = dict(depth_mm=np.zeros((size, size), np.float32), footprint=np.zeros((size, size), np.float32), center=np.zeros((size, size), np.float32), instance_id=np.zeros((size, size), np.float32))
    for i, d in enumerate(defects, 1):
        c, R = d['center_m'], d['diameter_m']/2; inside = np.hypot(X-c[0], Y-c[1]) <= R
        if (m['footprint'][inside] > 0).any(): raise ValueError('defects overlap')
        if d['depth_m'] >= plate_m[2]: raise ValueError('defect deeper than the plate')
        m['depth_mm'][inside] = d['depth_m']*1e3; m['footprint'][inside] = 1; m['instance_id'][inside] = i
        m['center'][min(size-1, int(c[1]/plate_m[1]*size)), min(size-1, int(c[0]/plate_m[0]*size))] = 1
    return m


# ---------------------------------------------------------------- runs
def read_run(folder):
    """One finished run. Checks the simulator's own result file, checksum and basic layout; never changes anything."""
    folder = Path(folder); result = json.loads((folder/'result.json').read_text()); f = folder/'records.npz'
    if not (result.get('completed') and result.get('accepted')): raise ValueError(f'{folder.name}: not finished or not accepted')
    digest = sha(f)
    if digest != result['files']['records.npz']['sha256']: raise ValueError(f'{folder.name}: checksum differs from the simulator\'s own record')
    with np.load(f, allow_pickle=False) as z: volt = z['volt']; dt = float(z['dt']); meta = json.loads(str(z['meta']))
    c = meta['config']
    if meta['ids'] != IDS or volt.shape[1] != 8 or not np.isfinite(volt).all(): raise ValueError(f'{folder.name}: unexpected channels')
    if c['source']['amplitude_v'] != 1. or 'unit impulse' not in c['source']['waveform'] or 'slot k = V at t = (k+1) dt' not in meta['record_convention']: raise ValueError(f'{folder.name}: unknown pulse or timing convention')
    removed = [r for r in c['recesses'] if r['id'] in meta['removed']]
    defects = [dict(id=r['id'], center_m=r['center_m'], diameter_m=2*r['radius_m'], depth_m=r['depth_m'], face=r['face']) for r in removed]
    return dict(name=folder.name, volt=volt, dt=dt, meta=meta, result=result, sha256=digest, length_s=len(volt)*dt, sender=meta['transmitter'], defects=defects, mesh=(meta['hashes']['mesh_nodes'], meta['hashes']['all_elements']))


def same_physics(a, b):
    """Differences between two runs of the same sender that would make one an unfair healthy partner of the other."""
    keys = ('mesh_nodes', 'all_elements', 'pzt_bodies', 'bond', 'material', 'source_physical', 'source_discrete', 'damping')
    d = [k for k in keys if a['meta']['hashes'][k] != b['meta']['hashes'][k]]
    s = ('time_scheme', 'plate_precision_used', 'steps', 'dt_s'); return d+[k for k in s if a['meta']['solver'][k] != b['meta']['solver'][k]]
