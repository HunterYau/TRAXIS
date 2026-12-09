"""Phase 3: 2-D plane-strain Q4/Q5 GLL strip qualification of S0 and A0.

stage 'run'     : impulse responses (one per mesh x plate x mode), absorbing-layer
                  reference runs, one direct-burst validation, ME4-vs-CD comparison.
                  Each run prints DOFs / memory / time estimates first and is refused
                  if it would exceed 10 min, 6 GB RAM or 6 GB VRAM.
stage 'analyze' : six 5-cycle Hann bursts by exact discrete convolution, Phase 2
                  pass metrics, exact-Lamb arrival check, reflection coefficients.
No plate (3-D) propagation, no RunPod.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from traxis.plane_strain_sem import build_strip, memory_estimate_bytes, run, run_consistent, stable_dt

warnings.filterwarnings('ignore')
FREQS = (50e3, 100e3, 150e3, 200e3, 250e3, 300e3)
OBS = (.20, .30, .35, .45); TOP = 3.175e-3; NOTCH = (.235, .265, 1.5e-3)
Z2 = [0, 1.5e-3, 2.3375e-3, TOP]
MESHES = {  # name: (order, h, z edges); f2 = two elements through the 1.675 mm floor
    'Q5-2.5-f2': (5, 2.5e-3, Z2), 'Q5-2.0-f2': (5, 2.0e-3, Z2), 'Q4-2.0-f2': (4, 2.0e-3, Z2),
    'Q5-2.0-f1': (5, 2.0e-3, [0, 1.5e-3, TOP]),
    'Q2-4.0-archive': (2, 4.0e-3, [0, 1.5e-3, TOP]), 'Q2-2.667-archive': (2, 8/3*1e-3, [0, .75e-3, 1.5e-3, TOP])}
Q2_MODES = ('S0',)
# Follow-up: same archive-like Q2 meshes with CONSISTENT mass (as in the archived Q2 study).
CONSISTENT = {'Q2c-4.0-archive': MESHES['Q2-4.0-archive'], 'Q2c-2.667-archive': MESHES['Q2-2.667-archive']}
T_MAIN, T_REFL, T_ME4 = 250e-6, 400e-6, 150e-6
LIMIT_S, LIMIT_B = 600., 6e9


def burst(t, fc, cycles=5):
    T = cycles/fc; ins = (t >= 0) & (t <= T)
    return np.where(ins, np.sin(np.pi*t/T)**2*np.sin(2*np.pi*fc*t), 0.)


def burst_second(t, fc, cycles=5):
    T = cycles/fc; w = 2*np.pi*fc; a = np.pi/T; ins = (t >= 0) & (t <= T)
    win, d1, d2 = np.sin(a*t)**2, a*np.sin(2*a*t), 2*a*a*np.cos(2*a*t)
    return np.where(ins, d2*np.sin(w*t)+2*d1*w*np.cos(w*t)-w*w*win*np.sin(w*t), 0.)


def strip_for(name, plate, layer=.36):
    p, h, z = {**MESHES, **CONSISTENT}[name]
    return build_strip(p, h, z, breakpoints_x=[.15, *OBS], notch=NOTCH if plate == 'notch' else None, layer_m=layer)


def channels(s):
    """(x, surface, component) -> DOF; component 0 = u_x, 1 = u_z."""
    keys = [(x, surf, c) for x in OBS for surf in ('top', 'bottom') for c in (0, 1)]
    return keys, [2*s.node(x, TOP if surf == 'top' else 0.)+c for x, surf, c in keys]


def load_for(s, mode):
    f = np.zeros(s.dofs); f[2*s.node(.15, TOP)] = 1.; f[2*s.node(.15, 0.)] = 1. if mode == 'S0' else -1.
    return f


def guarded(s, steps, rate_s_per_nnz_step, label):
    mem = memory_estimate_bytes(s, steps, 16); est = steps*s.info['nnz']*rate_s_per_nnz_step
    print(f'ESTIMATE {label}: dofs={s.dofs} nnz={s.info["nnz"]} steps={steps} host/device ~{mem/1e6:.0f} MB, time ~{est:.0f} s', flush=True)
    if est > LIMIT_S or mem > LIMIT_B: raise RuntimeError(f'{label} exceeds the small-test limits')


def stage_run(out):
    out.mkdir(parents=True, exist_ok=True); meta = {}
    built = {(m, p): strip_for(m, p) for m in MESHES for p in ('intact', 'notch')}
    limits = {f'{m}|{p}': stable_dt(s)[0] for (m, p), s in built.items()}
    dt = np.floor(.9*min(limits.values())*2e9)/2e9   # 0.5 ns grid, 10 % below the smallest limit
    meta.update(dt_s=dt, stable_dt_s=limits); print('COMMON DT', dt, flush=True)
    rate = 1.6e-3/8.99e6   # measured: 1.5 ms per step at 9.0e6 nnz on the RTX 3060 Ti
    runs = []

    def go(tag, s, mode, signal, T, **kw):
        path = out/f'{tag}.npz'
        if path.exists(): print('SKIP', tag); return
        keys, dofs = channels(s); guarded(s, len(signal), rate*(2 if kw.get('method') == 'me4' else 1)*(4 if kw.get('consistent') else 1), tag)
        rec, info = (run_consistent(s, load_for(s, mode), signal, dt, dofs) if kw.pop('consistent', False)
                     else run(s, load_for(s, mode), signal, dt, dofs, **kw))
        np.savez(path, rec=rec, keys=np.array([f'{x}|{a}|{c}' for x, a, c in keys]), dt=dt)
        info.update(tag=tag, mesh_info=s.info); runs.append(info); print('DONE', tag, f'{info["wall_s"]:.1f} s', flush=True)

    n = int(round(T_MAIN/dt)); impulse = np.zeros(n); impulse[0] = 1.
    for (m, p), s in built.items():
        for mode in (Q2_MODES if m.startswith('Q2') else ('S0', 'A0')):
            go(f'impulse-{m}-{p}-{mode}', s, mode, impulse, T_MAIN)
    for m in CONSISTENT:
        for plate in ('intact', 'notch'):
            go(f'impulse-{m}-{plate}-S0', strip_for(m, plate), 'S0', impulse, T_MAIN, consistent=True)
    # Absorbing layer: standard (0.36 m) vs reference (0.72 m) layer, longer record.
    nr = int(round(T_REFL/dt)); imp_r = np.zeros(nr); imp_r[0] = 1.
    for layer, tag in ((.36, 'std'), (.72, 'ref')):
        s = strip_for('Q5-2.5-f2', 'intact', layer)
        for mode in ('S0', 'A0'): go(f'reflection-{tag}-{mode}', s, mode, imp_r, T_REFL)
    # Direct burst validation and ME4 vs CD (undamped, record shorter than domain-end echoes).
    s = built[('Q5-2.0-f2', 'notch')]; t = np.arange(n)*dt
    go('direct-burst-A0-300k-Q5-2.0-f2-notch', s, 'A0', burst(t, 300e3), T_MAIN)
    n4 = int(round(T_ME4/dt)); t4 = np.arange(n4)*dt
    go('undamped-cd-A0-300k', s, 'A0', burst(t4, 300e3), T_ME4, damping=False)
    go('undamped-me4-A0-300k', s, 'A0', burst(t4, 300e3), T_ME4, damping=False, method='me4', signal_second=burst_second(t4, 300e3))
    old = json.loads((out/'runs.json').read_text()) if (out/'runs.json').exists() else dict(runs=[])
    meta['runs'] = old['runs']+runs; (out/'runs.json').write_text(json.dumps(meta, indent=1, default=str))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--stage', choices=('run', 'analyze'), required=True); a = p.parse_args()
    if a.stage == 'run': stage_run(a.output)
    else:
        from examples.q5_phase3_analyze import analyze; analyze(a.output)
