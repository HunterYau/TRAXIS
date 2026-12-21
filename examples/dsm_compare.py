"""DSM direct-reference processing (independent of the assembly code): records -> 5-cycle Hann bursts -> W4 band on the full
record (v3 rule) -> window metrics. Imports only the record readers, dataset_step2_axisym (bursts, band_v4) and
traxis.mesh_pass_metrics; Stage 5 test 5.11 audits that it imports nothing from the assembly.
"""
import json
from pathlib import Path

import numpy as np

BURSTS = (50e3, 100e3, 150e3, 200e3, 250e3, 270e3, 285e3, 300e3)


def load_records(d):
    z = np.load(Path(d)/'records.npz', allow_pickle=False); meta = json.loads(str(z['meta']))
    return dict(volt=z['volt'], dt=float(z['dt']), ids=meta['ids'], tx=meta['transmitter'], meta=meta)


def direct_signals(defect_dir, healthy_dir, receivers, bursts=BURSTS):
    """{(m, fc): s} with s = v3(V_m^defect - V_m^healthy) on the record slots t = (k+1) dt."""
    from examples.dataset_step2_axisym import band_v4, bursts as burst_fn
    d, h = load_records(defect_dir), load_records(healthy_dir)
    if d['tx'] != h['tx'] or d['ids'] != h['ids'] or d['dt'] != h['dt']: raise RuntimeError('defect / healthy records do not pair')
    out = {}
    for m in receivers:
        j = d['ids'].index(m); n = min(len(d['volt']), len(h['volt'])); s = d['volt'][:n, j]-h['volt'][:n, j]
        for fc, b in burst_fn(s, d['dt'], list(bursts)).items(): out[(m, fc)] = band_v4(b, d['dt'])
    return out, d['dt']


def metrics(y_asm, y_dir, dt, fc, win_end):
    from traxis.mesh_pass_metrics import windowed_errors
    t = (np.arange(len(y_dir))+1)*dt; r = windowed_errors(t, np.asarray(y_asm[:len(y_dir)]), np.asarray(y_dir), win_end, fc)
    keep = t <= win_end
    return dict(envelope=float(r['envelope_relative']), phase_periods=float(r['phase_periods']), norm_dir=float(np.linalg.norm(y_dir[keep])))
