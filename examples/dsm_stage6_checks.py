"""Stage 6 quick checks (docs/dsm-stage6-ray-walls-protocol.md): Q1 processing consistency.
  python -m examples.dsm_stage6_checks q1
"""
import json
import sys
from pathlib import Path

import numpy as np

from examples import dsm_assemble as da, dsm_compare as dc, dsm_stage6_second_hits as sh
from examples.dataset_step2_axisym import band_v4, bursts, band_weight_v4
from traxis import dsm_method as dmm
from traxis.mesh_pass_metrics import end_window, windowed_errors

RES = Path('docs/research-results/dsm/stage6/ray_walls')


def method_route(x, dt):
    n = len(x); t = (np.arange(n)+1)*dt; X = np.zeros(len(da.BINS), complex)
    for a in range(0, n, 8192):
        tt = t[a:a+8192]; X += np.exp(-2j*np.pi*np.outer(da.BINS, tt))@x[a:a+8192]
    y = dmm.synth(band_weight_v4(da.BINS)*X, da.BINS, da.PERIOD, t, dt)
    return da.bursts_of(y, dt, dc.BURSTS)


def direct_route(x, dt):
    return {fc: band_v4(b, dt) for fc, b in bursts(x, dt, list(dc.BURSTS)).items()}


def q1():
    d = dc.load_records(sh.RUNS/'single_P1'); h = dc.load_records(sh.RUNS/'healthy_P1_map'); dt = d['dt']; n = min(len(d['volt']), len(h['volt']))
    sigs = {f'P1->{m} defect-healthy': d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)] for m in ('P2', 'P5', 'P7')}
    t = (np.arange(n)+1)*dt
    def hann_burst(fc, t0, nc=3):
        u = (t-t0)*fc; return np.where((u >= 0) & (u <= nc), np.sin(2*np.pi*u)*np.sin(np.pi*u/nc)**2, 0.)
    sigs['synthetic pulses'] = hann_burst(60e3, 30e-6)+.5*hann_burst(250e3, 200e-6)
    rows = []
    for nm, x in sigs.items():
        A, B = method_route(x, dt), direct_route(x, dt)
        for fc in dc.BURSTS:
            a, b = A[fc][:n], B[fc][:n]; E = float(np.sum(b**2))
            for wa, wb in [(0., W) for W in sh.CUM]+sh.SLICES:
                w = sh.slice_weight(t, wa, wb, fc); F = float(np.sum((w*b)**2)/E)
                e = sh.slice_errors(t, a, b, wa, wb, fc); l2 = float(np.linalg.norm(w*(a-b))/max(np.linalg.norm(w*b), 1e-300))
                rows.append(dict(signal=nm, fc_kHz=fc/1e3, window=f'{wa*1e6:.0f}-{wb*1e6:.0f}', F=F, l2=l2, **e,
                                 counted=F >= .02, passed=bool(e['envelope'] is not None and e['envelope'] < 1e-3 and l2 < 1e-3)))
    C = [r for r in rows if r['counted']]; worst = max(C, key=lambda r: r['l2'])
    per_fc = {fc/1e3: dict(worst_l2=max(r['l2'] for r in C if r['fc_kHz'] == fc/1e3), worst_env=max(r['envelope'] for r in C if r['fc_kHz'] == fc/1e3)) for fc in dc.BURSTS}
    res = dict(test='Q1 processing consistency (limit 1e-3)', counted=len(C), failed=sum(not r['passed'] for r in C), worst=worst, per_fc=per_fc,
               passed=all(r['passed'] for r in C), rows=rows)
    RES.mkdir(parents=True, exist_ok=True); (RES/'q1_processing.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=float)); return res


if __name__ == '__main__':
    {'q1': q1, 'q1b': q1b}[sys.argv[1]]()


def inband_record(x, dt):
    """In-band reconstruction of a record: bin DFT (record slots), weight 1, synthesised on the record slots (Q1b)."""
    n = len(x); t = (np.arange(n)+1)*dt; X = np.zeros(len(da.BINS), complex)
    for a in range(0, n, 8192):
        X += np.exp(-2j*np.pi*np.outer(da.BINS, t[a:a+8192]))@x[a:a+8192]
    return dmm.synth(X, da.BINS, da.PERIOD, t, dt)


def q1b():
    d = dc.load_records(sh.RUNS/'single_P1'); h = dc.load_records(sh.RUNS/'healthy_P1_map'); dt = d['dt']; n = min(len(d['volt']), len(h['volt']))
    sigs = {f'P1->{m} defect-healthy': d['volt'][:n, d['ids'].index(m)]-h['volt'][:n, h['ids'].index(m)] for m in ('P2', 'P5', 'P7')}
    t = (np.arange(n)+1)*dt
    def hann_burst(fc, t0, nc=3):
        u = (t-t0)*fc; return np.where((u >= 0) & (u <= nc), np.sin(2*np.pi*u)*np.sin(np.pi*u/nc)**2, 0.)
    sigs['synthetic pulses'] = hann_burst(60e3, 30e-6)+.5*hann_burst(250e3, 200e-6)
    rows = []
    for nm, x in sigs.items():
        A, B = direct_route(inband_record(x, dt), dt), direct_route(x, dt)
        for fc in dc.BURSTS:
            a, b = A[fc][:n], B[fc][:n]; E = float(np.sum(b**2))
            for wa, wb in [(0., W) for W in sh.CUM]+sh.SLICES:
                w = sh.slice_weight(t, wa, wb, fc); F = float(np.sum((w*b)**2)/E)
                e = sh.slice_errors(t, a, b, wa, wb, fc); l2 = float(np.linalg.norm(w*(a-b))/max(np.linalg.norm(w*b), 1e-300))
                rows.append(dict(signal=nm, fc_kHz=fc/1e3, window=f'{wa*1e6:.0f}-{wb*1e6:.0f}', F=F, l2=l2, **e,
                                 counted=F >= .02, passed=bool(e['envelope'] is not None and e['envelope'] < 1e-3 and l2 < 1e-3)))
    C = [r for r in rows if r['counted']]
    per_fc = {fc/1e3: dict(worst_l2=max(r['l2'] for r in C if r['fc_kHz'] == fc/1e3), worst_env=max(r['envelope'] for r in C if r['fc_kHz'] == fc/1e3)) for fc in dc.BURSTS}
    res = dict(test='Q1b identical route (limit 1e-3)', counted=len(C), failed=[r for r in C if not r['passed']], per_fc=per_fc,
               passed=all(r['passed'] for r in C), rows=rows)
    (RES/'q1b_processing.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=float)[:3000]); return res
