"""Part 2b: variant e (first wall bounce only) with order masks on the cached wall matrices (registration 31deb3a).

  python -m examples.dsm_rw_e sweep P1     A1: margins 0..10 + unmasked, convergence, acausal vs pre-ringing, order caps
  python -m examples.dsm_rw_e evaluate P1  frozen e vs direct: A4 verdicts and metrics
NEW module; dsm_rw_assemble / dsm_rw_part2 are unchanged.
"""
import json
import math
import sys
import time

import numpy as np

from examples import dsm_causal_band5 as c5, dsm_rw_assemble as ra

GRID = 'g1800'; A_RAD = .020; ROLL = 3; MARGINS = [0, 1, 2, 3, 4, 6, 8, 10]; PARTS = ('one', 'cray', 'cconv')
VERSION = 'rw-e-1'


def mask_weights(k, nmax, margin, roll=ROLL, a=A_RAD):
    """w[i, n] (3, nmax+1): 1 for n <= N0 = k_i a + margin, cos^2 to 0 over `roll` orders, 0 beyond. margin None: all 1."""
    n = np.arange(nmax+1)[None, :]; w = np.ones((3, nmax+1))
    if margin is None: return w
    N0 = (np.asarray(k, float)*a+margin)[:, None]; x = (n-N0)/roll
    return np.where(x <= 0, 1., np.where(x >= 1, 0., np.cos(.5*math.pi*np.clip(x, 0, 1))**2))


class WallSet:
    """Summed wall matrices (all three parts) per frequency, loaded once; masked views for the assembly."""

    def __init__(self, f, label=''):
        from examples import dsm_rw_walls as rw
        self.f = np.asarray(f); self.M = {}
        for ff in self.f:
            z = rw.load_parts(GRID, 'B', 'B', ff, label); self.M[rw.fkey(ff)] = sum(z[p] for p in PARTS)

    def nT(self, ff):
        from examples import dsm_rw_walls as rw
        return self.M[rw.fkey(ff)].shape[0]-1

    def loader(self, kmap, margin, roll=ROLL):
        from examples import dsm_rw_walls as rw

        def load(grid, src, rec, ff):
            M = self.M[rw.fkey(ff)]; w = mask_weights(kmap[rw.fkey(ff)], M.shape[0]-1, margin, roll)   # w[type, order]
            wo = w.T[:, None, :]                                                                   # (n, 1, type)
            return {'sum': M*wo[:, :, :, None, None, None]*wo[None, None, None, :, :, :]}
        return load


def kmap_of(inp):
    from examples import dsm_rw_walls as rw
    return {rw.fkey(ff): np.asarray(inp['k'][b]).real for b, ff in enumerate(inp['f'])}


def e_assembly(inp, ws, margin, roll=ROLL, tx='P1'):
    return ra.assemble(GRID, tx, parts=['sum'], K=1, pi=None, inp=inp, wall_loader=ws.loader(kmap_of(inp), margin, roll), log=lambda *a: None)


def floor_preringing(inp, tx, receivers):
    """Pre-arrival fraction of a unit delay at tau = wall_tmin(1) through R -> synthesis -> burst -> h5b, per (m, fc)."""
    from traxis import dsm_method as dmm
    f = inp['f']; R = c5.R_window(f); dt = inp['dt']; n = len(inp['rh']['volt']); t = (np.arange(n)+1)*dt; out = {}
    for m in receivers:
        tau = ra.wall_tmin(tx, m, 1); y = dmm.synth(R*np.exp(-2j*np.pi*f*tau), f, ra.period_of(GRID), t, dt)
        for fc, z in c5.direct_b(y, dt, c5.BURSTS).items():
            W = t <= 400e-6; out[(m, fc)] = float(np.linalg.norm(z[t < tau-10e-6])/np.linalg.norm(z[W]))
    return out


def sweep(tx='P1'):
    t0 = time.time(); inp = ra.inputs(GRID, tx); ws = WallSet(inp['f']); km = kmap_of(inp); rx = inp['rx']
    print(f'loaded walls {time.time()-t0:.0f} s', flush=True)
    settings = [(m, ROLL) for m in MARGINS]+[(None, ROLL)]
    Y = {}; causal = {}
    floor = floor_preringing(inp, tx, rx)
    for mg, rl in settings:
        A = e_assembly(inp, ws, mg, rl, tx); y, t = ra.wall_round_signals(A, GRID); W = t <= 400e-6
        Y[(mg, rl)] = {(m, fc): y[m][1][fc] for m in rx for fc in c5.BURSTS}
        pre = {f'{m}_{fc/1e3:g}': float(np.linalg.norm(y[m][1][fc][t < ra.wall_tmin(tx, m, 1)-10e-6])/np.linalg.norm(y[m][1][fc][W]))
               for m in rx for fc in c5.BURSTS}
        causal[str(mg)] = dict(worst=max(pre.values()), median=float(np.median(list(pre.values()))),
                               excess_worst=max(pre[f'{m}_{fc/1e3:g}']-floor[(m, fc)] for m in rx for fc in c5.BURSTS), rows=pre)
        print(f'margin {mg}: pre-arrival worst {causal[str(mg)]["worst"]:.2e} median {causal[str(mg)]["median"]:.2e} ({time.time()-t0:.0f} s)', flush=True)
    t = (np.arange(len(next(iter(Y[(0, ROLL)].values()))))+1)*inp['dt']; W = t <= 400e-6

    def delta(a, b):
        return max(float(np.linalg.norm((Y[a][k]-Y[b][k])[W])/np.linalg.norm(Y[b][k][W])) for k in Y[a])
    conv = {}
    for i, mg in enumerate(MARGINS):
        conv[str(mg)] = dict(to_next=[delta((mg, ROLL), (m2, ROLL)) for m2 in MARGINS[i+1:i+3]], to_unmasked=delta((mg, ROLL), (None, ROLL)))
    sel = next((mg for i, mg in enumerate(MARGINS) if len(MARGINS[i+1:i+3]) == 2 and max(conv[str(mg)]['to_next']) <= 1e-2), None)
    # cached-order caps: fraction of frequencies with N0 + roll > nT, per type, per margin
    caps = {}
    for mg in MARGINS:
        c = np.zeros(3)
        for ff in inp['f']:
            from examples import dsm_rw_walls as rw
            c += (np.asarray(km[rw.fkey(ff)])*A_RAD+mg+ROLL > ws.nT(ff))
        caps[str(mg)] = dict(zip(('S0', 'A0', 'SH0'), (c/len(inp['f'])).round(4).tolist()))
    roll = {}
    if sel is not None:
        for rl in (2, 4):
            A = e_assembly(inp, ws, sel, rl, tx); y, _ = ra.wall_round_signals(A, GRID)
            Y[(sel, rl)] = {(m, fc): y[m][1][fc] for m in rx for fc in c5.BURSTS}; roll[str(rl)] = delta((sel, rl), (sel, ROLL))
    out = dict(test='A1 order-mask sweep (registration 31deb3a)', version=VERSION, tx=tx, margins=MARGINS, roll=ROLL, a=A_RAD,
               convergence=conv, selected_margin=sel, roll_sensitivity=roll, causality=causal,
               preringing_floor={f'{m}_{fc/1e3:g}': v for (m, fc), v in floor.items()},
               preringing_floor_worst=max(floor.values()), cached_order_caps=caps, t_s=time.time()-t0)
    ra.jdump(f'part2b_A1_sweep_{tx}.json', out)
    print(json.dumps({k: out[k] for k in ('convergence', 'selected_margin', 'roll_sensitivity', 'preringing_floor_worst', 'cached_order_caps')}, indent=0), flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------ frozen e + A4
FROZEN = dict(margin=4, roll=3, parts=PARTS, K_w=1, pi=None)        # A1 selection (registration 31deb3a), frozen 2026-12-22


def row_metrics(y, s, t, fc, W_end=400e-6):
    """A4 extra metrics on the processed signals over t <= W_end."""
    from scipy.signal import correlate, hilbert
    W = t <= W_end; a = np.asarray(y[:len(s)], float)[W]; b = np.asarray(s, float)[W]; dt = t[1]-t[0]
    ea, eb = np.abs(hilbert(a)), np.abs(hilbert(b))
    L = int(round(1/fc/dt)); c = correlate(a, b, mode='full', method='fft'); mid = len(b)-1; seg = c[mid-L:mid+L+1]; j = int(np.argmax(seg))
    frac = 0.
    if 0 < j < len(seg)-1:
        y0, y1, y2 = seg[j-1], seg[j], seg[j+1]; den = y0-2*y1+y2; frac = .5*(y0-y2)/den if den != 0 else 0.
    lag = (j-L+frac)*dt
    return dict(raw_error=float(np.linalg.norm(a-b)/np.linalg.norm(b)), amplitude_error=float((ea.max()-eb.max())/eb.max()),
                arrival_diff_us=float(lag*1e6), arrival_diff_periods=float(lag*fc), correlation=float(np.corrcoef(a, b)[0, 1]))


def verdicts(sm):
    q = sm['cum 400']
    return dict(one_percent_test=bool(q['counted'] > 0 and q['all_passed']),
                training_grade=bool(q['counted'] > 0 and q['worst_envelope'] <= 5e-2 and q['worst_phase'] <= 1e-2),
                counted=q['counted'], passed=q['passed'], worst_envelope=q['worst_envelope'], median_envelope=q['median_envelope'],
                worst_phase=q['worst_phase'])


def evaluate(tx='P1', label='', name=None, inp=None):
    """Frozen variant e vs the direct run (P1b processing), A4 verdicts and metrics. label: wall cache label (control)."""
    t0 = time.time(); inp = inp or ra.inputs(GRID, tx); ws = WallSet(inp['f'], label)
    A = e_assembly(inp, ws, FROZEN['margin'], FROZEN['roll'], tx); sig = ra.signals(A, GRID)
    D, dt = ra.direct(tx, inp['rx']); rr = ra.rows(sig, D, dt, tx, inp['rx'], 'e'+label); sm = ra.summary(rr)
    for r in rr:
        s = D[(r['rx'], r['fc_kHz']*1e3)]; t = (np.arange(len(s))+1)*dt
        r['metrics_400'] = row_metrics(sig[(r['rx'], r['fc_kHz']*1e3)], s, t, r['fc_kHz']*1e3)
    C = [r for r in rr if r['cum']['400']['counted']]
    agg = {k: dict(worst=float(max(abs(r['metrics_400'][k]) for r in C)), median=float(np.median([abs(r['metrics_400'][k]) for r in C])))
           for k in ('raw_error', 'amplitude_error', 'arrival_diff_us', 'arrival_diff_periods')} if C else {}
    if C: agg['correlation'] = dict(worst=float(min(r['metrics_400']['correlation'] for r in C)), median=float(np.median([r['metrics_400']['correlation'] for r in C])))
    out = dict(test=f'frozen variant e{label} vs direct, {tx}', frozen=FROZEN, version=VERSION, wall_label=label, verdicts=verdicts(sm),
               metrics_counted_400=agg, summary=sm, rows=rr, t_s=time.time()-t0)
    ra.jdump(name or f'part2b_e{label}_{tx}.json', out)
    print(json.dumps(dict(verdicts=out['verdicts'], metrics=agg), indent=0), flush=True); return out


if __name__ == '__main__':
    {'sweep': lambda: sweep(*sys.argv[2:]), 'evaluate': lambda: evaluate(*sys.argv[2:])}[sys.argv[1]]()
