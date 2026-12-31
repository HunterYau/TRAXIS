"""The same inputs must give the same maps as on Wemby.   python -m take_home selftest [--device cpu] [--quick]

selftest/scans.npz      simulated scans of P02 to P06 in volts, exactly as they went into the AI on Wemby
selftest/expected.npz   what came out on Wemby (RTX 5090), made with the original test program, not with this one: maps after 1, 3, 5, 10, 20 and 30 recordings, and the recordings the adaptive AI chose

Another graphics card or a processor rounds the last digits differently, so the maps can't be equal to the last digit. The limits below are far smaller than any error of the AI. Close choices of the adaptive AI may flip because of
rounding, therefore the maps are compared along the order of Wemby, and the choices are only counted.

Tried on Wemby on 2026-12-30: largest probability difference of a single pixel 0.011 on the graphics card and 0.020 on the processor, always at the edge of a hole; holes the same within 0.4 mm. The limit for this one number was 0.02 at first.
That was too close to normal rounding, so it was raised to 0.05 after this trial. The limits for the holes were not changed."""
import hashlib
import json
import time

import numpy as np

LIMITS = dict(probability=.05, depth_mm=.05, centre_mm=1., width_mm=2., hole_depth_mm=.05, same_choices=.9); AT = (1, 3, 5, 10, 20, 30)


def files_ok(home):
    """Checksums of the AI folder and the test files."""
    bad = []; lines = (home/'selftest/SHA256SUMS.txt').read_text().splitlines()
    for l in lines: h, f = l.split('  ', 1); p = home/f; bad += [f] if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h else []
    print(f'files: {len(lines)} checked, '+('all unchanged' if not bad else f'CHANGED OR MISSING: {bad}')); return not bad


def compare(a, b):
    """Largest differences of two maps: probability; depth only where a hole is drawn."""
    here = (a['probability'] >= .5) | (b['probability'] >= .5); return float(np.abs(a['probability']-b['probability']).max()), float(np.abs(a['depth']-b['depth'])[here].max()) if here.any() else 0.


def hole_errors(F, G):
    """Both drew the same holes? -> largest difference of centre, width and depth, or None"""
    if len(F) != len(G): return None
    out = [0., 0., 0.]
    for f in F: g = min(G, key=lambda q: np.hypot(q[0]-f[0], q[1]-f[1])); out = [max(o, v) for o, v in zip(out, (np.hypot(g[0]-f[0], g[1]-f[1]), abs(g[2]-f[2]), abs(g[3]-f[3])))]
    return out


def main(a):
    from .ai import AIs, HOME, ai_folder
    from .draw import holes
    from .scans import load
    home = ai_folder().parent; t0 = time.time(); ok = files_ok(home); ais = AIs(a.device); print('calculating on the', 'graphics card' if ais.d == 'cuda' else 'processor (slower, a few minutes)', flush=True); X, E = np.load(home/'selftest/scans.npz'), np.load(home/'selftest/expected.npz'); names = [str(n) for n in E['plates']]; names = names[3:4] if a.quick else names; worst = [0.]*5; same = total = 0
    for n in names:
        s = ais.scan(X[f'{n}_new'], X[f'{n}_healthy'], np.ones(280, bool)); order = E[f'{n}_order'].tolist(); line = []
        for k, o in enumerate(order, 1):
            if not a.quick or k in AT: total += 1; same += s.next(ais.adaptive) == o
            s.take(o)
            if k in AT:
                m = s.numpy(); w = {q: E[f'{n}_{q}'][AT.index(k)] for q in ('probability', 'depth')}; p, d = compare(m, w); h = hole_errors(holes(m), holes(w)); worst[0] = max(worst[0], p); worst[1] = max(worst[1], d)
                if h is None: ok = False; line.append(f'{k}: OTHER HOLES')
                else: worst[2:] = [max(x, float(y)) for x, y in zip(worst[2:], h)]; line.append(f'{k}: same')
        print(f'{n}: maps after recordings', ', '.join(line), f'({time.time()-t0:.0f} s)', flush=True)
    L = LIMITS; rows = [('probability in the map', worst[0], L['probability'], ''), ('depth in the map', worst[1], L['depth_mm'], ' mm'), ('centre of a hole', worst[2], L['centre_mm'], ' mm'), ('width of a hole', worst[3], L['width_mm'], ' mm'), ('depth of a hole', worst[4], L['hole_depth_mm'], ' mm')]; print('largest difference to Wemby:')
    for name, v, top, unit in rows: ok &= v <= top; print(f"  {name:24s} {v:.5f}{unit}  (limit {top}{unit}) {'ok' if v <= top else 'TOO LARGE'}")
    ok &= same/total >= L['same_choices']; print(f'choices of the adaptive AI: {same} of {total} the same (at least {L["same_choices"]:.0%} needed)')
    f = home/'example_scans/P05_all_recordings'
    if f.exists():          # the CSV way: write, read, filter, and back to the volts that were written
        from reconstruction_ai.large.core import FREQ
        s = load(f, ais); times = json.loads((f/'made_with.json').read_text())['volts_times']; r = s['new']/(s['gain'][FREQ][:, None]*times)-X['P05_new']; top = float((np.abs(r).max(1)/np.abs(X['P05_new']).max(1)).max()); ok &= top < 1e-4; print(f"CSV files: read back with an error of {top:.1e} of the largest value {'(ok)' if top < 1e-4 else '(TOO LARGE)'}")
    print('\nSELF-TEST PASSED' if ok else '\nSELF-TEST FAILED: do not trust results of this computer; see the instructions', f'({time.time()-t0:.0f} s)')
    if not ok: raise SystemExit(1)
