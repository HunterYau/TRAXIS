"""python -m take_home check|next|watch|replay|selftest|game ... (README.md; example scans: python -m take_home.example)"""
import argparse
import json
from pathlib import Path
import sys
import time


def table(s, new):
    """Bad and missing recordings in plain words."""
    import numpy as np
    from reconstruction_ai.large.bad import REASONS
    from reconstruction_ai.large.core import OPT
    say = {'flat': 'hardly any signal: wire off?', 'silent end': 'stops before the end', 'clipped': 'tops cut off: choose a larger volt range', 'far too noisy': 'far too noisy', 'invalid numbers': 'holds invalid numbers'}; out = []
    for name, there, bad in (('healthy', s['there_healthy'], s['healthy_bad']), ('new', s['there_new'], np.where(s['healthy_bad'] == 0, s['reason'], 0))):
        q = np.flatnonzero(there & (bad > 0)); out.append(f'{name} scan: {there.sum()} recordings, {len(q)} bad'); out += [f'    {OPT.name(o)}: {say[REASONS[bad[o]]]}. Measure it again.' for o in q[:40]]
        if len(q) > 40: out.append(f'    ... and {len(q)-40} more')
    miss = [OPT.name(o) for o in np.flatnonzero(s['there_new'] & ~s['there_healthy'])]
    if miss: out.append(f'no healthy recording for {len(miss)} new ones, so they are not used: {", ".join(miss[:12])}{" ..." if len(miss) > 12 else ""}')
    out.append('volts: the healthy scan is multiplied by '+', '.join(f'{k} kHz x{g:.4g}' for k, g in zip((100, 150, 200, 250, 300), s['gain']))); return out


def start(a):
    from .ai import AIs
    from .scans import load
    ais = AIs(a.device, reconstruction=a.reconstruction); return ais, load(a.folder, ais)


def leftover(scan):
    """How much of the signal stays after subtracting the healthy scan. In tests on simulated plates: 16 to 47% when everything was right (most with two large holes), 81% or more when the PZTs were numbered wrong by one."""
    import re
    w = [w for w in scan.warnings[0] if w.startswith(f'after {len(scan.good[0])} recordings')]
    if not w: return []
    v = int(re.search(r'(\d+)%', w[-1])[1])
    if v >= 65: return [f"{v}% of the signal is left after subtracting: THE HEALTHY SCAN DOES NOT FIT. Don't trust this map. Are the PZTs and wires numbered the same way in both scans?"]
    return [f'{v}% of the signal is left after subtracting. That is usual with two or large holes. With one small hole or none it means that the healthy scan does not fit well.']


def result(ais, s, scan, taken, policy, a, out, name=''):
    """Draws the map and says which recording comes next."""
    from reconstruction_ai.large.core import FREQ, KHZ, OPT
    from .draw import picture
    m = scan.numpy(); o = scan.next(policy) if policy else None; used = len(scan.good[0]); out.mkdir(exist_ok=True); f = out/f'map_{taken:03d}{name}.png'; what = s['facts']['what'] or 'real scan'
    H = picture(f, m, taken, used, o, s['facts']['scan'] or Path(a.folder).resolve().name, what, replay=policy is None); warn = leftover(scan)
    r = dict(recordings_taken=taken, good_recordings=used, enough=used >= 25, holes=[dict(zip(('x_mm', 'y_mm', 'width_mm', 'depth_mm'), h)) for h in H], next_recording=None if o is None else dict(name=OPT.name(o), sender=f'P{OPT.tx[o]+1}', receiver=f'P{OPT.rx[o]+1}', khz=KHZ[FREQ[o]]), warnings=warn+s['notes'], picture=f.name); (out/f'result_{taken:03d}{name}.json').write_text(json.dumps(r, indent=1), encoding='utf-8')
    print(f'\n{taken} recordings taken, {used} good'+('' if used >= 25 else '   NOT ENOUGH YET: trust the map only from 25 good recordings on')); [print(f"  hole at x = {h[0]:.0f} mm, y = {h[1]:.0f} mm: {h[2]:.0f} mm wide, {h[3]:.2f} mm deep") for h in H]
    if not H: print('  no hole drawn')
    [print('  WARNING:', w) for w in warn]; print(f'  map: {f}')
    if o is not None: print(f'  NEXT RECORDING: send P{OPT.tx[o]+1}, receive P{OPT.rx[o]+1}, {KHZ[FREQ[o]]} kHz   -> save it as new/P{OPT.tx[o]+1}_P{OPT.rx[o]+1}_{KHZ[FREQ[o]]}.csv', flush=True)
    return o


def once(ais, s, a):
    """The map from all recordings that are there, and the next one."""
    import numpy as np
    have = s['there_healthy'] & (s['healthy_bad'] == 0); scan = ais.scan(s['new'], s['healthy'], have, s['places'], s['thickness']); q = np.flatnonzero(s['there_new'] & have); [scan.take(int(o)) for o in q]; return result(ais, s, scan, len(q), ais.method(a.method), a, Path(a.folder)/'result')


def check(a): ais, s = start(a); print('\n'.join(table(s, s['new'])+[f'!! {n}' for n in s['notes']])); print('nothing suspicious was found' if not s['notes'] else ''); return ais, s


def next_(a): ais, s = check(a); once(ais, s, a)


def watch(a):
    """Waits for new files and answers after every one. Ends with Ctrl+C."""
    from .ai import AIs
    from .scans import load
    ais = AIs(a.device, reconstruction=a.reconstruction); old = None; print('waiting for new recordings in', Path(a.folder)/'new', ' (end with Ctrl+C)')
    while True:
        now = tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for k in ('new', 'healthy') for p in (Path(a.folder)/k).glob('*.csv')))
        if now != old:
            time.sleep(1.)
            if now == tuple(sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size) for k in ('new', 'healthy') for p in (Path(a.folder)/k).glob('*.csv'))): s = load(a.folder, ais); print('\n'.join(table(s, s['new'])+[f'!! {n}' for n in s['notes']])); once(ais, s, a); old = now
        time.sleep(1.)


def replay(a):
    """For a plate of which all recordings were measured already: one method chooses from them step by step, as if they were taken now."""
    import numpy as np
    ais, s = check(a); have = s['there_healthy'] & s['there_new'] & (s['healthy_bad'] == 0); scan = ais.scan(s['new'], s['healthy'], have, s['places'], s['thickness']); p = ais.method(a.method); show = {int(v) for v in a.show.split(',')}|{a.recordings}; order = []
    if hasattr(p, 'repeats'): p.repeats = [a.draw]
    if hasattr(p, 'reset'):
        from types import SimpleNamespace
        p.reset([SimpleNamespace(id=Path(a.folder).name, defects=[])], [0])
    from reconstruction_ai.large.core import OPT
    for k in range(1, a.recordings+1):
        o = scan.next(p)
        if o is None: break
        scan.take(o); order.append(OPT.name(o))
        if k in show: result(ais, s, scan, k, None, a, Path(a.folder)/'result', '_'+a.method.replace(' ', '_'))
    print('order:', ', '.join(order)); (Path(a.folder)/'result'/f"order_{a.method.replace(' ', '_')}.json").write_text(json.dumps(order), encoding='utf-8')


def main():
    p = argparse.ArgumentParser(prog='python -m take_home', description='Reads real scans, draws the map and names the next recording.'); S = p.add_subparsers(dest='what', required=True); methods = ('adaptive', 'pattern', 'old list', 'new list', 'random')
    for n, f, h in (('check', check, 'only look for mistakes in the recordings'), ('next', next_, 'map from the recordings that are there, and the next recording'), ('watch', watch, 'the same after every new file, until Ctrl+C'), ('replay', replay, 'a fully measured plate: a method chooses step by step')):
        q = S.add_parser(n, help=h); q.set_defaults(run=f); q.add_argument('folder'); q.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu')); q.add_argument('--method', default='adaptive', choices=methods); q.add_argument('--reconstruction', help='another reconstruction AI, for example a fine-tuned one')
        if n == 'replay': q.add_argument('--recordings', type=int, default=30); q.add_argument('--show', default='1,3,5,10,20,30', help='after which recordings a map is saved'); q.add_argument('--draw', type=int, default=0, help='another random order (only for random)')
    q = S.add_parser('selftest', help='the same inputs must give the same maps as on Wemby'); q.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu')); q.add_argument('--quick', action='store_true'); q.set_defaults(run=lambda a: __import__('take_home.selftest', fromlist=['x']).main(a))
    q = S.add_parser('game', help='for visitors: find the hidden holes against the adaptive AI'); q.add_argument('--device', default='auto', choices=('auto', 'cuda', 'cpu')); q.add_argument('--recordings', type=int, default=10); q.add_argument('--plate', choices=('P02', 'P03', 'P04', 'P05', 'P06')); q.set_defaults(run=lambda a: __import__('take_home.game', fromlist=['x']).main(a))
    a = p.parse_args(); a.run(a)


if __name__ == '__main__': main()
