"""Writes simulated scans in the CSV format of the real ones. Needs a converted plate folder (finetune/plates-real, or TRAXIS-ai/plates).

  python -m take_home.example PLATES real:P05 OUT --draw 9 --new all|pattern|none|first:12 [--gain 37] [--files one|all]"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reconstruction_ai.large.core import DT, FREQ, KHZ, OPT, T, load_settings
from reconstruction_ai.large.examples import Effects, fixed_scan
from reconstruction_ai.large.retrain import numbers
from reconstruction_ai.large.store import Pool, Store
from reconstruction_ai.large.varied import fixed

MAIN = 'all small'


def volts(plates, name, draw, settings, dev, differences=MAIN):
    """One simulated scan as in the tests: full real-life effects, small differences between the two plates. -> new, healthy [280, 2000] volts, there [280], true holes"""
    S = Store(plates); i = next(k for k, p in enumerate(S.plates) if p['id'] == name); P = Pool(S, [i], 1, dev); fx = Effects(settings, P.unit, dev); fx.varied = lambda b, gen, names: fixed(numbers(f'{names[0]}, draw {names[1]}', differences, settings['differences']), dev)          # retrain.condition on any device
    raw, base, have, *_ = fixed_scan(P, 0, fx, 'real life', draw); return raw.float().cpu().numpy(), base.float().cpu().numpy(), have.cpu().numpy(), np.asarray(P.defects[0]).tolist()


def write(folder, y, which, files='one', digits=7, dt=DT, start=0.):
    """y [280, N] volts -> CSV files. files: 'one' = a file per recording, 'all' = a file per sender and frequency"""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); us = [f'{(start+k*dt)*1e6:.7g}' for k in range(y.shape[1])]
    if files == 'one':
        for o in which: (folder/f'P{OPT.tx[o]+1}_P{OPT.rx[o]+1}_{KHZ[FREQ[o]]}.csv').write_text('time_us,volt\n'+'\n'.join(f'{t},{v:.{digits}g}' for t, v in zip(us, y[o]))+'\n')
        return
    for s in range(8):
        for f in range(5):
            q = [o for o in which if OPT.tx[o] == s and FREQ[o] == f]
            if q: (folder/f'P{s+1}_{KHZ[f]}.csv').write_text('time_us,'+','.join(f'P{OPT.rx[o]+1}' for o in q)+'\n'+'\n'.join(f'{t},'+','.join(f'{v:.{digits}g}' for v in row) for t, row in zip(us, y[q].T))+'\n')


def facts(folder, **k): Path(folder).mkdir(parents=True, exist_ok=True); (Path(folder)/'scan.json').write_text(json.dumps(k, indent=1))


def main():
    p = argparse.ArgumentParser(); p.add_argument('plates'); p.add_argument('name'); p.add_argument('out'); p.add_argument('--draw', type=int, default=0); p.add_argument('--new', default='all'); p.add_argument('--gain', type=float, default=1.); p.add_argument('--files', default='all', choices=('one', 'all')); p.add_argument('--device', default='cpu'); a = p.parse_args()
    from .ai import ai_folder
    s = json.loads((ai_folder()/'settings.json').read_text()); raw, base, have, holes = volts(a.plates, a.name, a.draw, s, a.device); q = np.flatnonzero(have).tolist(); order = json.loads((ai_folder()/'setup.json').read_text())['orders']['my pattern']; new = {'all': q, 'none': [], 'pattern': order[:30]}.get(a.new) if ':' not in a.new else order[:int(a.new.split(':')[1])]
    write(Path(a.out)/'healthy', base*a.gain, q, a.files); (Path(a.out)/'new').mkdir(parents=True, exist_ok=True); write(Path(a.out)/'new', raw*a.gain, new, a.files); facts(a.out, scan=f'{a.name.split(":")[-1]}, example', what='SIMULATED example, no real measurement', filter_needed=False); print(a.name, 'true holes (x, y, width, depth in mm):', holes)


if __name__ == '__main__': main()
