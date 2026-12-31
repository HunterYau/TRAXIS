"""Used once on Wemby's graphics card: reference values for the self-test and the example scans. The maps come from the ORIGINAL test program (ad.Bench, ad.Scans) with the ORIGINAL files, and must equal those of take_home (up to the limits of the self-test: the correction chooses between nearly equal first guesses, and the last digits decide).
  python -m take_home.make_selftest PLATES-REAL OUT DRAW"""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from adaptive_ai import selector as Sel
from reconstruction_ai.large import adaptive as ad
from reconstruction_ai.large.adaptive_final import MAIN
from reconstruction_ai.large.retrain import condition
from reconstruction_ai.large.store import Pool, Store
from . import example
from .ai import AIs, ai_folder
from .selftest import AT, LIMITS

if __name__ == '__main__':
    PLATES, OUT, DRAW = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); A = AIs('cuda'); L = ad.Link([ai_folder()/'originals/reconstruction_tuned.pt']); L.level = A.link.level.clone(); ours, _ = Sel.load(ai_folder()/'originals/adaptive_selector.pt', A.geo); S = Store(PLATES); names = ['P02', 'P03', 'P04', 'P05', 'P06']; at = [S.at[f'real:{n}'] for n in names]; P = Pool(S, at, len(at)); b = ad.Bench(L, P, range(5), case=MAIN if MAIN in ('real life',) else 'real life', draw=DRAW, differences=condition(example.MAIN, L.settings['differences']))
    order = [[] for _ in names]; maps = {k: [] for k in ('probability', 'depth', 'loss', 'variance')}; X = {}; E = dict(plates=np.array(names), draw=DRAW)
    for i, n in enumerate(names):
        s = ad.Scans(b, [i]); m = []
        for k in range(1, 31):
            s.acquire(ours(s.view()))
            if k in AT: m.append({q: v[0].float().cpu().numpy() for q, v in s.maps().items()})
        E[f'{n}_order'] = np.array(s.history[0]); [E.__setitem__(f'{n}_{q}', np.stack([v[q] for v in m]).astype(np.float32)) for q in m[0]]; E[f'{n}_holes'] = np.array(P.defects[i]); X[f'{n}_new'], X[f'{n}_healthy'] = b.raw[i].float().cpu().numpy(), b.base[i].float().cpu().numpy()
        t = A.scan(X[f'{n}_new'], X[f'{n}_healthy'], np.ones(280, bool)); far = 0.
        for k, o in enumerate(s.history[0], 1):
            t.take(o)
            if k in AT: far = max(far, float(np.abs(t.numpy()['probability']-E[f'{n}_probability'][AT.index(k)]).max()))
        print(n, 'take_home against the original program: largest difference of the probability', far, flush=True); assert far < LIMITS['probability']
    OUT.mkdir(parents=True, exist_ok=True); np.savez(OUT/'scans.npz', **X); np.savez_compressed(OUT/'expected.npz', **E); print('GPU memory', torch.cuda.max_memory_reserved()/2**30)
    home = OUT.parent/'example_scans'; assert not home.exists() or not any(home.iterdir()), 'empty example_scans first, otherwise old files stay between the new ones'; every = list(range(280)); order = A.setup['orders']['my pattern']          # the same scans as CSV files, as if a generator and amplifier with other volts had made them
    for n, folder, new, times, files in (('P05', 'P05_all_recordings', every, 37., 'all'), ('P02', 'P02_12_recordings', order[:12], 37., 'one'), ('P03', 'P03_35_recordings', order[:35], .5, 'one'), ('P06', 'P06_start_with_nothing', [], 37., 'one')):
        f = home/folder; example.write(f/'healthy', X[f'{n}_healthy']*times, every, 'all', 9); (f/'new').mkdir(exist_ok=True); example.write(f/'new', X[f'{n}_new']*times, new, files, 9); example.facts(f, scan=f'{n}, example', what='SIMULATED example, no real measurement', filter_needed=False); (f/'made_with.json').write_text(json.dumps(dict(volts_times=times, true_holes=E[f'{n}_holes'].tolist())))
