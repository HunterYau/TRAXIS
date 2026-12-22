"""Second, shorter calibration-plate check: noise allowance, active layouts and noise draws. No methods are compared."""
import json
import sys

import numpy as np
import torch

from .engine import run
from .guard import Guard
from .options import OptionTester
from .score import SmoothTruth, Truth, combine
from .setup import HERE, build_options, load_config, seed_of
from .world import Bank, make_split, option_recordings


def allowance(cfg, opt, bank, plates, g, extras=(.02, .035, .05)):
    truths = [Truth(cfg, p.defects) for p in plates]; n = np.array([len(p.defects) for p in plates]); counts = [2, 5, 8, 12, 16, 20, 25, 30]; rows = []
    for extra in extras:
        bank.sd2 = torch.tensor(cfg['world']['noise'], device='cuda').square()+extra**2; sc, brier, ess = [], [], []
        for rep in range(2):
            order = np.stack([np.random.default_rng(seed_of('cal', p.id, rep)).permutation(280) for p in plates])
            class Fixed:
                needs_maps = False
                def __call__(self, v): return order[:, v.count]
            def hook(s):
                if s.count in counts:
                    m = s.maps()['probability'].cpu().numpy(); brier.append([((m[i]-t.cover)**2).sum()/max(1, t.cover.sum()) for i, t in enumerate(truths) if n[i]]); ess.append(float((1/torch.softmax(s.logw, 1).square().sum(1)).median()))
            sc.append(combine(cfg, run(cfg, bank, plates, truths, [rep]*len(plates), Fixed(), 30, counts, guard=g, hook=hook)['errors'])[n > 0])
        rows.append(dict(extra_noise=extra, counts=counts, damaged_score=np.round(np.mean(sc, (0, 1)), 3).tolist(), mean=round(float(np.mean(sc)), 4), map_error=round(float(np.mean(brier)), 4), effective_layouts=np.round(ess[:len(counts)], 1).tolist()))
        print(json.dumps(rows[-1]), flush=True)
    return rows


def option_checks(cfg, opt, bank, plates, g):
    out = []; full = OptionTester(bank, 10**9); rng = np.random.default_rng(1)
    for k in (0, 1, 2, 4, 8, 20):
        row = {}; res = {}
        for i in (3, 5, 8, 10, 13):
            p = plates[i]; lw = bank.start(1)[0]; y0 = option_recordings(cfg, opt, p, 1, 'past')[0]
            for o in np.random.default_rng(seed_of('opt', i)).permutation(280)[:k]: bank.update(lw, int(o), y0[o])
            t = SmoothTruth(cfg, p.defects, 'cuda'); a = t.sums_of_atoms(bank); y = torch.tensor(option_recordings(cfg, opt, p, 8, k), device='cuda'); some = rng.permutation(280)[:8]; s, _ = full.slow(lw, t, y[:1], some)
            for M in (16384, 65536, 200000):
                f, _ = OptionTester(bank, M).improvements(lw, a, t, y[:1]); res.setdefault(M, []).append([float((f[0, some]-s[0]).square().mean().sqrt()), float(s.std())])
            f, _ = OptionTester(bank, 65536).improvements(lw, a, t, y)
            for d in (2, 4):
                A, B = f[:d].mean(0), f[4:4+d].mean(0); r = [torch.argsort(torch.argsort(v)).float() for v in (A, B)]
                res.setdefault(f'draws{d}', []).append([float(torch.corrcoef(torch.stack(r))[0, 1]), float((B[A.argmax()]-B.mean())/(B.max()-B.mean()).clamp_min(1e-9))])
            g.check()
        row = dict(after=k, spread=round(float(np.mean([v[1] for v in res[16384]])), 4), error={M: round(float(np.mean([v[0] for v in res[M]])), 5) for M in (16384, 65536, 200000)},
                   draws={d: dict(rank_agreement=round(float(np.mean([v[0] for v in res[f'draws{d}']])), 2), share_of_best_gain_kept=round(float(np.mean([v[1] for v in res[f'draws{d}']])), 2)) for d in (2, 4)})
        out.append(row); print(json.dumps(row), flush=True)
    return out


if __name__ == '__main__':
    cfg = load_config(); opt = build_options(cfg); cfg['bank'].update(pairs=1600000, triples=2334464)
    with Guard(cfg, 'calibrate') as g:
        bank = Bank(cfg, 'cuda', opt); plates = make_split(cfg, opt, 'calibration'); res = dict(layouts=bank.count, allowance=allowance(cfg, opt, bank, plates, g))
        bank.sd2 = torch.tensor(cfg['world']['noise'], device='cuda').square()+.035**2; res['option_checks'] = option_checks(cfg, opt, bank, plates, g)
    (HERE/'results/calibration.json').write_text(json.dumps(res, indent=1))
