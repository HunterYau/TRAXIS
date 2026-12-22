"""Does the practice world behave sensibly? Uses only the calibration plates and random measurements; no methods are compared.

Also chooses two reconstructor settings here, before any comparison: how many layouts, and the extra noise allowance that
covers the fact that no layout is exactly right."""
import copy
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

COUNTS = [0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 100, 280]


def main(sizes=((800000, 1134464), (2400000, 3534464)), extras=(.02, .05, .1, .2)):
    cfg0 = load_config(); opt = build_options(cfg0); rows = []; report = {}
    with Guard(cfg0, 'sanity') as g:
        for pairs, triples in sizes:
            cfg = copy.deepcopy(cfg0); cfg['bank'].update(pairs=pairs, triples=triples); bank = Bank(cfg, 'cuda', opt); plates = make_split(cfg, opt, 'calibration'); truths = [Truth(cfg, p.defects) for p in plates]; n = np.array([len(p.defects) for p in plates])
            order = np.stack([np.random.default_rng(seed_of('sanity', p.id)).permutation(280) for p in plates])
            for extra in extras:
                bank.sd2 = torch.tensor(cfg['world']['noise'], device='cuda').square()+extra**2; ess = []
                class Fixed:
                    needs_maps = False
                    def __call__(self, v): return order[:, v.count]
                def hook(s):
                    if s.count in COUNTS: ess.append(float((1/torch.softmax(s.logw, 1).square().sum(1)).median()))
                r = run(cfg, bank, plates, truths, [0]*len(plates), Fixed(), 280, COUNTS, guard=g, hook=hook); sc = combine(cfg, r['errors'])
                row = dict(layouts=bank.count, extra_noise=extra, counts=COUNTS, score={k: np.round(sc[n == k].mean(0), 3).tolist() for k in range(4)}, damaged=np.round(sc[n > 0].mean(0), 3).tolist(),
                           targets_met=np.round(r['met'][n > 0].mean(0), 2).tolist(), effective_layouts=[round(v, 1) for v in ess]); rows.append(row); print(json.dumps(row), flush=True)
            if pairs == sizes[0][0]:
                # fast option testing against the slow full version, early and late in a scan, and how stable two noise draws are
                bank.sd2 = torch.tensor(cfg['world']['noise'], device='cuda').square()+.05**2; T = OptionTester(bank); full = OptionTester(bank, 10**9); rng = np.random.default_rng(1)
                for k in (0, 1, 3, 10, 30):
                    c, st = [], []
                    for i in (3, 8, 13):
                        p = plates[i]; lw = bank.start(1)[0]; y0 = option_recordings(cfg, opt, p, 1, 'past')[0]
                        for o in order[i][:k]: bank.update(lw, int(o), y0[o])
                        t = SmoothTruth(cfg, p.defects, 'cuda'); a = t.sums_of_atoms(bank); y = torch.tensor(option_recordings(cfg, opt, p, 4, k), device='cuda'); f, _ = T.improvements(lw, a, t, y); some = rng.permutation(280)[:20]
                        s, _ = full.slow(lw, t, y[:1], some); c.append([float((f[0, some]-s[0]).abs().max()), float(s.std())]); ra = [torch.argsort(torch.argsort(v)).float() for v in (f[:2].mean(0), f[2:].mean(0))]; st.append(float(torch.corrcoef(torch.stack(ra))[0, 1])); g.check()
                    report[f'after_{k}'] = dict(largest_fast_error=round(max(v[0] for v in c), 5), typical_spread_between_options=round(float(np.mean([v[1] for v in c])), 5), rank_agreement_draws_12_vs_34=round(float(np.mean(st)), 3)); print(k, report[f'after_{k}'], flush=True)
            del bank; torch.cuda.empty_cache()
    (HERE/'results/sanity.json').write_text(json.dumps(dict(rows=rows, fast_option_check=report), indent=1))


if __name__ == '__main__': main()
