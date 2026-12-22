"""Step 4: does choosing well matter at all? Oracle against random on validation plates."""
import json

import numpy as np

from .engine import run
from .guard import Guard
from .methods import Oracle, Random
from .rule import Geometry
from .score import SmoothTruth, Truth, combine
from .setup import HERE, build_options, load_config
from .world import Bank, make_split


def main():
    cfg = load_config(); opt = build_options(cfg); counts = [1, 2, 3, 5, 8, 12, 16, 20, 25, 30]; out = {'counts': counts}
    with Guard(cfg, 'oracle_check') as g:
        bank = Bank(cfg, 'cuda', opt); geo = Geometry(cfg, opt, 'cuda'); val = make_split(cfg, opt, 'validation'); plates = [p for k in (1, 2, 3) for p in [q for q in val if len(q.defects) == k][:5]]
        truths = [Truth(cfg, p.defects) for p in plates]; smooth = [SmoothTruth(cfg, p.defects, 'cuda') for p in plates]; n = np.array([len(p.defects) for p in plates]); g.check()
        o = run(cfg, bank, plates, truths, [0]*15, None, 30, counts, guard=g, offline=Oracle(bank, geo, smooth)); so = combine(cfg, o['errors']); sr = []
        for r in range(4):
            pol = Random(opt); pol.repeats = [r]*15; sr.append(combine(cfg, run(cfg, bank, plates, truths, [0]*15, pol, 30, counts, guard=g)['errors']))
        sr = np.mean(sr, 0); d = so.mean(1)-sr.mean(1)
        out.update(oracle=np.round(so.mean(0), 3).tolist(), random_no_reverses=np.round(sr.mean(0), 3).tolist(), by_defects={int(k): dict(oracle=np.round(so[n == k].mean(0), 3).tolist(), random=np.round(sr[n == k].mean(0), 3).tolist()) for k in (1, 2, 3)},
                   mean_difference=round(float(d.mean()), 4), standard_error=round(float(d.std(ddof=1)/len(d)**.5), 4), plates_where_oracle_wins=int((d > 0).sum()), plates=len(d), plate_ids=[p.id for p in plates], oracle_targets=np.round(o['met'].mean(0), 2).tolist())
    (HERE/'results/oracle_check.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=0))


if __name__ == '__main__': main()
