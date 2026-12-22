"""Builds the good fixed list (no reverses) from training plates only: at each step, take the option that helps most on average.
Its first 2-3 entries, with backups that avoid the same sensors, are the shared start of the rule and the selector."""
import json

import numpy as np
import torch

from .guard import Guard
from .options import OptionTester
from .score import SmoothTruth
from .setup import HERE, build_options, load_config
from .world import Bank, make_split, option_recordings, recordings


def main(per_kind=8, steps=50):
    cfg = load_config(); opt = build_options(cfg); slots, curve = [], []
    with Guard(cfg, 'design') as g:
        bank = Bank(cfg, 'cuda', opt); train = make_split(cfg, opt, 'train'); plates = [p for k in (1, 2, 3) for p in [q for q in train if len(q.defects) == k][:per_kind]]; T = OptionTester(bank)
        smooth = [SmoothTruth(cfg, p.defects, 'cuda') for p in plates]; y0 = [recordings(cfg, opt, p, 'design') for p in plates]; lw = bank.start(len(plates)); used = np.zeros(opt.n, bool)
        for k in range(steps):
            total = torch.zeros(opt.n, device='cuda'); base = 0.
            for i, p in enumerate(plates):
                y = torch.tensor(option_recordings(cfg, opt, p, 2, ('design', k)), device='cuda'); d, b = T.improvements(lw[i], smooth[i].sums_of_atoms(bank), smooth[i], y, k); total += d.mean(0); base += float(b)
                g.check()
            gain = (total/len(plates)).cpu().numpy(); gain[used | used[opt.reverse]] = -np.inf; order = np.argsort(-gain, kind='stable'); o = int(order[0]); mine = {opt.tx[o], opt.rx[o]}
            backups = [int(b) for b in order[1:] if np.isfinite(gain[b]) and not {opt.tx[b], opt.rx[b]} & mine][:8] if k < 5 else []
            slots.append([o]+backups); used[o] = True; curve.append(round(base/len(plates), 4))
            for i in range(len(plates)): bank.update(lw[i], o, y0[i][o])
            if k % 10 == 0: print(k, opt.name(o), curve[-1], flush=True)
    out = dict(slots=slots, names=[opt.name(s[0]) for s in slots], smooth_score_before_each_step=curve, plate_ids=[p.id for p in plates], source='training plates only')
    (HERE/'results/design.json').write_text(json.dumps(out)); print(out['names'][:12], curve)


if __name__ == '__main__': main()
