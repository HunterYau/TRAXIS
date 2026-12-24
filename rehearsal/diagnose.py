"""Why does the adaptive AI stop improving? Validation and training plates only.  python -B -m rehearsal.diagnose
On the same states (from random scans): real improvement of the next measurement picked by each method, and how well improvements can be predicted."""
import json

import numpy as np
import torch

from adaptive_ai.methods import Random
from adaptive_ai.rule import choose
from adaptive_ai.score import SmoothTruth

from .common import CFG, Guard, OPT, RESULTS, clean, main, save_json
from .connect import RealScans, encode_plates
from .pick import FOLDER, geometry, link_up, load_selector
from .plates import Plates


def run(name='s0', counts=(0, 1, 3, 6, 10, 16, 24)):
    from types import SimpleNamespace as NS
    with Guard('diagnose choices') as g:
        link = link_up(); geo = geometry(); sel = load_selector(name, geo); P = Plates('pick_validation'); idx = [i for i, d in enumerate(P.defects) if len(d)]; T = [SmoothTruth(CFG, P.defects[i], 'cuda') for i in idx]; allg = {}; out = {}
        for draw in (0, 1):                                                   # the same scan with another noise and sensor draw
            enc, en = encode_plates(link, P, idx, draw); s = RealScans(link, enc, en, range(len(idx))); pol = Random(OPT, False); pol.repeats = [77]*len(idx); pol.reset([NS(id=P.ids[i]) for i in idx], [0]*len(idx))
            for k in range(max(counts)+1):
                if k in counts:
                    v = s.view(); x, sc, _ = sel.scores(v); pick = dict(adaptive=choose(sc, v.remaining, geo.tie), rule=choose(x['rule'], v.remaining, geo.tie)); G = torch.full((len(idx), OPT.n), float('nan'))
                    for i, t in enumerate(T): o = np.flatnonzero(v.remaining[i].cpu().numpy()); G[i, o] = s.what_if(i, o, t)[0].float().cpu(); g.check()
                    allg[draw, k] = G; r = torch.arange(len(idx)); sc, ru = sc.cpu(), x['rule'].cpu(); c = lambda a: float(np.mean([np.corrcoef(a[i][~G[i].isnan()], G[i][~G[i].isnan()])[0, 1] for i in range(len(idx))]))
                    if draw == 0: out[k] = dict(random_choice=float(G.nanmean()), rule_choice=float(G[r, pick['rule'].cpu()].mean()), adaptive_choice=float(G[r, pick['adaptive'].cpu()].mean()), best_choice=float(torch.nan_to_num(G, nan=-9).amax(1).mean()), spread_of_improvements=float(np.nanstd(G.numpy(), 1).mean()), correlation_adaptive=c(sc), correlation_rule=c(ru), reverse_mean=float(np.nanmean(np.where(v.acquired[:, geo.rev].cpu().numpy(), G.numpy(), np.nan))) if k else None)
                if k < max(counts): s.acquire(pol(s.view(False)))
        for k in counts: a, b = allg[0, k], allg[1, k]; m = ~a.isnan(); out[k]['same_scan_other_noise_correlation'] = float(np.mean([np.corrcoef(a[i][m[i]], b[i][m[i]])[0, 1] for i in range(len(idx))])); out[k]['gain_of_best_choice_under_other_noise'] = float(b[torch.arange(len(idx)), torch.nan_to_num(a, nan=-9).argmax(1)].mean()); print(k, {q: None if v is None else round(v, 4) for q, v in out[k].items()})
        save_json(RESULTS/f'diagnose_{name}.json', clean(out))


if __name__ == '__main__': import sys; main(lambda: run(*sys.argv[1:2]))
