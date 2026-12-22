"""Tunes the uncertainty rule on validation plates, so the learned selector is compared with a decent version of it."""
import copy
import json
import sys

import numpy as np

from .engine import run
from .guard import Guard
from .methods import Rule, load_design
from .rule import Geometry
from .score import Truth, combine
from .setup import HERE, build_options, load_config
from .train import DESIGN
from .world import Bank, make_split


def main(trials):
    cfg = load_config(); opt = build_options(cfg); rows = []; counts = list(range(1, 31))
    with Guard(cfg, 'tune rule', reserve=1800) as g:
        bank = Bank(cfg, 'cuda', opt); plates = [p for p in make_split(cfg, opt, 'validation') if len(p.defects)]; truths = [Truth(cfg, p.defects) for p in plates]
        def trial(start=3, **kw):
            c = copy.deepcopy(cfg); c['rule'].update(kw); pol = Rule(Geometry(c, opt, 'cuda'), load_design(opt, DESIGN, start))
            sc = np.concatenate([combine(cfg, run(cfg, bank, plates[i:i+15], truths[i:i+15], ['val-0']*15, pol, 30, counts, guard=g)['errors']) for i in (0, 15)]); rows.append(dict(kw, start=start, main=round(float(sc.mean()), 4), se=round(float(sc.mean(1).std(ddof=1)/30**.5), 4))); print(rows[-1], flush=True); return rows[-1]['main']
        for kw in trials: trial(**json.loads(kw))
    path = HERE/'results/tune_rule.json'; old = json.loads(path.read_text())['rows'] if path.exists() else []; path.write_text(json.dumps(dict(rows=old+rows, plates=[p.id for p in plates]), indent=1))


if __name__ == '__main__': main(sys.argv[1:])      # e.g. '{"focus": 2, "start": 2}'
