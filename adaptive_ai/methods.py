"""The measurement methods being compared. Every one only sees a SelectorView, except the oracle, which cheats on purpose."""
import json

import numpy as np
import torch

from .options import OptionTester
from .rule import choose, rule_score
from .setup import seed_of


def unsure(maps, size=64):
    """How unsure the map is, from the full-size maps."""
    u = maps['variance'].clamp_min(0).sqrt()+maps['probability']*(1-maps['probability']); k = u.shape[-1]//size
    return torch.nn.functional.avg_pool2d(u[:, None], k)[:, 0]


def some_left(view):
    if not view.remaining.any(1).all(): raise LookupError('no option left')


class FixedList:
    """Fixed order without reverses. slots: one list per position; the first entry is the choice, the rest are backups.
    If missing sensors use up the list, it continues in one fixed shuffled order."""
    needs_maps = False

    def __init__(self, opt, slots): self.opt = opt; self.slots = slots; self.length = len(slots); self.rest = np.random.default_rng(seed_of('after the fixed list')).permutation(opt.n).tolist()

    def __call__(self, view):
        rem = view.remaining.cpu().numpy(); acq = view.acquired.cpu().numpy(); out = []
        for i in range(len(rem)):
            ok = lambda o: rem[i, o] and not acq[i, self.opt.reverse[o]]
            pick = next((o for o in self.slots[view.count] if ok(o)), None) if view.count < self.length else None
            if pick is None: pick = next((o for o in [s[0] for s in self.slots]+self.rest if ok(o)), None)
            if pick is None: raise LookupError('fixed list has no available option left')
            out.append(pick)
        return out


class Random:
    needs_maps = False

    def __init__(self, opt, reverses=False, start=None, name='random'): self.opt = opt; self.rev = reverses; self.start = start; self.name = name; self.repeats = None

    def reset(self, plates, draws):
        reps = self.repeats if self.repeats is not None else [0]*len(plates)
        self.order = [np.random.default_rng(seed_of('random-order', p.id, int(r), 'all' if self.rev else 'no reverses')).permutation(self.opt.n) for p, r in zip(plates, reps)]

    def __call__(self, view):
        if self.start and view.count < self.start.length: return self.start(view)
        rem = view.remaining.cpu().numpy(); acq = view.acquired.cpu().numpy()
        ok = rem if self.rev else rem & ~acq[:, self.opt.reverse]
        if not ok.any(1).all(): raise LookupError('no option left')
        return [int(o[ok[i, o]][0]) for i, o in enumerate(self.order)]


class Rule:
    needs_maps = True

    def __init__(self, geo, start=None): self.geo = geo; self.start = start

    def __call__(self, view):
        if self.start and view.count < self.start.length: return self.start(view)
        some_left(view); return choose(rule_score(self.geo, unsure(view.maps), view.acquired), view.remaining, self.geo.tie).tolist()


class Oracle:
    """Greedy and cheating: tries every remaining option with its real hidden recording and the truth. A reference, not a guaranteed limit."""

    def __init__(self, bank, geo, smooth): self.t = OptionTester(bank); self.geo = geo; self.smooth = smooth; self.cache = {}

    def __call__(self, scans):
        pick = []
        if not (scans.allowed & ~scans.acquired).any(1).all(): raise LookupError('no option left')
        for i, p in enumerate(scans.plates):
            if p.id not in self.cache: self.cache[p.id] = self.smooth[i].sums_of_atoms(scans.bank)
            g, _ = self.t.improvements(scans.logw[i], self.cache[p.id], self.smooth[i], scans._hidden[i][None], scans.count)
            pick.append(int(choose(g, (scans.allowed & ~scans.acquired)[i:i+1], self.geo.tie)))
        return pick


def load_design(opt, path, length=None):
    if length == 0: return None                     # no fixed start
    d = json.loads(path.read_text()); slots = d['slots'][:length] if length else d['slots']; return FixedList(opt, slots)
