"""Runs scans. Two separate sides:

* SelectorView: everything a selector may see. Recordings that were not acquired are not in it.
* Scans (offline): holds the hidden recordings and the truth, hands out one recording when it is acquired.
"""
from dataclasses import dataclass

import numpy as np
import torch

from .score import TERMS, strict
from .world import recordings


@dataclass
class SelectorView:
    maps: dict                    # probability, loss, depth, variance: [B, S, S], from acquired recordings only
    recordings: torch.Tensor      # [B, 280, 6], zero where nothing was acquired
    acquired: torch.Tensor        # [B, 280] bool
    remaining: torch.Tensor       # [B, 280] bool: may still be measured
    missing_sensors: torch.Tensor # [B, 8] bool
    history: list                 # B lists of option numbers in order
    count: int


class Scans:
    def __init__(self, bank, plates, hidden, available=None, missing_sensors=None):
        """hidden [B, 280, 6]: the recording each option would give (numpy)."""
        self.bank = bank; self.plates = plates; self._hidden = torch.as_tensor(np.asarray(hidden), device=bank.device); b, o = len(plates), bank.opt.n; self.b = b
        self.logw = bank.start(b); self.acquired = torch.zeros(b, o, dtype=torch.bool, device=bank.device)
        self.allowed = torch.ones(b, o, dtype=torch.bool, device=bank.device) if available is None else torch.as_tensor(np.asarray(available), device=bank.device)
        self.missing = torch.zeros(b, len(bank.opt.sensors), dtype=torch.bool, device=bank.device) if missing_sensors is None else torch.as_tensor(np.asarray(missing_sensors), device=bank.device)
        self.seen = torch.zeros(b, o, self._hidden.shape[-1], device=bank.device); self.history = [[] for _ in plates]; self.count = 0; self._maps = None

    def maps(self):
        if self._maps is None: self._maps = self.bank.maps(self.logw)
        return self._maps

    def view(self, with_maps=True, change=None):
        """change: optional function on the maps the selector sees (overconfidence test); it never changes the scored maps."""
        m = self.maps() if with_maps else None
        if change and m: m = change(m)
        return SelectorView(m, self.seen, self.acquired, self.allowed & ~self.acquired, self.missing, self.history, self.count)

    def acquire(self, options):
        for i, o in enumerate(options):
            o = int(o)
            if self.acquired[i, o] or not self.allowed[i, o]: raise ValueError(f'{self.bank.opt.name(o)} is not available')
            y = self._hidden[i, o]; self.bank.update(self.logw[i], o, y); self.seen[i, o] = y; self.acquired[i, o] = True; self.history[i].append(o)
        self.count += 1; self._maps = None


def score_maps(cfg, maps, truths):
    p, l, d = (maps[k].float().cpu().numpy() for k in ('probability', 'loss', 'depth')); return [strict(cfg, p[i], l[i], d[i], t) for i, t in enumerate(truths)]


FACTS = ('found', 'missed', 'false', 'location_mm', 'diameter_mm', 'depth_mm', 'depth_bias_mm')


def run(cfg, bank, plates, truths, draws, policy, steps, counts, available=None, missing=None, change=None, guard=None, offline=None, hook=None):
    """One batch of scans with one policy. Returns errors [B, counts, 7], facts [B, counts, 7], targets met [B, counts], options [B, steps].

    Put scans with the same missing sensors in one batch: when one runs out of options, the batch ends.

    policy(view) -> options. offline(scans) -> options is only for the oracle. hook(scans) runs before each choice."""
    b = len(plates); opt = bank.opt; hidden = np.stack([recordings(cfg, opt, p, k) for p, k in zip(plates, draws)]); s = Scans(bank, plates, hidden, available, missing)
    err = np.full((b, len(counts), 7), np.nan, np.float32); fact = np.full_like(err, np.nan); ok = np.zeros((b, len(counts)), bool); chosen = np.full((b, steps), -1, np.int16)
    if policy is not None and hasattr(policy, 'reset'): policy.reset(plates, draws)
    for k in range(steps+1):
        if guard: guard.check()
        if k in counts:
            j = counts.index(k)
            for i, (e, f, g) in enumerate(score_maps(cfg, s.maps(), truths)): err[i, j] = [e[t] for t in TERMS]; fact[i, j] = [f[t] for t in FACTS]; ok[i, j] = g
        if hook: hook(s)
        if k == steps: break
        try: pick = offline(s) if offline else policy(s.view(getattr(policy, 'needs_maps', True), change))
        except LookupError: break                    # no option left: later counts stay empty (NaN) and are reported as unavailable
        pick = [int(v) for v in pick]; chosen[:, k] = pick; s.acquire(pick)
    return dict(errors=err, facts=fact, met=ok, options=chosen)


def overconfident(maps, strength=2.5):
    """What a selector would see if the reconstruction were too sure of itself: probabilities pushed to 0 or 1, variance cut.
    Only the selector's view changes; scoring always uses the real maps."""
    p = maps['probability'].clamp(1e-5, 1-1e-5); q = torch.sigmoid(torch.logit(p)*strength); return {'probability': q, 'loss': q*maps['depth'], 'depth': maps['depth'], 'variance': maps['variance']/strength**2}
