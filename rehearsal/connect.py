"""Connects the two AIs: reconstruction models behind the adaptive AI's own view, score and matching rules.

Linked = adaptive_ai.adapter.RealReconstructor plus what the real models need here: signals already scaled with the model's own frozen
scales, a baseline flag per plate (a missing healthy recording is flagged, never passed off as "no change"), one fixed starting map
for zero measurements, and a fast path for many what-if sets. The model code, the cached-encoding lookup and predict() are reused."""
import json

import numpy as np
import torch

from adaptive_ai.adapter import RealReconstructor
from adaptive_ai.engine import FACTS, SelectorView
from adaptive_ai.score import TERMS, Truth, strict
from reconstruction_ai.model import ModelConfig, build_model
from reconstruction_ai.uncertainty import predict

from .common import CFG, DT, KHZ, OPT, T, scale_table, scaled

SAMPLE = dict(observable='voltage_v', domain_type='simulation')
KEYS = ('probability', 'loss', 'depth', 'variance')


def start_map(all_defects, size=128):
    """The map shown before any measurement: the average artificial TRAINING plate. The four maps agree with each other:
    loss = probability x depth, and variance = spread of the training plates' own depth-loss maps."""
    p = torch.zeros(size, size, dtype=torch.float64); l, q = p.clone(), p.clone()
    for d in all_defects: t = Truth(CFG, d); m = torch.tensor(t.mask, dtype=torch.float64); z = torch.tensor(np.where(t.mask, t.loss/np.maximum(t.cover, 1e-9), 0.)); p += m; l += z; q += z*z
    n = len(all_defects); p, l, q = p/n, l/n, q/n; return dict(probability=p.float(), loss=l.float(), depth=torch.where(p > 0, l/p.clamp_min(1e-12), 0.).float(), variance=(q-l*l).clamp_min(0).float())


def load_models(paths, device='cuda'):
    """Frozen models trained by recon.py -> models, scale record, start map, provenances."""
    Z = [torch.load(p, map_location='cpu', weights_only=True) for p in paths]
    if any(z['scale'] != Z[0]['scale'] for z in Z): raise ValueError('the models were trained with different signal scales')
    models = []
    for z in Z: m = build_model(ModelConfig(**z['model_config'])).to(device).eval(); m.load_state_dict(z['model']); models.append(m.requires_grad_(False))
    return models, json.loads(Z[0]['scale']), Z[0].get('start'), [json.loads(z['provenance']) for z in Z]


class Linked(RealReconstructor):
    def __init__(self, models, scale, start=None, passes=1):
        super().__init__(models, OPT, SAMPLE, DT, 0., scale['rms'], passes, tuple(CFG['setup']['plate_mm']))
        if any(m.config.physics_mode != 'none' for m in models): raise ValueError('physics maps are off: the recordings carry no wave speeds')
        d = self.device; self.table = scale_table(scale).to(d, torch.float32); self.freq = torch.tensor(OPT.freq, device=d); self.start = {k: v.to(d) for k, v in start.items()} if start else None
        self.ctx = torch.tensor([[self.context(o, b) for o in range(OPT.n)] for b in (False, True)], device=d, dtype=torch.float32); self.change_level = None

    def inputs(self, raw, base, options=None):
        """Volts -> [M, 2, T] model input. base None = no healthy recording."""
        return scaled(raw, base, self.freq if options is None else self.freq[torch.as_tensor(options, device=self.device)], self.table)

    @torch.no_grad()
    def encode(self, signals, chunk=280): return super().encode(signals, chunk)

    @torch.no_grad()
    def maps_of(self, sets, encodings, rows, baseline):
        """sets: option numbers per map (any lengths, may be empty); rows: position of each recording in the encodings; baseline: [B] bool."""
        b = len(sets); d = self.device; n = [len(s) for s in sets]; m = max(n)
        if m == 0:
            if self.start is None: raise ValueError('zero measurements need the fixed starting map')
            return {k: v.expand(b, -1, -1).clone() for k, v in self.start.items()}
        if any(len(set(s)) != len(s) for s in sets): raise ValueError('a recording was used twice')
        o = torch.tensor([list(map(int, s))+[0]*(m-len(s)) for s in sets], device=d); r = torch.tensor([list(map(int, s))+[-1]*(m-len(s)) for s in rows], device=d); mask = torch.arange(m, device=d)[None] < torch.tensor(n, device=d)[:, None]; f = torch.as_tensor(np.asarray(baseline), device=d).long()
        obs = dict(signals=torch.zeros(b, m, 2, 64, device=d), context=self.ctx[f[:, None], o]*mask[..., None], observed=mask, thickness_mm=torch.full((b,), self.plate[2], device=d))
        with self._lookup(encodings, r.flatten()): p = predict(self.models, obs, self.passes)
        out = dict(zip(KEYS, (p['footprint'][:, 0], p['depth_mm'][:, 0], p['conditional_depth_mm'][:, 0], p['total_variance_mm2'][:, 0])))
        if min(n) == 0:
            z = torch.tensor([i for i, k in enumerate(n) if k == 0], device=d)
            for k in out: out[k][z] = self.start[k]
        return out

    @torch.no_grad()
    def maps_direct(self, sets, signals, baseline):
        """The same without cached encodings, for checks: signals = list of [M, 2, T]."""
        b = len(sets); m = max(len(s) for s in sets); d = self.device; x = torch.zeros(b, m, 2, T, device=d); c = torch.zeros(b, m, 11, device=d); mask = torch.zeros(b, m, dtype=torch.bool, device=d)
        for i, s in enumerate(sets): x[i, :len(s)] = signals[i]; c[i, :len(s)] = self.ctx[int(baseline[i]), torch.tensor(s, device=d)]; mask[i, :len(s)] = True
        p = predict(self.models, dict(signals=x, context=c, observed=mask, thickness_mm=torch.full((b,), self.plate[2], device=d)), self.passes); return dict(zip(KEYS, (p['footprint'][:, 0], p['depth_mm'][:, 0], p['conditional_depth_mm'][:, 0], p['total_variance_mm2'][:, 0])))


class RealScans:
    """Scans with real models. Holds hidden recordings only as encodings, and hands a policy a SelectorView made from acquired ones."""

    def __init__(self, link, encodings, energy, plates, baseline=None, available=None, missing_sensors=None):
        """encodings: per model a list of [P*280, ...]; energy [P, 280]: strength of the scaled change; plates: index into P for every scan."""
        b = len(plates); d = link.device; self.link = link; self.enc = encodings; self.energy = energy; self.at = list(map(int, plates)); self.b = b; self.baseline = np.ones(b, bool) if baseline is None else np.asarray(baseline, bool)
        self.allowed = torch.ones(b, OPT.n, dtype=torch.bool, device=d) if available is None else torch.as_tensor(np.asarray(available), device=d).clone(); self.missing = torch.zeros(b, 8, dtype=torch.bool, device=d) if missing_sensors is None else torch.as_tensor(np.asarray(missing_sensors), device=d)
        self.acquired = torch.zeros(b, OPT.n, dtype=torch.bool, device=d); self.seen = torch.zeros(b, OPT.n, 6, device=d); self.history = [[] for _ in range(b)]; self.count = 0; self._maps = None

    def rows(self, i, options): return [self.at[i]*OPT.n+int(o) for o in options]

    def maps(self):
        if self._maps is None: self._maps = self.link.maps_of(self.history, self.enc, [self.rows(i, h) for i, h in enumerate(self.history)], self.baseline)
        return self._maps

    def view(self, with_maps=True): return SelectorView(self.maps() if with_maps else None, self.seen, self.acquired, self.allowed & ~self.acquired, self.missing, self.history, self.count)

    def acquire(self, options):
        for i, o in enumerate(options):
            o = int(o)
            if self.acquired[i, o] or not self.allowed[i, o]: raise ValueError(f'{OPT.name(o)} is not available')
            # Without a healthy recording the change is unknown. The selector gets the typical training strength, not zero.
            self.seen[i, o, 0] = self.energy[self.at[i], o] if self.baseline[i] else self.link.change_level[OPT.freq[o]]; self.acquired[i, o] = True; self.history[i].append(o)
        self.count += 1; self._maps = None

    def what_if(self, i, options, truth, batch=96):
        """OFFLINE: smooth-score change of scan i for each option. Past recordings, noise, healthy recordings and the current map stay the same."""
        score = lambda m: truth.score(truth.sums_of_maps(m['probability'], m['loss'])); h = self.history[i]; now = score({k: v[i:i+1] for k, v in self.maps().items()})[0]; out = []
        for j in range(0, len(options), batch): s = [h+[int(o)] for o in options[j:j+batch]]; out.append(score(self.link.maps_of(s, self.enc, [self.rows(i, q) for q in s], [self.baseline[i]]*len(s))))
        return torch.cat(out)-now, now


def encode_plates(link, P, plates, draw=0, healthy=True, **stress):
    """Encodings and change strength of fixed recordings: (encodings, energy [P, 280])."""
    parts, energy = [], []
    for i in plates: a, b = P.fixed(i, draw, **stress); x = link.inputs(a, b if healthy else None); parts.append(link.encode(x)); energy.append(x[:, 1].square().mean(1).sqrt())
    return [[torch.cat([p[m][j] for p in parts]) for j in range(len(parts[0][m]))] for m in range(len(link.models))], torch.stack(energy)


class Judge:
    """Strict errors of the adaptive AI's own score, facts, and the user's targets (which also ask for Dice >= 0.80)."""

    def __init__(self, defects): self.truth = Truth(CFG, defects)

    def __call__(self, maps, i=0):
        p, l, d = (maps[k][i].float().cpu().numpy() for k in ('probability', 'loss', 'depth')); e, f, ok = strict(CFG, p, l, d, self.truth); dice = 1-e['outline'] if len(self.truth.defects) else np.nan
        return dict(errors=[e[t] for t in TERMS], facts=[f[t] for t in FACTS], met=bool(ok and (not len(self.truth.defects) or dice >= .8)))
