"""Connects the real reconstruction models (reconstruction_ai) to the selector, without changing them.

* RealReconstructor gives the same four maps as the practice reconstructor, from acquired recordings only. Several frozen models
  give uncertainty from their disagreement; one model can use dropout passes instead.
* Recording encodings are computed once and reused when many "what if" sets are tested. The model's own forward code still runs;
  only its encoder is swapped for a lookup for the duration of one call.
* check_unseen refuses plates that a reconstruction model has already used, and CrossFit picks a model that has not seen a plate.
The practice world is not needed for any of this: pretraining the selector there is optional."""
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from reconstruction_ai.accuracy_context import attach_accuracy_context
from reconstruction_ai.physics import attach_physics
from reconstruction_ai.uncertainty import predict

from .engine import SelectorView

USED = ('training_groups', 'validation_groups', 'pretraining_groups', 'calibration_groups'); USED_GEOMETRY = ('training_geometry_ids', 'validation_geometry_ids', 'pretraining_geometry_ids')


class _Lookup(nn.Module):
    """Stands in for a model's encoder and returns stored encodings in record order."""

    def __init__(self, stored, rows): super().__init__(); self.stored = stored; self.rows = rows; self.at = 0

    def _take(self, n):
        r = self.rows[self.at:self.at+n]; self.at += n
        if len(r) != n: raise RuntimeError('encoding lookup and model disagree about the number of recordings')
        return [torch.where((r >= 0).reshape(-1, *[1]*(t.ndim-1)), t[r.clamp_min(0)], torch.zeros((), dtype=t.dtype, device=t.device)) for t in self.stored]

    def forward(self, wave): return self._take(len(wave))[0]

    def with_clock(self, wave, features=None): return tuple(self._take(len(wave)))


class RealReconstructor:
    def __init__(self, models, opt, sample, dt_s, t0_s=0., rms=1., passes=1, plate_mm=(500., 500., 3.175)):
        """sample: the physical facts reconstruction_ai asks for (observable, domain_type, ...), never labels."""
        self.models = list(models); self.opt = opt; self.sample = sample; self.dt = dt_s; self.t0 = t0_s; self.rms = rms; self.passes = passes; self.plate = plate_mm; self.device = next(models[0].parameters()).device
        if len({m.config.output_size for m in models}) != 1: raise ValueError('all models need the same map size')
        if passes > 1 and any(isinstance(l, (nn.Dropout, nn.Dropout2d)) for m in models for l in m.encoder.modules()): raise ValueError('dropout inside an encoder: encodings cannot be reused across passes')

    # ---- inputs
    def context(self, option, baseline=True):
        o = self.opt; s = o.sensors; w, h, t = self.plate
        return [s[o.tx[option], 0]/w, s[o.tx[option], 1]/h, s[o.rx[option], 0]/w, s[o.rx[option], 1]/h, o.khz[o.freq[option]]/1000, self.dt*1e6, self.t0*1e3, w/1000, h/1000, t, float(baseline)]

    def observation(self, sets, n_time, signals=None):
        """sets: one list of option numbers per batch row; may be empty (zero measurements). signals: matching list of [M, 2, T] or None when encodings are looked up."""
        b = len(sets); m = max(1, max(len(s) for s in sets)); x = torch.zeros(b, m, 2, n_time); c = torch.zeros(b, m, 11); mask = torch.zeros(b, m, dtype=torch.bool); clock = torch.zeros(b, m, 2, dtype=torch.float64); clock[..., 0] = self.dt
        for i, s in enumerate(sets):
            for j, o in enumerate(s): c[i, j] = torch.tensor(self.context(o)); mask[i, j] = True; clock[i, j, 1] = self.t0
            if signals is not None and len(s): x[i, :len(s)] = torch.as_tensor(signals[i], dtype=torch.float32)
        cfg = self.models[0].config; rows = []
        for i in range(b):
            one = dict(signals=x[i:i+1], context=c[i:i+1], observed=mask[i:i+1], thickness_mm=torch.tensor([self.plate[2]]), clock_s=clock[i:i+1], normalization_rms=torch.tensor([self.rms], dtype=torch.float64))
            if cfg.physics_mode != 'none':
                if signals is None: raise ValueError('physics maps need the recordings themselves, not only encodings')
                one, _ = attach_physics(one, self.sample, cfg)
            rows.append(attach_accuracy_context(one, self.sample, cfg))
        obs = {k: torch.cat([r[k] for r in rows]) for k in rows[0]}; obs['plate_xy_cpu'] = torch.tensor([[self.plate[0]/1000, self.plate[1]/1000]]).expand(b, 2).clone(); obs['record_counts_cpu'] = mask.sum(1); obs['valid_record_indices'] = mask.flatten().nonzero().flatten()
        return {k: (v if k.endswith('_cpu') else v.to(self.device)) for k, v in obs.items()}

    # ---- encodings
    @torch.no_grad()
    def encode(self, signals, chunk=8):
        """signals [R, 2, T] -> one list of stored tensors per model."""
        out = []
        for m in self.models:
            was = m.training; m.eval(); parts = [m.encoder.with_clock(b) if hasattr(m.encoder, 'with_clock') else (m.encoder(b),) for b in torch.as_tensor(signals, dtype=torch.float32).to(self.device).split(chunk)]; m.train(was); out.append([torch.cat([p[i] for p in parts]) for i in range(len(parts[0]))])
        return out

    @contextmanager
    def _lookup(self, encodings, rows):
        real = [m.encoder for m in self.models]
        try:
            for m, e in zip(self.models, encodings): m.encoder = _Rewind(e, rows)
            yield
        finally:
            for m, r in zip(self.models, real): m.encoder = r

    # ---- maps
    @torch.no_grad()
    def maps(self, sets, n_time, signals=None, encodings=None, rows=None):
        """Either signals (list of [M, 2, T]), or encodings plus rows (for each set, which encoded recording belongs to each option)."""
        obs = self.observation(sets, n_time, signals)
        if encodings is None: r = predict(self.models, obs, self.passes)
        else:
            m = obs['observed'].shape[1]; table = torch.full((len(sets), m), -1, dtype=torch.long, device=self.device)
            for i, v in enumerate(rows): table[i, :len(v)] = torch.tensor(v, dtype=torch.long, device=self.device)
            only = getattr(self.models[0].config, 'architecture', '') == 'accuracy' and self.models[0].config.accuracy_version >= 2; flat = table.flatten(); flat = flat[obs['valid_record_indices']] if only else flat
            with self._lookup(encodings, flat): r = predict(self.models, obs, self.passes)
        return {'probability': r['footprint'][:, 0], 'loss': r['depth_mm'][:, 0], 'depth': r['conditional_depth_mm'][:, 0], 'variance': r['total_variance_mm2'][:, 0]}

    def view(self, sets, n_time, signals, available=None, missing_sensors=None):
        """SelectorView for a batch of scans with the same number of measurements. `recordings` holds the RMS of the baseline-subtracted signal in its first slot."""
        if len({len(s) for s in sets}) != 1: raise ValueError('one view holds scans with the same number of measurements')
        b, n = len(sets), self.opt.n; d = self.device; acq = torch.zeros(b, n, dtype=torch.bool, device=d); rec = torch.zeros(b, n, 6, device=d)
        for i, s in enumerate(sets):
            for j, o in enumerate(s): acq[i, o] = True; rec[i, o, 0] = torch.as_tensor(signals[i][j], dtype=torch.float32)[1].square().mean().sqrt()
        ok = torch.ones(b, n, dtype=torch.bool, device=d) if available is None else torch.as_tensor(np.asarray(available), device=d); miss = torch.zeros(b, len(self.opt.sensors), dtype=torch.bool, device=d) if missing_sensors is None else torch.as_tensor(np.asarray(missing_sensors), device=d)
        return SelectorView(self.maps(sets, n_time, signals), rec, acq, ok & ~acq, miss, [list(s) for s in sets], len(sets[0]))

    def option_gains(self, acquired, past_signals, candidates, new_signals, truth, batch=8):
        """OFFLINE label maker for real models. past_signals [M, 2, T]; new_signals [draws, candidates, 2, T]; truth: SmoothTruth.
        Past recordings and their encodings are fixed; returns gains [draws, candidates]."""
        n_time = new_signals.shape[-1]; M, (D, C) = len(acquired), new_signals.shape[:2]; past = torch.as_tensor(np.asarray(past_signals), dtype=torch.float32).reshape(M, 2, n_time); every = torch.cat([past, torch.as_tensor(new_signals, dtype=torch.float32).reshape(D*C, 2, n_time)]); enc = self.encode(every)
        score = lambda m: truth.score(truth.sums_of_maps(m['probability'], m['loss'])); base = score(self.maps([list(acquired)], n_time, encodings=enc, rows=[list(range(M))]))[0]; jobs = [(list(acquired)+[int(o)], list(range(M))+[M+d*C+j]) for d in range(D) for j, o in enumerate(candidates)]
        out = [score(self.maps([s for s, _ in jobs[i:i+batch]], n_time, encodings=enc, rows=[r for _, r in jobs[i:i+batch]])) for i in range(0, len(jobs), batch)]
        return torch.cat(out).reshape(D, C)-base


class _Rewind(_Lookup):
    """predict() may call the model several times (dropout passes); start again when all recordings were handed out."""

    def _take(self, n):
        if self.at >= len(self.rows): self.at = 0
        return super()._take(n)


# ---------------------------------------------------------------- never train or test on plates a reconstruction model knows
def used_by(provenance):
    missing = [k for k in ('training_groups', 'validation_groups', 'training_geometry_ids', 'validation_geometry_ids') if k not in provenance]
    if missing: raise ValueError(f'checkpoint does not say which plates it used: {missing}')
    return {g for k in USED for g in provenance.get(k, [])}, {g for k in USED_GEOMETRY for g in provenance.get(k, [])}


def check_unseen(plates, provenances, purpose):
    """plates: [(group_id, geometry_id)]. Refuses any overlap with training, validation, tuning, pretraining or calibration plates."""
    for p in provenances:
        groups, geometries = used_by(p); bad = sorted({g for g, s in plates if g in groups or s in geometries})
        if bad: raise ValueError(f'{purpose}: the reconstruction model already used these plates: {bad[:5]}{" ..." if len(bad) > 5 else ""}')


def check_final_test(test_ids, selector_meta, reconstruction_ids):
    """Final test plates must be new to the selector (training, early stopping, model choice) and to the reconstructor (including tuning)."""
    used = set(selector_meta['training_plates']) | set(selector_meta['early_stopping_plates']) | set(selector_meta['selection_plates']) | set(reconstruction_ids); bad = sorted(set(test_ids) & used)
    if bad: raise ValueError(f'final test plates were already used: {bad}')


class CrossFit:
    """Folds of (models, provenance). Each selector-training plate gets the models that never used it."""

    def __init__(self, folds):
        self.folds = folds; self.used = [[used_by(p) for p in prov] for _, prov in folds]

    def models_for(self, group, geometry):
        for (models, _), used in zip(self.folds, self.used):
            if all(group not in g and geometry not in s for g, s in used): return models
        raise ValueError(f'every reconstruction fold already used plate {group}')
