"""The learned selector: final score = uncertainty-rule score + learned correction, both in "expected improvement" units.

Inputs come only from a SelectorView. A small CNN reads 64x64 maps and keeps their layout; for every option its features are
collected in a narrow and a wide zone around the path. A small network reads each option's facts, and a shared scorer gives
the correction. The last layer starts at zero, so an untrained selector is exactly the uncertainty rule."""
from dataclasses import replace
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .methods import some_left, unsure
from .rule import choose, rule_score

IMAGE = ('probability', 'probability_max', 'loss', 'unsure', 'unsure_max', 'coverage', 'signal_energy', 'sensors')
FACTS = ('rule', 'overlap', 'overlap_max', 'new_angle', 'reverse_done', 'pair_done', 'zone_unsure', 'zone_probability', 'zone_unsure_max', 'zone_probability_max', 'sensitivity', 'length')
GLOBAL = ('count', 'log_count', 'defect_area', 'highest_probability', 'mean_unsure', 'area_over_half', 'missing_sensors')


def standardize(rule, ok):
    """Rule score as a ranking inside one scan: mean 0, spread 1 over the options that are left."""
    n = ok.sum(1, keepdim=True).clamp_min(1); m = torch.where(ok, rule, 0.).sum(1, keepdim=True)/n; sd = (torch.where(ok, (rule-m).square(), 0.).sum(1, keepdim=True)/n).sqrt().clamp_min(1e-3); return ((rule-m)/sd).clamp(-6, 6)


class Inputs:
    """Turns a view into network inputs. Everything here is computed from acquired data."""

    def __init__(self, geo):
        self.geo = geo; opt = geo.opt; d = geo.device; T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=d); s = opt.sensors/500
        one = np.eye(len(opt.khz))[opt.freq]; self.fixed = T(np.column_stack([s[opt.tx], s[opt.rx], opt.khz[opt.freq]/300, one])); self.length = T(np.linalg.norm(opt.sensors[opt.tx]-opt.sensors[opt.rx], axis=1)/700)
        xy = torch.as_tensor(__import__('adaptive_ai.setup', fromlist=['x']).grid_mm(64), dtype=torch.float32, device=d); self.spots = torch.exp(-.5*((xy[None]-T(opt.sensors)[:, None, None])/12).square().sum(-1))
        self.zone_u = geo.zone64/geo.zone64.amax(1, keepdim=True); zf = geo.zone_full; self.zone_f = zf/zf.sum(1, keepdim=True); self.zone_peak = zf/zf.amax(1, keepdim=True)

    def __call__(self, v):
        g = self.geo; b = len(v.acquired); p, var = v.maps['probability'], v.maps['variance'].clamp_min(0).sqrt(); k = p.shape[-1]//64; mean = lambda m: F.avg_pool2d(m[:, None], k)[:, 0]; peak = lambda m: F.max_pool2d(m[:, None], k)[:, 0]
        u_full = var+p*(1-p); u = mean(u_full); acq = v.acquired.float(); past = torch.zeros(b, g.overlap.shape[0], device=p.device).index_add_(1, g.und, acq); npair = g.zone64.shape[0]; pair = past.reshape(b, npair, -1).sum(2)
        energy = (v.recordings.square().sum(-1).sqrt()*acq); epair = torch.zeros(b, npair, device=p.device).index_add_(1, g.pair, energy); cov = (pair @ self.zone_u).reshape(b, 64, 64); en = (epair @ self.zone_u).reshape(b, 64, 64)/(cov+1)
        sens = ((~v.missing_sensors).float() @ self.spots.reshape(len(self.spots), -1)).reshape(b, 64, 64)
        img = torch.stack([mean(p), peak(p), mean(v.maps['loss'])/1.5, u, peak(u_full), torch.log1p(cov)/2, en*3, sens], 1)
        rule = rule_score(g, u, v.acquired); ok = v.remaining; z = standardize(rule, ok)
        done = past > 0; over = past @ g.overlap; omax = torch.where(done[:, None], g.overlap[None], 0.).amax(2); pd = pair > 0; new = torch.where(pd[:, None], (g.angle+1-g.pair_overlap)[None], torch.ones((), device=p.device)).amin(2).clamp(max=1)
        flat_u, flat_p = u_full.reshape(b, -1), p.reshape(b, -1); zu, zp = flat_u @ self.zone_f.T, flat_p @ self.zone_f.T
        zum = torch.stack([(flat_u*q).amax(1) for q in self.zone_peak], 1); zpm = torch.stack([(flat_p*q).amax(1) for q in self.zone_peak], 1); P = g.pair; U = g.und
        facts = torch.stack([z, torch.log1p(over)[:, U], omax[:, U], new[:, P], v.acquired[:, g.rev].float(), torch.log1p(pair)[:, P], torch.log(zu.clamp_min(1e-6))[:, P]/4+1, torch.log(zp.clamp_min(1e-6))[:, P]/4+1, zum[:, P], zpm[:, P],
                             torch.log(g.sensitivity)[U].expand(b, -1), self.length.expand(b, -1)], -1)
        c = float(v.count); area = p.mean((1, 2)); one = torch.ones(b, device=p.device); glob = torch.stack([one*c/30, one*np.log1p(c)/3, area*20, p.amax((1, 2)), u.mean((1, 2))*10, (p >= .5).float().mean((1, 2))*50, v.missing_sensors.float().sum(1)/4], 1)
        return dict(image=img, facts=facts, globals=glob, ok=ok, rule=rule)


class Net(nn.Module):
    def __init__(self, geo, width=32, dropout=.1):
        super().__init__(); w = width; self.register_buffer('zones', geo.collect.clone()); self.register_buffer('pair', geo.pair.clone())
        self.cnn = nn.Sequential(nn.Conv2d(len(IMAGE), w, 5, padding=2), nn.GroupNorm(4, w), nn.GELU(), nn.Conv2d(w, w, 3, padding=2, dilation=2), nn.GroupNorm(4, w), nn.GELU(), nn.Dropout2d(dropout), nn.Conv2d(w, w, 3, padding=4, dilation=4), nn.GELU())
        self.option = nn.Sequential(nn.Linear(len(FACTS)+10+len(GLOBAL), 96), nn.GELU(), nn.Dropout(dropout), nn.Linear(96, 96), nn.GELU())
        self.scorer = nn.Sequential(nn.Linear(2*w+96, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1)); nn.init.zeros_(self.scorer[-1].weight); nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, image, facts, globals_, fixed):
        b, o = facts.shape[:2]; z = self.cnn(image).flatten(2); near = torch.einsum('bcx,kpx->bpkc', z, self.zones).flatten(2)[:, self.pair]
        x = self.option(torch.cat([facts, fixed.expand(b, -1, -1), globals_[:, None].expand(-1, o, -1)], -1)); return self.scorer(torch.cat([near, x], -1))[..., 0]


class Scale:
    """Turns the rule's within-scan ranking into expected improvement, per measurement count, fitted on training states only."""

    def __init__(self, table): self.t = table

    @classmethod
    def fit(cls, count, z, gain, ok):
        edges = [0, 1, 2, 3, 5, 8, 12, 20, 32, 51]; rows = []
        for a, b in zip(edges, edges[1:]):
            k = (count >= a) & (count < b)
            if k.sum() < 5: continue
            m = ok[k]; x, y = z[k][m].double(), gain[k][m].double(); vx = x.var(); slope = float((((x-x.mean())*(y-y.mean())).mean()/vx).clamp_min(0)); sd = float(y.std())
            rows.append([float(np.log1p(count[k].double().mean().item())), float(y.mean()), max(slope, .02*sd), max(sd, 1e-5)])           # the slope stays positive: the rule's order is kept
        return cls(np.asarray(rows).tolist())

    def at(self, count):
        t = np.asarray(self.t); x = np.log1p(np.asarray(count, float)); return [np.interp(x, t[:, 0], t[:, i]) for i in (1, 2, 3)]

    def base(self, count, z):
        """Rule score in improvement units divided by the typical size `sd`; returns (base, sd)."""
        m, s, sd = (torch.as_tensor(v, dtype=torch.float32, device=z.device).reshape(-1, 1) for v in self.at(count)); return (m+s*z)/sd, sd


class Selector:
    """Policy: shared fixed start, then the learned choice; falls back to the rule when the state is unlike anything in training.

    reverses: 'allowed'; 'blocked' = same scores, but a reverse of a finished measurement can't be chosen; 'untrained' = the
    selector was trained without them, so they also don't exist for its inputs."""
    needs_maps = True

    def __init__(self, geo, nets, scale, limits, start=None, fallback=True, reverses='allowed'): self.reverses = reverses; self.geo = geo; self.inputs = Inputs(geo); self.nets = [n.eval() for n in nets]; self.scale = scale; self.limits = limits; self.start = start; self.fallback = fallback; self.log = []

    def reset(self, plates, draws): self.log = [[] for _ in plates]

    @torch.no_grad()
    def scores(self, view):
        x = self.inputs(view); b = len(x['facts']); base, sd = self.scale.base([view.count]*b, x['facts'][..., 0]); corr = torch.stack([n(x['image'], x['facts'], x['globals'], self.inputs.fixed) for n in self.nets]).mean(0); return x, base+corr, sd

    def __call__(self, view):
        if self.start and view.count < self.start.length: return self.start(view)
        full = view
        if self.reverses != 'allowed': view = replace(view, remaining=view.remaining & ~view.acquired[:, self.geo.rev])
        some_left(view); x, s, _ = self.scores(full if self.reverses == 'blocked' else view); odd = unusual(x, self.limits) if self.fallback else torch.zeros(len(s), dtype=torch.bool, device=s.device)
        pick = torch.where(odd, choose(x['rule'], view.remaining, self.geo.tie), choose(s, view.remaining, self.geo.tie))
        for i in torch.nonzero(odd).flatten().tolist():
            if self.log: self.log[i].append(view.count)
        return pick.tolist()


def summary(x): return torch.cat([x['globals'][:, 2:], x['image'].mean((2, 3))[:, :7], x['image'].flatten(2).amax(2)[:, :7]], 1)


def training_limits(s):
    """Range of each state summary in training, widened by a quarter on both sides."""
    lo, hi = s.amin(0), s.amax(0); return dict(low=(lo-.25*(hi-lo)-1e-3).tolist(), high=(hi+.25*(hi-lo)+1e-3).tolist())


def unusual(x, limits):
    s = summary(x); return ((s < torch.tensor(limits['low'], device=s.device)) | (s > torch.tensor(limits['high'], device=s.device))).any(1)


def save(path, nets, scale, limits, meta): torch.save(dict(nets=[n.state_dict() for n in nets], scale=scale.t, limits=limits, meta=json.dumps(meta)), path)


def load(path, geo, start=None, fallback=True):
    d = torch.load(path, map_location='cpu', weights_only=True); nets = []
    for s in d['nets']: n = Net(geo).to(geo.device); n.load_state_dict(s); nets.append(n)
    meta = json.loads(d['meta']); return Selector(geo, nets, Scale(d['scale']), d['limits'], start, fallback, 'untrained' if meta.get('no_reverses') else 'allowed'), meta
