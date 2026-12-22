"""How good a reconstructed map is. 1 = perfect, higher is better. All weights and rules are in configs/default.json.

Strict score (reports): finds defects in the map, matches them to the true ones, and combines seven errors, each 0..1:
depth, outline (Dice), size, location, misses, false alarms, whole-plate loss. A missed defect gets the worst depth, size and
location error as well as the miss itself, so finding nothing on a damaged plate scores at most 0.08.
Depth of a found defect uses the conditional depth (how deep, given that it is a defect), and too-shallow errors cost 1.5x.
The whole-plate loss uses the probability-weighted depth.

Smooth score (training labels): the same parts and weights, but every part moves gradually, so a map gets credit for coming
closer to the truth before any defect is found. It only needs weighted sums ("sums") of the probability and loss maps, which
is what makes testing all options fast.
"""
import itertools

import numpy as np
import torch
from scipy import ndimage

from .setup import grid_mm
from .world import coverage

TERMS = ('depth', 'outline', 'size', 'location', 'miss', 'false_alarm', 'loss')


# ---------------------------------------------------------------- strict score
class Truth:
    """True maps of one plate, for scoring only."""

    def __init__(self, cfg, defects):
        size = cfg['map_size']; d = np.asarray(defects, float).reshape(-1, 4); self.defects = d; self.cell2 = (cfg['setup']['plate_mm'][0]/size)**2
        self.parts = coverage(d, size).numpy() if len(d) else np.zeros((0, size, size), np.float32)
        self.cover = self.parts.sum(0) if len(d) else np.zeros((size, size), np.float32); self.mask = self.cover >= .5
        self.loss = (self.parts*d[:, 3, None, None]).sum(0) if len(d) else np.zeros((size, size))


def find_defects(cfg, prob, depth):
    """Connected areas with probability >= 0.5 -> list of dicts (x, y, diameter, depth, mask)."""
    c = cfg['score']; size = prob.shape[0]; cell = cfg['setup']['plate_mm'][0]/size; mask = prob >= c['threshold']
    if not mask.any(): return []
    lab, n = ndimage.label(mask); out = []
    for i, box in enumerate(ndimage.find_objects(lab), 1):
        m = lab[box] == i; area = m.sum()*cell**2
        if area < c['min_area_mm2']: continue
        yy, xx = np.nonzero(m); yy = yy+box[0].start; xx = xx+box[1].start
        out.append(dict(x=(xx.mean()+.5)*cell, y=(yy.mean()+.5)*cell, diameter=2*np.sqrt(area/np.pi), depth=float(depth[yy, xx].mean()), cells=(yy, xx)))
    return out


def match(cfg, found, truth):
    """Pairs (found, true): as many as possible, then the smallest total distance. A pair must overlap (IoU) and be close."""
    c = cfg['score']; ok = {}
    for i, f in enumerate(found):
        for j, t in enumerate(truth.defects):
            dist = float(np.hypot(f['x']-t[0], f['y']-t[1]))
            if dist > c['match_distance_mm']: continue
            part = truth.parts[j] >= .5; inter = part[f['cells']].sum(); iou = inter/(len(f['cells'][0])+part.sum()-inter)
            if iou >= c['match_iou']: ok[i, j] = dist
    best = (0, 0., ())
    for k in range(min(len(found), len(truth.defects)), 0, -1):       # at most 3 true defects, so trying all is cheap
        for js in itertools.combinations(range(len(truth.defects)), k):
            cand = [[i for i in range(len(found)) if (i, j) in ok] for j in js]
            for ii in itertools.product(*cand):
                if len(set(ii)) == k:
                    total = sum(ok[i, j] for i, j in zip(ii, js))
                    if best[0] < k or total < best[1]: best = (k, total, tuple(zip(ii, js)))
        if best[0] == k: break
    return list(best[2])


def strict(cfg, prob, loss, depth, truth):
    """Errors, facts and targets for one map. Arrays [S, S]."""
    c = cfg['score']; t = cfg['targets']; prob, loss, depth = (np.asarray(v, np.float64) for v in (prob, loss, depth)); d = truth.defects
    found = find_defects(cfg, prob, depth); pairs = match(cfg, found, truth); n = len(d); false = len(found)-len(pairs)
    mask = np.zeros(prob.shape, bool)
    for f in found: mask[f['cells']] = True
    vol, tvol = loss.sum()*truth.cell2, truth.loss.sum()*truth.cell2; fa = false/(1+false)
    facts = dict(found=len(found), missed=n-len(pairs), false=false, location_mm=np.nan, diameter_mm=np.nan, depth_mm=np.nan, depth_bias_mm=np.nan)
    if n == 0:
        e = dict.fromkeys(TERMS, np.nan); e['false_alarm'] = fa; e['loss'] = vol/(vol+c['healthy_loss_mm3'])
        return e, facts, false == 0
    dep, siz, loc = np.ones(n), np.ones(n), np.ones(n); good = len(pairs) == n and false == 0; raw = []
    for i, j in pairs:
        f = found[i]; x, y, dia, z = d[j]; dl = float(np.hypot(f['x']-x, f['y']-y)); ds = f['diameter']-dia; dz = f['depth']-z; raw.append((dl, abs(ds), abs(dz), dz))
        loc[j] = min(1, dl/c['location_scale_mm']); siz[j] = min(1, abs(ds)/dia/c['size_scale']); dep[j] = min(1, abs(dz)*(c['shallow_factor'] if dz < 0 else 1)/c['depth_scale_mm'])
        good &= dl <= t['location_mm'] and abs(ds) <= max(t['diameter_fraction']*dia, t['diameter_mm']) and abs(dz) <= t['depth_mm']
    if raw: facts.update(zip(('location_mm', 'diameter_mm', 'depth_mm', 'depth_bias_mm'), np.mean(raw, 0)))
    dice = 2*(mask & truth.mask).sum()/max(1, mask.sum()+truth.mask.sum())
    e = dict(depth=dep.mean(), outline=1-dice, size=siz.mean(), location=loc.mean(), miss=(n-len(pairs))/n, false_alarm=fa,
             loss=np.abs(loss-truth.loss).sum()*truth.cell2/max(vol+tvol, 1e-9))
    return e, facts, bool(good)


def combine(cfg, errors, weights=None):
    """Weighted score. errors: dict or array [..., 7] in TERMS order. Healthy plates use only false alarms and loss, half each."""
    w = weights or cfg['score']['weights']; e = np.stack([errors[k] for k in TERMS], -1) if isinstance(errors, dict) else np.asarray(errors)
    v = np.array([w[k] for k in TERMS]); v = v/v.sum(); healthy = np.isnan(e[..., 0])
    return np.where(healthy, 1-.5*e[..., 5]-.5*e[..., 6], 1-(np.nan_to_num(e)*v).sum(-1))


# ---------------------------------------------------------------- smooth score
class SmoothTruth:
    """Which weighted sums of the maps the smooth score needs for one plate. `weights` [K, cells] act on the probability map,
    `loss_weights` [n, cells] on the loss map; tile sums of the loss map complete the list."""

    def __init__(self, cfg, defects, device='cpu'):
        self.cfg = cfg; s = cfg['score']; size = cfg['map_size']; plate = cfg['setup']['plate_mm'][0]; d = torch.as_tensor(np.asarray(defects, float).reshape(-1, 4), dtype=torch.float32, device=device)
        self.d = d; self.n = n = len(d); cell2 = (plate/size)**2; xy = torch.as_tensor(grid_mm(size, plate), dtype=torch.float32, device=device)
        cov = coverage(d, size, device).reshape(n, -1) if n else torch.zeros(0, size*size, device=device); T = cov.sum(0) if n else torch.zeros(size*size, device=device)
        dist = (xy.reshape(1, -1, 2)-d[:, None, :2]).norm(dim=-1); r = d[:, 2:3]/2; norm = cov.square().sum(1, keepdim=True).clamp_min(1e-6)
        rows = [cov/norm]                                      # all sums are scaled so that the true map itself gives exactly 1
        for b in s['blur_mm']:
            g = torch.exp(-.5*(dist/b)**2); rows.append(g/(g*cov).sum(1, keepdim=True).clamp_min(1e-6))       # 1 = as much blurred defect as the true map
        zone = (dist <= 2*r+15).float(); rows.append(zone/(zone @ T)[:, None].clamp_min(1e-6) if n else zone)    # defect area near each true defect
        outside = (dist > r+s['dilate_mm']).all(0) if n else torch.ones(size*size, dtype=torch.bool, device=device)
        rows += [(T > 0).float()[None], torch.ones(1, size*size, device=device), outside.float()[None]*cell2]
        self.weights = torch.cat(rows); self.loss_weights = cov/norm; self.T = T.sum(); self.cell2 = cell2
        tl = (T if n == 0 else (cov*d[:, 3:4]).sum(0)).reshape(size, size); k = size//s['tiles']; self.k = k
        self.tiles = tl.reshape(s['tiles'], k, s['tiles'], k).sum((1, 3)).reshape(-1)*cell2
        w = s['weights']; self.w = {key: w[key]/sum(w.values()) for key in w}

    def sums_of_maps(self, prob, loss):
        """Slow way: from full maps [B, S, S]."""
        b, s, _ = prob.shape; t = s//self.k; p = prob.reshape(b, -1); q = loss.reshape(b, -1)
        return torch.cat([p @ self.weights.T, q @ self.loss_weights.T, loss.reshape(b, t, self.k, t, self.k).sum((2, 4)).reshape(b, -1)], 1)

    def sums_of_atoms(self, bank):
        """The same sums for every single-defect atom [N+1, K]; a layout's sums are the sum of its atoms."""
        return torch.cat([bank.atom_cells @ self.weights.T, (bank.atom_cells @ self.loss_weights.T)*bank.atoms[:, 3:4], bank.atom_tile_loss], 1)

    def score(self, v):
        """Smooth score from the sums v [..., K]."""
        s = self.cfg['score']; n = self.n; w = self.w; nb = len(s['blur_mm']); a = n*(2+nb); prob, tail = v[..., :a], v[..., a:a+3]
        depth_sum, tiles = v[..., a+3:a+3+n], v[..., a+3+n:]*self.cell2
        extra = tail[..., 2]; fa = extra/(extra+s['false_alarm_area_mm2']); vol = tiles.sum(-1)
        if n == 0: return 1-.5*fa-.5*vol/(vol+s['healthy_loss_mm3'])
        prob = prob.reshape(*v.shape[:-1], 2+nb, n); rec = prob[..., 0, :].clamp(0, 1); near = prob[..., 1:1+nb, :].clamp(0, 1).mean(-2)
        dz = depth_sum/prob[..., 0, :].clamp_min(1e-4)-self.d[:, 3]; bad = (dz.abs()*torch.where(dz < 0, s['shallow_factor'], 1.)/s['depth_scale_mm']).clamp(max=1)
        size = (prob[..., 1+nb, :].clamp_min(0).sqrt()-1).abs().div(s['size_scale']).clamp(max=1)
        dice = 2*tail[..., 0]/(tail[..., 1]+self.T); loss = (tiles-self.tiles).abs().sum(-1)/(vol+self.tiles.sum()).clamp_min(1e-9)
        err = (w['depth']*(1-rec*(1-bad))+w['size']*(1-near*(1-size))+w['location']*(1-near)+w['miss']*(1-rec)).mean(-1)
        return 1-err-w['outline']*(1-dice)-w['false_alarm']*fa-w['loss']*loss
