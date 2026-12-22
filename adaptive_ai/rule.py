"""The simple uncertainty rule: measure where the map is unsure, with a frequency that can see it, away from past measurements.

rule(option) = [ sum over the plate of  zone(option) x unsure^focus ]  x  sensitivity(frequency, path)  /  (1 + novelty x overlap)^power

* zone: a wide band around the path that fades with the extra travel distance to a point and back (width look_mm).
* focus > 1 makes the most uncertain places count more. novelty, power, look_mm and focus were tuned on validation plates.
* unsure: standard deviation of the depth-loss map plus probability x (1 - probability).
* sensitivity: expected signal / expected noise at that frequency and path length for one average reference defect
  (20 mm wide, 1.25 mm deep) averaged over the plate. It is a fixed table, not something learned.
* overlap: sum over past measurements of (how much the two zones share) x (how close the frequencies are, 60 kHz scale).
  So after 200 kHz was used on a path, 200 kHz drops there more than 100 or 300 kHz. A reverse overlaps fully.

Equal scores are broken by a fixed code of the physical option (sender, receiver, frequency), never by list order.
"""
import numpy as np
import torch

from .setup import grid_mm, seed_of, und_table


class Geometry:
    """Fixed tables shared by the rule and the selector."""

    def __init__(self, cfg, opt, device='cpu', sensitivity=None):
        self.cfg = cfg; self.opt = opt; self.device = device; a, b, f = und_table(opt); nf = len(opt.khz); self.nf = nf; r = cfg['rule']
        T = lambda v, t=torch.float32: torch.as_tensor(np.asarray(v), dtype=t, device=device)
        pa, pb = a[::nf], b[::nf]; s = opt.sensors
        def zones(size, width):
            xy = grid_mm(size, cfg['setup']['plate_mm'][0]); d = np.linalg.norm(xy[None]-s[:, None, None], axis=-1); e = d[pa]+d[pb]-np.linalg.norm(s[pa]-s[pb], axis=1)[:, None, None]
            z = np.exp(-np.maximum(e, 0)/width)*100/np.sqrt((d[pa]+40)*(d[pb]+40)); return z.reshape(len(pa), -1)
        z = zones(64, r['zone_mm']); self.zone64 = T(z); self.look = T(zones(64, r['look_mm']))                # zone at 64 x 64; the rule looks through `look`
        self.zone_full = T(zones(cfg['map_size'], r['zone_mm']))
        n = np.stack([zones(64, 12.), zones(64, 80.)]); self.collect = T(n/n.sum(-1, keepdims=True))      # narrow and wide collection zones for the CNN
        u = z/np.linalg.norm(z, axis=1, keepdims=True); geo = u @ u.T; fs = np.exp(-.5*((opt.khz[:, None]-opt.khz[None])/r['frequency_similarity_khz'])**2)
        self.pair_overlap = T(geo); self.overlap = T(np.kron(geo, fs))                        # [140, 140], `und` numbering
        self.sensitivity = T(sensitivity_table(cfg, opt) if sensitivity is None else sensitivity)           # [140]
        ang = np.arctan2(s[pb, 1]-s[pa, 1], s[pb, 0]-s[pa, 0]); d = np.abs(ang[:, None]-ang[None]) % np.pi; self.angle = T(np.minimum(d, np.pi-d)/(np.pi/2))
        self.und = T(opt.und, torch.long); self.pair = T(opt.pair, torch.long); self.freq = T(opt.freq, torch.long); self.rev = T(opt.reverse, torch.long)
        self.tie = T([seed_of('tie', int(x), int(y), float(opt.khz[k])) % 100003/100003 for x, y, k in zip(opt.tx, opt.rx, opt.freq)])


def sensitivity_table(cfg, opt):
    """Expected signal-to-noise of the reference defect, averaged over the plate. For real data, replace it with a measured or simulated table."""
    from .world import response
    g = grid_mm(16).reshape(-1, 2); ref = np.column_stack([g, np.tile(cfg['rule']['reference_defect_mm'], (len(g), 1))]); r = response(cfg, ref, opt).numpy()
    f = und_table(opt)[2]; snr = np.sqrt((r**2).sum(-1).mean(1))/np.asarray(cfg['world']['noise'])[f]; return snr/snr.mean()


def rule_score(geo, unsure64, acquired):
    """unsure64 [B, 64, 64]; acquired [B, 280] bool -> log rule score [B, 280]."""
    b = len(unsure64); c = geo.cfg['rule']; look = unsure64.reshape(b, -1).clamp_min(0)**c['focus'] @ geo.look.T   # [B, 28]
    past = torch.zeros(b, geo.overlap.shape[0], device=unsure64.device).index_add_(1, geo.und, acquired.float()); return combine_rule(geo, look, past @ geo.overlap)


def combine_rule(geo, look, over):
    """look [B, 28], over [B, 140] -> log score [B, 280]."""
    c = geo.cfg['rule']; s = torch.log(look.clamp_min(1e-12)).repeat_interleave(geo.nf, 1)+torch.log(geo.sensitivity)-c['novelty_power']*torch.log1p(c['novelty']*over)
    return s[:, geo.und]


def choose(score, available, tie):
    """Best available option per scan; near-equal scores (1e-6) are settled by the fixed tie code."""
    s = torch.where(available, score, torch.full_like(score, -torch.inf)); best = s.max(1, keepdim=True).values
    return torch.where(s >= best-1e-6, tie, torch.full_like(s, -1.)).argmax(1)
