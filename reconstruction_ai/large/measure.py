"""Extra penalty for a wrong position and width while training (user, 2026-12-30). Rules: rehearsal/REPORT.md, Later work 36.

The tests cut the map of the AI at probability 0.5, and take the middle and the area of what is left. Here the same is done softly, so that the training can follow it: every cell counts from 0 to 1 around 0.5.
Only cells near a true hole count, and only those nearer to it than to the other hole. A hole that isn't drawn yet gets no extra penalty: finding it is the job of the usual loss."""
import torch

from .core import PLATE
from .views import turned_places

SOFT, AROUND, UNIT, DRAWN = .07, 25., 5., .25          # softness of the cut; mm around the edge of the hole; errors are counted in 5 mm; share of the true area that must be drawn


def holes_of(pool, who, k, flip, healthy):
    """[B, 2, 3] x, y, width in mm of the turned plates; not a number: no such hole."""
    out = torch.full((len(who), 2, 3), float('nan'))
    for i, (p, h) in enumerate(zip(who.tolist(), healthy.tolist())):
        for j, d in enumerate([] if h else pool.store.plates[pool.now[p]]['defects']): out[i, j] = torch.tensor(d[:3], dtype=torch.float32)
    out = out.to(who.device); out[..., :2] = turned_places(out[..., :2]/PLATE, k, flip)*PLATE; return out


def errors(probability, holes):
    """probability [B, S, S], holes from holes_of -> position error, width error (mm, with sign), drawn (True/False), each [B, 2]"""
    S = probability.shape[-1]; cell = PLATE/S; line = (torch.arange(S, device=probability.device)+.5)*cell; there = torch.isfinite(holes[..., 0]); H = torch.where(there[..., None], holes, torch.zeros_like(holes))
    dx, dy = line[None, None, None, :]-H[..., 0, None, None], line[None, None, :, None]-H[..., 1, None, None]; far = torch.sqrt(dx**2+dy**2); other = far.flip(1).masked_fill(~there.flip(1)[..., None, None], float('inf')); near = (far <= H[..., 2, None, None]/2+AROUND) & (far <= other)
    w = torch.sigmoid((probability[:, None]-.5)/SOFT)*near; area = w.sum((2, 3)); m = area.clamp_min(1.); x, y = (w*dx).sum((2, 3))/m, (w*dy).sum((2, 3))/m; width = 2*torch.sqrt(area.clamp_min(1.)*cell**2/torch.pi)
    drawn = there & (area.detach()*cell**2 >= DRAWN*torch.pi*(H[..., 2]/2)**2); return torch.sqrt(x**2+y**2+1e-6), width-H[..., 2], drawn


def penalty(probability, holes):
    """One number: mean over all drawn holes of the batch of the position and width error, small errors squared, large ones straight."""
    from torch.nn.functional import smooth_l1_loss
    p, w, ok = errors(probability.float(), holes)
    if not bool(ok.any()): return probability.sum()*0.
    z = lambda e: smooth_l1_loss(e[ok]/UNIT, torch.zeros_like(e[ok])); return z(p)+z(w)
