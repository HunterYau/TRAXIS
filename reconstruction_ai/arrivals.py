"""Looks up every recording at the moments when an echo from a map location would arrive.

The baseline model turns each recording into one list of numbers, which loses most of the arrival-time detail. Here the time steps are
kept. For every map cell and recording the caller gives two positions in the recording (`echo_samples`): where the middle of an S0 burst
and of an A0 burst would be after travelling sender -> cell -> receiver with the known group speeds. The features at these two positions
are read (between two time steps: in proportion), joined, and averaged over all recordings with learned weights.

Two options: `mixed` also reads the moments of waves that change type at the defect (S0 on the way there and A0 on the way back, and the
other way round), and `dropout` hides random features during training."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

STEP = 8                    # samples between two kept time steps (1.6 us for the 0.2 us recordings used here)


class ArrivalLookup(nn.Module):
    def __init__(self, first, width, token, features=16, hidden=24, grid=64, chunk=300, mixed=False, dropout=0.):
        """first: channels after the encoder's first block (one step per 4 samples); width: channels of the finished maps."""
        super().__init__()
        from .model import Residual1D, Residual2D
        self.size, self.chunk, self.hidden, self.moments = grid, chunk, hidden, 4 if mixed else 2
        self.steps = nn.Sequential(Residual1D(first, 2*features, 2), nn.Conv1d(2*features, features, 7, padding=6, dilation=2))
        self.join = nn.Conv1d(self.moments*features+2, hidden, 1)
        self.dropout = nn.Dropout(dropout)
        self.place = nn.Sequential(nn.Linear(5, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.record = nn.Linear(token, hidden)
        self.value = nn.Conv1d(hidden, hidden+1, 1)
        self.after = nn.Sequential(Residual2D(hidden+1, width, dropout), Residual2D(width, width, dropout))
        line = (torch.arange(grid)+.5)/grid
        y, x = torch.meshgrid(line, line, indexing="ij")
        self.register_buffer("cells", torch.stack([x, y], -1).reshape(-1, 2), persistent=False)

    def read(self, first, echo_samples):
        """[R, first, steps/4], [R, moments, cells] -> features at every moment [R, moments*features, cells]. Outside the recording: zero."""
        f = self.steps(first)
        at = echo_samples.flatten(1)/STEP/(f.shape[-1]-1)*2-1
        got = F.grid_sample(f[:, :, None], torch.stack([at, torch.zeros_like(at)], -1)[:, None], mode="bilinear", padding_mode="zeros", align_corners=True)
        return got.reshape(len(f), -1, echo_samples.shape[-1])

    def part(self, first, token, echo_samples, near, place, tx, rx):
        h = F.gelu(self.join(torch.cat([self.read(first, echo_samples), near], 1))+place[tx]+place[rx]+self.record(token)[:, :, None])
        v = self.value(self.dropout(h))
        w = F.softplus(v[:, -1:])
        return v[:, :-1]*w, w

    def positions(self, context):
        """What the lookup knows about places: per pair (sensor, plate size) and cell, and the detour of every recording against its direct path."""
        ends = torch.stack([context[:, 0:2], context[:, 2:4]], 1)*context[:, None, 7:9]             # metres
        spots, which = torch.unique(torch.cat([ends.flatten(0, 1), context[:, 7:9].repeat_interleave(2, 0)], 1), dim=0, return_inverse=True)
        step = self.cells[None]*spots[:, None, 2:]-spots[:, None, :2]
        far = step.norm(dim=-1, keepdim=True)
        place = self.place(torch.cat([4*far-1, far.clamp_min(1e-3).sqrt(), step/far.clamp_min(1e-3), (-far/.03).exp()], -1)).transpose(1, 2)
        which = which.reshape(-1, 2)
        extra = (far[which[:, 0], :, 0]+far[which[:, 1], :, 0]-(ends[:, 0]-ends[:, 1]).norm(dim=-1)[:, None]).clamp_min(0)     # detour against the direct path
        return place, which, torch.stack([(-extra/.02).exp(), (-extra/.1).exp()], 1)

    def shares(self, first, token, echo_samples, context):
        """Every recording's own share of the maps and its weights, in blocks: (rows, [r, hidden, cells], [r, 1, cells])."""
        if echo_samples.shape != (len(first), self.moments, len(self.cells)):
            raise ValueError(f"echo_samples must hold {self.moments} positions for every recording and map cell")
        if not len(first): return
        place, which, near = self.positions(context)
        again = self.training and torch.is_grad_enabled() and len(first) > 2*self.chunk       # large batches: calculate twice instead of storing everything
        for i in range(0, len(first), self.chunk):
            s = slice(i, i+self.chunk)
            a = (first[s], token[s], echo_samples[s], near[s], place, which[s, 0], which[s, 1])
            yield s, *(checkpoint(self.part, *a, use_reentrant=False) if again else self.part(*a))

    def finish(self, total, weight):
        """Sums over the recordings of every plate -> [plates, width, grid, grid]."""
        maps = torch.cat([total/weight.clamp_min(1e-6), torch.log1p(weight)], 1)
        return self.after(maps.reshape(len(total), -1, self.size, self.size))

    def forward(self, first, token, echo_samples, context, owner, plates):
        """One row per acquired recording; owner = number of its plate. Returns [plates, width, grid, grid]."""
        n = len(self.cells)
        total, weight = first.new_zeros(plates, self.hidden, n), first.new_zeros(plates, 1, n)
        for s, v, w in self.shares(first, token, echo_samples, context):
            total, weight = total.index_add(0, owner[s], v), weight.index_add(0, owner[s], w)
        return self.finish(total, weight)
