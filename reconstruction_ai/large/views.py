"""Eight views, no training (user, 2026-12-30): the recordings are turned and mirrored in all 8 ways, the AI draws a map of each, the maps are turned back and averaged. Rules: rehearsal/REPORT.md, Later work 36.

The plate with its 8 PZTs looks the same after a quarter turn or in a mirror. So only the names of the PZTs and the arrival times of the cells change; the recordings, their preparation and the AI stay the same.
`views(net)` gives 8 stand-ins for the AI. Used as a list of models (score.judge, prepare.maps_of, adaptive.Link.models) their maps are averaged like those of several AIs (uncertainty.predict)."""
import torch
from torch import nn

WAYS = [(k, flip) for k in range(4) for flip in (False, True)]          # quarter turns, then mirrored; the first one changes nothing. The same order as adaptive_ai.setup.symmetries


def turned_map(m, k, flip): m = torch.rot90(m, k, (-2, -1)); return m.flip(-1) if flip else m


def turned_back(m, k, flip): return torch.rot90(m.flip(-1) if flip else m, -k, (-2, -1))


def turned_places(xy, k, flip):
    """Places [..., 2] as shares of the plate (0 to 1), turned like the maps."""
    x, y = xy[..., 0], xy[..., 1]
    for _ in range(k): x, y = y, 1-x
    return torch.stack([1-x if flip else x, y], -1)


def turned_inputs(obs, k, flip):
    """Inputs of the AI as if the plate had been turned: PZT places in the context (0-3) and the arrival times of the 64 x 64 cells."""
    c, on = obs['context'], obs['observed'][..., None]; e = obs['echo_samples']; n = round(e.shape[-1]**.5)
    return dict(obs, context=torch.cat([turned_places(c[..., :2], k, flip), turned_places(c[..., 2:4], k, flip), c[..., 4:]], -1)*on, echo_samples=turned_map(e.reshape(*e.shape[:-1], n, n), k, flip).flatten(-2))


class Shared:
    """The part of the AI that reads the waves doesn't know the places of the PZTs, so it runs once for all eight views."""
    def __init__(self, net): self.net, self.obs, self.kept = net, None, None

    def read(self, obs):
        if self.obs is not obs:
            x = torch.where(obs['observed'][..., None, None], obs['signals'], 0.); b, m, _, t = x.shape; w = x.reshape(b*m, 2, t); first = self.net.encoder.temporal[0](w); self.obs, self.kept = obs, (first, self.net.encoder.finish(w, first).reshape(b, m, -1))
        return self.kept

    def clear(self): self.obs = self.kept = None


class View(nn.Module):
    def __init__(self, shared, k, flip, last): super().__init__(); self.parts = [shared]; self.way = k, flip; self.last = last; self.config = shared.net.config; self.eval()

    def forward(self, obs):
        s = self.parts[0]; net = s.net; first, waves = s.read(obs); q = turned_inputs(obs, *self.way); mask, c = q['observed'], q['context']; b, m = mask.shape; tokens = net.dropout(net.norm(waves+net.geometry(c))); row = mask.flatten().nonzero()[:, 0]
        found = net.arrivals(first[row], tokens.flatten(0, 1)[row], q['echo_samples'].flatten(0, 1)[row], c.flatten(0, 1)[row], row//m, b); p = net.draw(tokens, mask, found, None, obs['thickness_mm'].reshape(-1, 1, 1, 1))
        if self.last: s.clear()
        return {n: turned_back(v, *self.way) if torch.is_tensor(v) and v.dim() > 3 and v.shape[-1] == v.shape[-2] and v.shape[-1] > 1 else v for n, v in p.items()}


def views(net):
    if net.training or not net.config.arrival_lookup or net.config.physics_mode != 'none': raise ValueError('eight views need a finished AI with the arrival lookup')
    s = Shared(net); return [View(s, k, f, i == len(WAYS)-1) for i, (k, f) in enumerate(WAYS)]
