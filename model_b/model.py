"""Model B: DAS picture -> U-Net with a ResNet encoder; the recordings themselves join in the middle by attention. Model A: today's reconstruction AI, unchanged (reconstruction_ai/model.py).
Follows the old DASUNetReconstructor (traxis/models.py): picture and coverage in, residual U-Net, recordings joined at the bottom. New: today's corrected signals (new and what is left), ResNet blocks, a 16 x 16 question grid instead of one question, and today's five output maps."""
from dataclasses import asdict, dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from reconstruction_ai.model import ModelConfig, Residual2D, WaveEncoder, build_model

from . import safe
from .das_picture import DasPicture


@dataclass(frozen=True)
class ConfigB:
    kind: str = 'B'; frequencies: bool = False; width: int = 32; embedding: int = 192; heads: int = 8; dropout: float = .1; temporal_bins: int = 32; levels: tuple = (36, 72, 128); blocks: int = 2; out: int = 32
    task_blocks: int = 0; architecture: str = 'baseline'          # read by the start value of the centre map


class BasicBlock(nn.Module):
    """ResNet block: two 3 x 3 filters and a shortcut. GroupNorm as in A, because batches are small when many recordings are used."""
    def __init__(self, a, b, stride, dropout): super().__init__(); self.main = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1), nn.GroupNorm(1, b), nn.GELU(), nn.Dropout2d(dropout), nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(1, b)); self.skip = nn.Conv2d(a, b, 1, stride) if a != b or stride != 1 else nn.Identity()

    def forward(self, x): return F.gelu(self.main(x)+self.skip(x))


class ModelB(nn.Module):
    def __init__(self, config):
        super().__init__(); self.config = c = config; e, d = c.embedding, c.dropout; w0, w1, w2 = c.levels; self.das = DasPicture(safe.COPIES/'das_tables.npz', c.frequencies)
        self.encoder = WaveEncoder(replace(ModelConfig(), width=c.width, embedding=e, temporal_bins=c.temporal_bins)); self.geometry = nn.Sequential(nn.Linear(11, e), nn.GELU(), nn.Linear(e, e)); self.norm = nn.LayerNorm(e); self.dropout = nn.Dropout(d); self.null = nn.Parameter(torch.zeros(1, 1, e))
        stage = lambda a, b, stride: nn.Sequential(*[BasicBlock(a if k == 0 else b, b, stride if k == 0 else 1, d) for k in range(c.blocks)]); self.stem = nn.Sequential(nn.Conv2d(self.das.channels, w0, 7, padding=3), nn.GroupNorm(1, w0), nn.GELU()); self.enc1, self.enc2, self.enc3 = stage(w0, w0, 1), stage(w0, w1, 2), stage(w1, w2, 2)
        n = 16; xy = (torch.arange(n)+.5)/n; y, x = torch.meshgrid(xy, xy, indexing='ij'); self.register_buffer('grid', torch.stack([x, y], -1).reshape(1, n*n, 2), persistent=False); self.query = nn.Sequential(nn.Linear(2, e), nn.GELU(), nn.Linear(e, e)); self.ask = nn.Conv2d(w2, e, 1); self.attention = nn.MultiheadAttention(e, c.heads, dropout=d, batch_first=True); self.back = nn.Conv2d(e, w2, 1)
        self.dec2, self.dec1, self.last = Residual2D(w2+w1, w1, d), Residual2D(w1+w0, w0, d), Residual2D(w0, c.out, d); self.head = nn.Conv2d(c.out, 5, 1)

    def forward(self, obs):
        mask = obs['observed']; b, m = mask.shape; x = torch.where(mask[..., None, None], obs['signals'], 0.); g = torch.where(mask[..., None], obs['context'], 0.); h = obs['thickness_mm'].reshape(-1, 1, 1, 1)
        if not torch.isfinite(x).all() or not torch.isfinite(g).all(): raise ValueError('acquired data must be finite')
        tokens = self.dropout(self.norm(self.encoder(x.flatten(0, 1)).reshape(b, m, -1)+self.geometry(g))); tokens = torch.cat([tokens, self.null.expand(b, -1, -1)], 1); valid = torch.cat([mask, ~mask.any(1, keepdim=True)], 1)
        a = self.enc1(self.stem(self.das(obs))); q = self.enc2(a); z = self.enc3(q)
        ask = self.ask(z).flatten(2).transpose(1, 2)+self.query(self.grid); z = z+self.back((self.attention(ask, tokens, tokens, key_padding_mask=~valid, need_weights=False)[0]+ask).transpose(1, 2).reshape(b, -1, 16, 16))
        up = lambda v: F.interpolate(v, scale_factor=2, mode='bilinear', align_corners=False); z = self.dec2(torch.cat([up(z), q], 1)); z = self.dec1(torch.cat([up(z), a], 1)); out = self.head(self.last(up(z)))
        p = out[:, :1].sigmoid(); a, beta = F.softplus(out[:, 1:2])+.05, F.softplus(out[:, 2:3])+.05; conditional = a/(a+beta); mean = p*conditional*h; second = p*a*(a+1)/((a+beta)*(a+beta+1))*h.square()          # exactly as in A
        return {'footprint_logits': out[:, :1], 'footprint': p, 'center_logits': out[:, 3:4], 'center': out[:, 3:4].sigmoid(), 'surrogate_center_logits': out[:, 4:5], 'surrogate_center': out[:, 4:5].sigmoid(), 'alpha': a, 'beta': beta, 'depth_mm': mean, 'conditional_depth_mm': conditional*h, 'remaining_thickness_mm': h-mean, 'aleatoric_variance_mm2': (second-mean.square()).clamp_min(0)}


def build(config):
    """config: dict with kind 'B' (ConfigB) or the settings of the usual AI."""
    if config.get('kind') == 'B': return ModelB(ConfigB(**{**config, 'levels': tuple(config['levels'])}))
    return build_model(ModelConfig(**config))


def config_of(net): return asdict(net.config)
def weights(net): return sum(p.numel() for p in net.parameters())
