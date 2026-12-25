"""Compact set-to-spatial reconstruction with a bounded hurdle-Beta output."""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from .objectives import LossOptions,center_focal


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "baseline"
    output_size: int = 64
    width: int = 16
    embedding: int = 64
    heads: int = 4
    dropout: float = .1
    aggregation: str = "attention"
    temporal_bins: int = 8
    temporal_stride: int = 32
    spatial_grid: int = 8
    decoder_blocks: int = 0
    task_blocks: int = 0
    physics_mode: str = "none"
    physics_missing: str = "error"
    physics_skip: bool = False
    arrival_lookup: bool = False
    arrival_grid: int = 64
    arrival_mixed: bool = False      # also look up waves that change type at the defect (S0 then A0, A0 then S0)
    arrival_dropout: float = 0.
    accuracy_width: int = 44
    accuracy_embedding: int = 128
    accuracy_tokens: int = 64
    accuracy_local_tokens: int = 128
    accuracy_patch: int = 16
    accuracy_record_chunk: int = 4
    accuracy_checkpoint: bool = True
    accuracy_travel_time: bool = True
    accuracy_version: int = 0
    physics_bias_cap: float = .5
    physics_dropout: float = .25
    roi_min_separation_mm: float = 5.
    accuracy_checkpoint_min_samples: int = 0
    attention_query_chunk: int = 64
    attention_backend: str = "auto"
    accuracy_ffts: tuple = (128,512,4096)
    roi_count: int = 4
    roi_size: int = 64
    roi_extent: float = .2
    roi_threshold: float = .3

    def __post_init__(self):
        if self.architecture not in ("baseline","accuracy"):raise ValueError("unknown reconstruction architecture")
        if self.accuracy_version not in (0,1,2):raise ValueError("unsupported accuracy checkpoint version")
        if self.accuracy_checkpoint_min_samples<0 or self.attention_query_chunk<1 or self.attention_backend not in ("auto","math","flash","efficient"):
            raise ValueError("invalid checkpoint threshold/attention kernel configuration")
        if not 0<=self.physics_bias_cap<=1 or not 0<=self.physics_dropout<1 or self.roi_min_separation_mm<=0:
            raise ValueError("invalid physics guard or physical ROI separation")
        if self.architecture=="accuracy" and self.output_size<32:raise ValueError("accuracy model requires output >=32; 256 is the intended research grid")
        if self.output_size not in (16, 32, 64, 128, 256, 512):
            raise ValueError("output grid must be an explicit supported power of two")
        if self.width < 4 or self.embedding < 8 or self.heads < 1 or self.embedding % self.heads:
            raise ValueError("invalid model width, embedding, or attention heads")
        if not 0 <= self.dropout < 1 or self.aggregation not in ("attention", "mean"):
            raise ValueError("invalid dropout or aggregation")
        if type(self.temporal_bins) is not int or not 1 <= self.temporal_bins <= 128:
            raise ValueError("temporal_bins must be an integer from 1 to 128")
        if self.temporal_stride not in (8,16,32):
            raise ValueError("temporal_stride (samples per time step inside the encoder) must be 8, 16 or 32")
        if self.physics_skip and (self.physics_mode=="none" or self.architecture!="baseline"):
            raise ValueError("physics_skip needs physics maps and the baseline architecture")
        if self.arrival_lookup and (self.architecture!="baseline" or self.arrival_grid not in (32,64,128) or self.arrival_grid>self.output_size):
            raise ValueError("arrival_lookup needs the baseline architecture and a grid of 32, 64 or 128 cells")
        if type(self.arrival_mixed) is not bool or not 0 <= self.arrival_dropout < 1 or ((self.arrival_mixed or self.arrival_dropout) and not self.arrival_lookup):
            raise ValueError("arrival_mixed and arrival_dropout belong to arrival_lookup")
        if self.spatial_grid not in (8,16,32) or self.spatial_grid > self.output_size:
            raise ValueError("spatial grid must be 8,16,32 and no larger than output")
        if any(type(v) is not int or not 0 <= v <= 4 for v in (self.decoder_blocks,self.task_blocks)):
            raise ValueError("additional decoder/task blocks must be integers in [0,4]")
        if self.physics_mode not in ("none","das","rapid","both") or self.physics_missing not in ("error","mask"):
            raise ValueError("invalid physics input mode or missing-metadata policy")
        if self.accuracy_width<8 or self.accuracy_width%4 or self.accuracy_embedding%self.heads:
            raise ValueError("accuracy width must divide into four branches and heads must divide embedding")
        if self.accuracy_tokens<64 or self.accuracy_local_tokens<self.accuracy_tokens or self.accuracy_patch<4 or self.accuracy_record_chunk<1:
            raise ValueError("accuracy model requires at least 64 global tokens and a valid patch/chunk size")
        if not 0<=self.roi_count<=8 or self.roi_size not in (16,32,64) or not 0<self.roi_extent<=1 or not 0<=self.roi_threshold<=1:
            raise ValueError("invalid local refinement geometry")
        if len(self.accuracy_ffts)!=3 or len(set(self.accuracy_ffts))!=3 or any(type(n) is not int or n<16 or n>8192 or n&(n-1) for n in self.accuracy_ffts):
            raise ValueError("three power-of-two STFT sizes from 16 to 8192 required")


class Residual1D(nn.Module):
    def __init__(self, incoming, outgoing, stride=1):
        super().__init__()
        self.main = nn.Sequential(nn.Conv1d(incoming, outgoing, 7, stride, 3),
                                  nn.GroupNorm(1, outgoing), nn.GELU(),
                                  nn.Conv1d(outgoing, outgoing, 5, padding=2), nn.GroupNorm(1, outgoing))
        self.skip = nn.Conv1d(incoming, outgoing, 1, stride) if (incoming != outgoing or stride != 1) else nn.Identity()

    def forward(self, x):
        return F.gelu(self.main(x) + self.skip(x))


class WaveEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w, e = cfg.width, cfg.embedding
        strides = {32: (4, 4, 2), 16: (4, 4, 1), 8: (4, 2, 1)}[cfg.temporal_stride]
        self.temporal = nn.Sequential(Residual1D(2, w, strides[0]), Residual1D(w, 2*w, strides[1]),
                                      Residual1D(2*w, 2*w, strides[2]), nn.AdaptiveAvgPool1d(cfg.temporal_bins),
                                      nn.Flatten(), nn.Linear(2*w*cfg.temporal_bins, e))
        self.amplitude = nn.Linear(2, e)

    def forward(self, wave):
        # Explicit amplitude bypass: normalization in the residual blocks must
        # not erase size/depth evidence. Fixed training-domain RMS only upstream.
        return self.finish(wave, self.temporal[0](wave))

    def finish(self, wave, first):
        return self.temporal[1:](first) + self.amplitude(torch.log1p(wave.square().mean(-1).clamp_min(1e-12).sqrt()))


class Residual2D(nn.Module):
    def __init__(self, incoming, outgoing, dropout):
        super().__init__()
        self.main = nn.Sequential(nn.Conv2d(incoming, outgoing, 3, padding=1), nn.GroupNorm(1, outgoing), nn.GELU(),
                                  nn.Dropout2d(dropout), nn.Conv2d(outgoing, outgoing, 3, padding=1), nn.GroupNorm(1, outgoing))
        self.skip = nn.Conv2d(incoming, outgoing, 1) if incoming != outgoing else nn.Identity()

    def forward(self, x):
        return F.gelu(self.main(x) + self.skip(x))


class Reconstructor(nn.Module):
    """Inference consumes observations only. No simulator or labels are needed.

    P(loss>0) and conditional Beta(loss/thickness) define a bounded mixture;
    expected loss, remaining thickness, and variance are derived consistently.
    A distinct surrogate head prevents magnet locations becoming hole masks.
    """
    def __init__(self, config=ModelConfig()):
        super().__init__()
        if config.architecture!="baseline":raise ValueError("Reconstructor is the independent baseline; use build_model for accuracy architecture")
        self.config = config
        w, e = config.width, config.embedding
        self.encoder = WaveEncoder(config)
        self.geometry = nn.Sequential(nn.Linear(11, e), nn.GELU(), nn.Linear(e, e))
        self.norm = nn.LayerNorm(e)
        self.dropout = nn.Dropout(config.dropout)
        self.null = nn.Parameter(torch.zeros(1, 1, e))
        n = config.spatial_grid
        xy = torch.linspace(1/(2*n), 1-1/(2*n), n)
        yy, xx = torch.meshgrid(xy, xy, indexing="ij")
        self.register_buffer("grid", torch.stack([xx, yy], -1).reshape(1, n*n, 2))
        self.query = nn.Sequential(nn.Linear(2, e), nn.GELU(), nn.Linear(e, e))
        self.attention = nn.MultiheadAttention(e, config.heads, dropout=config.dropout, batch_first=True)
        self.project = nn.Conv2d(e, w*4, 1)
        blocks, ch = [], w*4
        for _ in range(int(math.log2(config.output_size // n))):
            nxt = max(w, ch // 2)
            blocks += [nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), Residual2D(ch, nxt, config.dropout)]
            ch = nxt
        blocks += [Residual2D(ch,ch,config.dropout) for _ in range(config.decoder_blocks)]
        self.decoder = nn.Sequential(*blocks)
        self.head = nn.Conv2d(ch, 5, 1) if not config.task_blocks else nn.Identity()
        if config.task_blocks:
            # Separate feature adapters for occupancy, conditional depth and
            # centers; the physically linked output distribution remains shared.
            self.task_adapters = nn.ModuleList([
                nn.Sequential(*[Residual2D(ch,ch,config.dropout) for _ in range(config.task_blocks)],nn.Conv2d(ch,outputs,1))
                for outputs in (1,2,1,1)])
        if config.physics_mode != "none":
            self.physics_encoder = nn.Sequential(nn.Conv2d(4,w,3,padding=1),nn.GELU(),
                                                 nn.AdaptiveAvgPool2d((n,n)),nn.Conv2d(w,w*4,1))
        sizes = [n*2**(i+1) for i in range(int(math.log2(config.output_size//n)))]
        widths = [b.main[0].out_channels for b in self.decoder if isinstance(b, Residual2D)][:len(sizes)]
        if config.arrival_lookup:
            from .arrivals import ArrivalLookup
            self.arrivals = ArrivalLookup(w, w, e, grid=config.arrival_grid, mixed=config.arrival_mixed, dropout=config.arrival_dropout)
            self.arrival_levels = nn.ModuleList([nn.Conv2d(w, c, 1) for c in (w*4, *widths)])
        if config.physics_skip:
            # The path above averages the maps down to spatial_grid cells. Here every decoder
            # level also gets them at its own resolution, up to the output grid.
            self.physics_levels = nn.ModuleList([nn.Sequential(nn.Conv2d(4,c,3,padding=1),nn.GELU(),nn.Conv2d(c,c,3,padding=1)) for c in widths])

    def forward(self, obs):
        x, c, mask = obs["signals"], obs["context"], obs["observed"]
        if (x.ndim != 4 or x.shape[2] != 2 or x.shape[-1] < 64 or mask.dtype != torch.bool
                or x.shape[:2] != mask.shape or c.shape != (*mask.shape, 11)):
            raise ValueError("invalid observed waveform/context/mask shapes")
        x = torch.where(mask[..., None, None], x, 0.)
        c = torch.where(mask[..., None], c, 0.)
        h = obs["thickness_mm"].reshape(-1, 1, 1, 1)
        if len(h) != len(x) or not torch.isfinite(h).all() or (h <= 0).any():
            raise ValueError("positive finite thickness per plate required")
        if not torch.isfinite(x).all() or not torch.isfinite(c).all():
            raise ValueError("acquired data must be finite")
        b, m, _, t = x.shape
        first, tokens = self.read_recordings(x, c)
        found = None
        if self.config.arrival_lookup:
            echo = obs.get("echo_samples")
            if echo is None or echo.shape[:2] != (b, m) or not torch.isfinite(echo).all():
                raise ValueError("arrival lookup requires finite echo positions for every recording (reconstruction_ai.large.prepare makes them)")
            row = mask.flatten().nonzero()[:, 0]
            found = self.arrivals(first[row], tokens.flatten(0, 1)[row], echo.flatten(0, 1)[row], c.flatten(0, 1)[row], row//m, b)
        return self.draw(tokens, mask, found, obs.get("physics_maps"), h)

    def read_recordings(self, x, c):
        """The part that sees one recording at a time: x [B, M, 2, T], c [B, M, 11] -> time steps [B*M, ...] (arrival lookup only) and tokens [B, M, E]."""
        b, m, _, t = x.shape
        wave, first = x.reshape(b*m, 2, t), None
        if self.config.arrival_lookup:
            first = self.encoder.temporal[0](wave)
            encoded = self.encoder.finish(wave, first)
        else:
            encoded = self.encoder(wave)
        return first, self.dropout(self.norm(encoded.reshape(b, m, -1) + self.geometry(c)))

    def draw(self, tokens, mask, found, maps, h):
        """The part that joins the recordings of a plate and draws its maps. found: finished arrival maps; h: thickness [B, 1, 1, 1] in mm."""
        b = len(tokens)
        tokens = torch.cat([tokens, self.null.expand(b, -1, -1)], 1)
        valid = torch.cat([mask, ~mask.any(1, keepdim=True)], 1)
        q = self.query(self.grid).expand(b, -1, -1)
        if self.config.aggregation == "attention":
            latent = self.attention(q, tokens, tokens, key_padding_mask=~valid, need_weights=False)[0] + q
        else:
            mean = torch.where(valid[..., None], tokens, 0).sum(1) / valid.sum(1, keepdim=True)
            latent = mean[:, None] + q
        n = self.config.spatial_grid
        z = self.project(latent.transpose(1, 2).reshape(b, -1, n, n))
        if self.config.physics_mode != "none":
            if maps is None or maps.shape != (b,4,self.config.output_size,self.config.output_size) or not torch.isfinite(maps).all():
                raise ValueError("physics model requires finite acquired-only four-channel maps")
            z = z + self.physics_encoder(maps)
        fit = lambda v, size: (v if size == v.shape[-1] else F.adaptive_avg_pool2d(v, size) if size < v.shape[-1]
                               else F.interpolate(v, size=size, mode="bilinear", align_corners=False))
        if self.config.arrival_lookup:
            z = z + self.arrival_levels[0](fit(found, n))
        if self.config.physics_skip or self.config.arrival_lookup:
            features, level = z, 0
            for block in self.decoder:
                if isinstance(block, Residual2D) and level < int(math.log2(self.config.output_size//n)):
                    size = features.shape[-1]
                    features = block(features)
                    if self.config.physics_skip: features = features + self.physics_levels[level](fit(maps, size))
                    if self.config.arrival_lookup: features = features + self.arrival_levels[level+1](fit(found, size))
                    level += 1
                else:
                    features = block(features)
        else:
            features = self.decoder(z)
        out = (torch.cat([branch(features) for branch in self.task_adapters],1)
               if self.config.task_blocks else self.head(features))
        p = out[:, :1].sigmoid()
        a, beta = F.softplus(out[:, 1:2]) + .05, F.softplus(out[:, 2:3]) + .05
        conditional = a / (a + beta)
        mean = p * conditional * h
        second = p * a * (a + 1) / ((a + beta) * (a + beta + 1)) * h.square()
        return {"footprint_logits": out[:, :1], "footprint": p,
                "center_logits": out[:, 3:4], "center": out[:, 3:4].sigmoid(),
                "surrogate_center_logits": out[:, 4:5], "surrogate_center": out[:, 4:5].sigmoid(),
                "alpha": a, "beta": beta, "depth_mm": mean,
                "conditional_depth_mm": conditional*h, "remaining_thickness_mm": h - mean,
                "aleatoric_variance_mm2": (second - mean.square()).clamp_min(0)}


def masked_loss(pred, labels, thickness_mm, weights=None,support=None,options=LossOptions(),prepared=None):
    """Task means are separately normalized; unknown entries have zero gradient.

    Depth-map supervision anchors the expected mixture loss; conditional Beta
    likelihood uses only explicitly known positive depth pixels. No fabricated
    zeros or per-pixel depth inferred from a region-average label are accepted.

    options.footprint="unbalanced" gives every known pixel equal weight in BOTH
    losses that act on occupancy (footprint BCE and expected loss). Dice keeps
    small defects from being ignored, and a positive-pixel-only term, which has
    no occupancy gradient, keeps physical depth strongly supervised. The accuracy
    model passes no weight for those two because it has its own versions.
    """
    weights = weights or {"footprint": 1., "center": .25, "surrogate_center": .25, "depth_mm": 1., "beta_nll": .05,
                          "dice": .5, "physical_depth": 1.}
    unbalanced = options.footprint == "unbalanced"
    losses = {}
    for name in ("footprint", "center", "surrogate_center"):
        if name not in labels:
            continue
        value, valid = labels[name]
        if not (support[name] if support is not None else valid.any()):
            continue
        target = torch.where(valid, value, 0.)
        logits = pred[name + "_logits"]
        if name == "center" and options.center == "gaussian_focal":
            if prepared is None or "center_heatmap" not in prepared:
                raise ValueError("gaussian center objective requires prepared physical-width targets")
            losses[name] = center_focal(logits, prepared["center_heatmap"], valid)
            continue
        raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        if name == "footprint" and unbalanced:
            losses[name] = raw[valid].mean()
            if not weights.get("dice"): continue
            p = torch.where(valid, pred["footprint"], 0.)
            losses["dice"] = 1-(2*(p*target).sum()+1)/(p.sum()+target.sum()+1)
            continue
        # Balance known foreground/background without allowing localization-only
        # datasets to increase depth-loss weight by their pixel/sample count.
        pos, neg = valid & (target > 0), valid & (target == 0)
        terms = [raw[v].mean() for v,flag in ((pos,name+"_positive"),(neg,name+"_zero")) if (support[flag] if support is not None else v.any())]
        losses[name] = sum(terms) / len(terms)
    if "depth_mm" in labels:
        value, valid = labels["depth_mm"]
        h = thickness_mm.reshape(-1, 1, 1, 1)
        if support["depth_mm"] if support is not None else valid.any():
            target = torch.where(valid, value, 0.)
            raw = F.smooth_l1_loss(pred["depth_mm"] / h, target / h, reduction="none", beta=.05)
            regions = [v for v,flag in ((valid&(target>0),"depth_mm_positive"),(valid&(target==0),"depth_mm_zero")) if (support[flag] if support is not None else v.any())]
            losses["depth_mm"] = raw[valid].mean() if unbalanced else sum(raw[v].mean() for v in regions) / len(regions)
            pos = valid & (target > 0)
            if support["depth_mm_positive"] if support is not None else pos.any():
                if unbalanced and weights.get("physical_depth"):
                    losses["physical_depth"] = F.smooth_l1_loss(pred["conditional_depth_mm"] / h, target / h, reduction="none", beta=.05)[pos].mean()
                y = (target / h).clamp(1e-5, 1-1e-5)
                a, b = pred["alpha"], pred["beta"]
                nll = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a+b) - (a-1)*y.log() - (b-1)*torch.log1p(-y)
                losses["beta_nll"] = nll[pos].mean()
    total = sum((weights.get(k, 0.)*v for k, v in losses.items()), pred["depth_mm"].sum()*0.)
    return total, losses


class MaskedWavePretrainer(nn.Module):
    """Reconstruct masked time segments using only acquired training traces."""
    def __init__(self, encoder, embedding, n_time):
        super().__init__()
        self.encoder = encoder
        self.decoder = nn.Sequential(nn.Linear(embedding, embedding*2), nn.GELU(), nn.Linear(embedding*2, 2*n_time))
        self.n_time = n_time

    def forward(self, signals, generator):
        n, ch, t = signals.shape
        if t != self.n_time:
            raise ValueError("pretrain in compatible time-length buckets")
        blocks = torch.rand(n, 1, 8, generator=generator, device="cpu") < .4
        blocks[:, :, 0] = True  # nonempty masked target
        hidden = F.interpolate(blocks.float(), size=t, mode="nearest").bool().to(signals.device).expand(-1, ch, -1)
        masked = torch.where(hidden, 0., signals)
        prediction = self.decoder(self.encoder(masked)).reshape(n, ch, t)
        return F.mse_loss(prediction[hidden], signals[hidden])


def build_model(config):
    if config.architecture=="accuracy":
        from .accuracy import AccuracyReconstructor
        return AccuracyReconstructor(config)
    return Reconstructor(config)
