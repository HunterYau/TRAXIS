"""Amplitude bypass and time-ordered attentive statistics, on acquired traces."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def amplitude_summary(wave):
    """Per-channel absolute mean, RMS, energy, peak and four Parseval bands.

    Values use the frozen training-domain RMS units, not per-trace scaling.
    Bands are fractions of Nyquist: [0,.01), [.01,.05), [.05,.2), [.2,1].
    They are descriptors, not claimed excitation-centered physical filters.
    """
    wave=wave.float();n=wave.shape[-1]
    power=wave.square()
    basic=[wave.abs().mean(-1),power.mean(-1).clamp_min(1e-20).sqrt(),power.sum(-1),wave.abs().amax(-1)]
    spectrum=torch.fft.rfft(wave,norm="ortho").abs().square()/n
    multiplicity=torch.full_like(spectrum,2.);multiplicity[...,0]=1.
    if n%2==0:multiplicity[...,-1]=1.
    spectrum=spectrum*multiplicity
    frequency=torch.arange(spectrum.shape[-1],device=wave.device)*2/n
    edges=(0.,.01,.05,.2,1.000001)
    bands=[spectrum[..., (frequency>=a)&(frequency<b)].sum(-1) for a,b in zip(edges,edges[1:])]
    return torch.log1p(torch.stack(basic+bands,-1)).flatten(1)


class OrderedStatistics(nn.Module):
    """Nonoverlapping ordered bins preserve weighted means, spread and signed peaks."""
    def __init__(self,embedding):
        super().__init__();self.score=nn.Linear(embedding,1)
        self.project=nn.Linear(3*embedding,embedding)

    def forward(self,features,count,centers=None,widths=None):
        b,n,e=features.shape;count=min(count,n);width=math.ceil(n/count)
        begin=torch.arange(count,device=features.device)*n//count
        end=(torch.arange(count,device=features.device)+1)*n//count
        index=begin[:,None]+torch.arange(width,device=features.device)[None]
        valid=index<end[:,None]
        values=features[:,index.clamp_max(n-1)]
        # Accumulate statistics/softmax in FP32, including under BF16 training.
        values=values.float()
        logits=self.score(values).float().squeeze(-1).masked_fill(~valid[None],float("-inf"))
        weights=logits.softmax(-1)
        mean=(weights[...,None]*values).sum(2)
        variance=(weights[...,None]*(values-mean[:,:,None]).square()).sum(2)
        signed_peak=values.gather(2,values.abs().masked_fill(~valid[None,:,:,None],-1).argmax(2,keepdim=True)).squeeze(2)
        base=(values*valid[None,:,:,None]).sum(2)/valid.sum(-1)[None,:,None]
        pooled=base+self.project(torch.cat([mean,(variance+1e-8).sqrt(),signed_peak],-1))
        time=(index.float()+.5)/n if centers is None else centers[index.clamp_max(n-1)]
        centroid=(weights*time[None]).sum(-1)
        if widths is None:return pooled,centroid
        # Bin support depends on the actual patches, not learned attention or
        # any other record/time origin. Last partial patches keep true width.
        support=(widths[index.clamp_max(n-1)]*valid).sum(-1)[None].expand(b,-1)
        return pooled,centroid,support


def patch_clock(length,patch,device):
    start=torch.arange(math.ceil(length/patch),device=device)*patch
    stop=(start+patch).clamp_max(length)
    return ((start+stop-1).float()/2)/length,(stop-start).float()/length


def align_spectral(features,hop,centers_samples):
    """Linear sampling on STFT frame centers j*hop (center=True)."""
    at=(centers_samples/hop).clamp(0,features.shape[-1]-1)
    left=at.floor().long();right=(left+1).clamp_max(features.shape[-1]-1)
    fraction=(at-left).to(features.dtype)
    return features[...,left]*(1-fraction)+features[...,right]*fraction
