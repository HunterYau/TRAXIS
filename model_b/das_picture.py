"""The improved DAS of the final test (reconstruction_ai/large/das.py) for whole batches on the graphics card. Same formulas, same tables; compared with das.py in check.py. No weights, nothing is learned here."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reconstruction_ai.large import das
from reconstruction_ai.large.core import FREQ, OPT, PLATE
from reconstruction_ai.large.prepare import analytic

CELLS, BIN, TIMES, WIDE, STEPS = das.CELLS, das.BIN, das.TIMES, das.WIDE, das.STEPS
STRENGTH, CONTRAST = .15, 4.          # typical sizes of the pictures: only constant factors, so that the network gets numbers around 1


class DasPicture(nn.Module):
    """obs (as for the reconstruction AI) -> pictures [B, channels, 64, 64]. Channels: DAS picture as in the final test (rise + likeness, both in usual deviations), strength of the rise, coverage; frequencies: plus the rise of each frequency alone, not smoothed."""
    def __init__(self, file, frequencies=False):
        super().__init__(); z = np.load(file, allow_pickle=False); self.c = json.loads(str(z['settings'])); c = self.c; assert c['gain'] == 1 and c['share'] == 1 and c['clip'] == 1 and c['flat'] == 1 and c['smooth'] == 30; self.frequencies = frequencies; self.channels = 3+5*frequencies
        keep = lambda k, v: self.register_buffer(k, torch.as_tensor(np.asarray(v)), persistent=False); [keep(k, z[k].astype(np.float32)) for k in ('usual', 'flat', 'typical', 'scatter')]; keep('weight', das.weights(np.arange(280), c).astype(np.float32)); s = OPT.sensors/PLATE; keep('ends', np.concatenate([s[OPT.tx], s[OPT.rx]], 1).astype(np.float32)); keep('freq', np.asarray(FREQ).astype(np.int64)); from reconstruction_ai.large.core import KHZ; keep('khz', np.array([KHZ[f]/1000 for f in FREQ], np.float32))
        sd = c['smooth']/das.STEP; r = int(4*sd+.5); x = torch.arange(-r, r+1, dtype=torch.float64); g = torch.exp(-.5*(x/sd)**2); keep('bell', (g/g.sum()).float()); self.r = r

    def options(self, context):
        """Which of the 280 recordings each row is, from its places and frequency."""
        far = (context[:, None, :4]-self.ends[None]).abs().sum(2)+(context[:, None, 4]-self.khz[None]).abs(); v, k = far.min(1)
        if len(v) and float(v.max()) > 1e-3: raise ValueError('a recording that is not one of the 280')
        return k

    def smooth(self, I): r = self.r; I = F.pad(I[:, None], (r, r, r, r), mode='replicate'); return F.conv2d(F.conv2d(I, self.bell[None, None, None]), self.bell[None, None, :, None])[:, 0]

    @staticmethod
    def standard(I): v = I.flatten(1); m = das_median(v); return (I-m[:, None, None])/(1.4826*das_median((v-m[:, None]).abs())+1e-9)[:, None, None]

    def curves(self, signal, u):
        e = analytic(signal).abs(); e = F.pad(e, (BIN//2, 0))[:, :TIMES*BIN].reshape(len(e), TIMES, BIN); n = torch.full((TIMES,), float(BIN), device=e.device); n[0] = BIN-BIN//2; at = torch.arange(TIMES, device=e.device)[None]
        ok = (at >= (u.amin((1, 2))/BIN).round()[:, None]) & (at <= (u.amax((1, 2))/BIN).round()[:, None]); return (e.sum(2)/n+1e-3).log(), ok

    def rise(self, l, ok, t, rec):
        c = self.c; l = torch.where(ok, l-self.usual[self.freq[rec]], 0.).double(); z = l.new_zeros(len(l), 1); C, N = torch.cat([z, l.cumsum(1)], 1), torch.cat([z, ok.double().cumsum(1)], 1)
        def mean(a, b): i, j = ((v.double()/BIN).round().long().clamp(0, TIMES) for v in (a, b)); n = N.gather(1, j)-N.gather(1, i); return ((C.gather(1, j)-C.gather(1, i))/n.clamp_min(1)).float(), n > 0
        a, x = mean(t+c['off'], t+c['off']+c['after']); b, y = mean(t+c['off']-c['gap']-c['before'], t+c['off']-c['gap']); m = (l.sum(1, keepdim=True)/ok.sum(1, keepdim=True).clamp_min(1)).float(); return ((a-m)-c['beta']*(b-m)).clamp(-c['clip'], c['clip']), x & y

    def fit(self, l, ok, t, rec, own, b):
        f = self.freq[rec]; l = l-(torch.where(ok, l, 0.).sum(1)/ok.sum(1).clamp_min(1))[:, None]; J = l.new_zeros(len(l), STEPS); N = J.clone()
        for q in range(5):                                           # one frequency at a time: less memory
            r = (f == q).nonzero()[:, 0]
            if not len(r): continue
            T = self.typical[q]; there = torch.isfinite(T); w = 1/self.scatter[q]; d = ((l[r, None]-torch.where(there, T, 0.)[None])**2*w).clamp_max(das.MOST); k = (ok[r, None] & there[None]).float(); N[r] = k.sum(2); J[r] = -(d*k).sum(2)/k.sum(2).clamp_min(1)
        low = J.new_full((b,), torch.inf).scatter_reduce(0, own, J.masked_fill(N == 0, torch.inf).amin(1), 'amin'); J = torch.where(N > 0, J, low[own][:, None].nan_to_num(posinf=0.))
        x = (t/WIDE-.5).clamp(0, STEPS-1.001); i = x.floor().long(); w = x-i; v = J.gather(1, i)*(1-w)+J.gather(1, i+1)*w; return v.new_zeros(b, CELLS**2).index_add(0, own, v)/torch.bincount(own, minlength=b).clamp_min(1)[:, None]

    @torch.no_grad()
    @torch.autocast('cuda', enabled=False)
    def forward(self, obs):
        mask = obs['observed']; b, m = mask.shape; has = obs['context'][..., 10] > .5; row = (mask & has).flatten().nonzero()[:, 0]; out = obs['signals'].new_zeros(b, self.channels, CELLS, CELLS)
        if not len(row): return out                                 # without a healthy scan there is no DAS picture
        own = row//m; rec = self.options(obs['context'].flatten(0, 1)[row]); u = obs['echo_samples'].flatten(0, 1)[row, :2]; t = u[:, 1]; l, ok = self.curves(obs['signals'].flatten(0, 1)[row, 1], u); q, k = self.rise(l, ok, t, rec); w = self.weight[rec]*k; v = (q-self.flat[rec])*w
        add = lambda x, o, n: x.new_zeros(n, x.shape[1]).index_add(0, o, x); W = add(w, own, b); raw = (add(v, own, b)/W.clamp_min(1e-6)).reshape(b, CELLS, CELLS); P = self.smooth(raw); here = torch.bincount(own, minlength=b) > 0
        I = (self.standard(P)+self.standard(self.fit(l, ok, t, rec, own, b).reshape(b, CELLS, CELLS))).clamp(-20, 20); out[:, 0], out[:, 1], out[:, 2] = I/CONTRAST, P/STRENGTH, torch.log1p(W).reshape(b, CELLS, CELLS)/4
        if self.frequencies: o = own*5+self.freq[rec]; out[:, 3:] = (add(v, o, 5*b)/add(w, o, 5*b).clamp_min(1e-6)).reshape(b, 5, CELLS, CELLS)/STRENGTH/2
        return out*here[:, None, None, None]


def das_median(v):
    """As numpy: the mean of the two middle values."""
    s = v.sort(1).values; n = v.shape[1]; return (s[:, (n-1)//2]+s[:, n//2])/2
