"""Small imperfections of real setups, each with its own switch. ARTIFICIAL PLATES ONLY - NOT REALISTIC. The sizes below are chosen, not measured.

* positions: every PZT sits up to 1.5 mm beside its planned place. The AI still gets the planned place.
* speeds: the plate is up to 3% thicker or thinner, and its waves up to 1% faster or slower, than assumed.
* glue: every PZT has its own strength and timing, which change smoothly with frequency.
* scope: recordings are rounded like an 8-bit oscilloscope does (no scope has been chosen yet; 8 bits is the coarsest usual kind).

All four are the same in the healthy and the new recording of a plate. Only temperature (all waves a little slower or faster) differs between them."""
import json
import time

import numpy as np
import torch

from .common import DT, OUT, T, save_torch, seed_of
from .plates import SEED, WORLD, Plates

KINDS = ('positions', 'speeds', 'glue', 'scope'); SIZE = dict(position_mm=1.5, thickness=.03, speed=.01, glue_strength=.10, glue_delay_us=.2, scope_bits=8, scope_room=(1.1, 2.5))
STORE = OUT/'improve'; KNOTS = torch.tensor([50e3, 150e3, 250e3, 350e3, 450e3]); PAD = 2304


def stored(kinds): return '+'.join(k for k in ('positions', 'speeds') if k in kinds)          # these two change the waves themselves, so their signals are made beforehand


def make(split, kinds, g):
    """Healthy and new signals of every plate, twice: at the same temperature, and with another temperature. Training: up to 1.2% speed change; checks: 0.5%."""
    from .signals import H, Maker, load_fit
    name = stored(kinds); f = STORE/f'{split}_imperfect_{name}.pt'
    if not name or f.exists(): return
    P = Plates(split); n = len(P); rng = np.random.default_rng(seed_of(SEED, 'imperfect', split)); out = {k: torch.empty(n, 2, 140, T, dtype=torch.float16) for k in ('healthy', 'new')}; facts = []; fit = load_fit(); t = time.time()
    for i in range(n):
        for v in range(2):
            r, a = SIZE['position_mm']*np.sqrt(rng.random(8)), rng.uniform(0, 2*np.pi, 8); thick, slow = rng.uniform(-1, 1)*SIZE['thickness'], rng.uniform(-1, 1)*SIZE['speed']; warm = rng.choice((-1, 1))*(float(np.exp(rng.uniform(np.log(5e-4), np.log(.012)))) if split == 'train' else .005)*(v == 1)     # always drawn, so every switch setting gets the same values
            shift = np.stack([r*np.cos(a), r*np.sin(a)], 1)*('positions' in kinds); thick, slow = thick*('speeds' in kinds), slow*('speeds' in kinds); k = dict(shift=shift, thickness=H*(1+thick)); M = Maker(fit, stretch=1+slow, **k); h = M.healthy(); M = M if warm == 0 else Maker(fit, stretch=(1+slow)*(1+warm), **k); new = (h if warm == 0 else M.healthy())+M.change(P.defects[i])
            for key, y in (('healthy', h), ('new', new)): out[key][i, v] = (y.reshape(28, 5, T)/P.unit[None, :, None]).reshape(140, T).half().cpu()
            facts.append(dict(plate=P.ids[i], shift_mm=shift.tolist(), thickness=thick, slower=slow, warmer=float(warm))); g.check()
    save_torch(f, dict(label='ARTIFICIAL - NOT REALISTIC', kinds=name, **out, warmer=torch.tensor([q['warmer'] for q in facts]).reshape(n, 2), facts=json.dumps(facts), ids=P.ids)); print('made', split, name, round(time.time()-t), 's', flush=True)


def load(split, kinds, device='cuda'):
    name = stored(kinds)
    if not name: return None
    z = torch.load(STORE/f'{split}_imperfect_{name}.pt', weights_only=True, mmap=True); return dict(healthy=z['healthy'].to(device), new=z['new'].to(device), warmer=z['warmer'].to(device))


def glue_values(shape, gen, device='cuda'):
    """[..., 8 PZTs, 5 frequencies, 2]: logarithm of the strength, and delay in seconds."""
    return torch.randn(*shape, 8, len(KNOTS), 2, device=device, generator=gen)*torch.tensor([SIZE['glue_strength'], SIZE['glue_delay_us']*1e-6], device=device)


def glued(x, values, tx, rx):
    """x [R, T], values [R, 8, 5, 2]: every recording passes the glue of its sender and of its receiver."""
    r = torch.arange(len(x), device=x.device); v = values[r, tx]+values[r, rx]; f = torch.fft.rfftfreq(PAD, DT, device=x.device); q = ((f-KNOTS[0].item())/1e5).clamp(0, len(KNOTS)-1.001); i = q.long(); w = (q-i)[None, :, None]; c = v[:, i]*(1-w)+v[:, i+1]*w
    return torch.fft.irfft(torch.fft.rfft(x, PAD)*torch.polar(c[..., 0].exp(), -2*torch.pi*f*c[..., 1]), PAD)[:, :T]


def rounded(raw, base, room):
    """Both recordings with the same range setting: `room` x the largest healthy value."""
    n = 2**(SIZE['scope_bits']-1); step = base.abs().amax(1, keepdim=True)*room[:, None]/n; return tuple((y/step).round().clamp(-n, n-1)*step for y in (raw, base))


def fixed(P, i, kinds, signals=None, warmer=0):
    """All 280 recordings of one plate with these imperfections: same noise and sensor strengths as Plates.fixed, always the same numbers. warmer 1 = with a 0.5% speed change."""
    d = P.dev; g = torch.Generator(d).manual_seed(seed_of(SEED, 'recording', P.ids[i], 0)); w = WORLD; a = torch.randn(2, 8, 2, device=d, generator=g); level = w['noise_range'][0]+(w['noise_range'][1]-w['noise_range'][0])*torch.rand(1, device=d, generator=g); n = P.noise((280, 2), g)*w['noise']*level; o = torch.arange(280, device=d); r = o*0
    gain, drift = (1+a[0]*w['gain_sd'])[None].expand(280, -1, -1), (1+a[1]*w['drift_sd'])[None].expand(280, -1, -1); G = gain[r, P.tx, 0]*gain[r, P.rx, 1]; h = drift[r, P.tx, 0]*drift[r, P.rx, 1]
    if signals is None and warmer: raise ValueError('temperature needs stored signals')
    H, N = (P.H[P.und], (P.H+P.D[i].float())[P.und]) if signals is None else (signals[k][i, warmer][P.und].float() for k in ('healthy', 'new')); q = torch.Generator(d).manual_seed(seed_of(SEED, 'glue and scope', P.ids[i])); v = glue_values((1,), q, d).expand(280, -1, -1, -1); room = SIZE['scope_room'][0]+(SIZE['scope_room'][1]-SIZE['scope_room'][0])*torch.rand(280, device=d, generator=q)
    if 'glue' in kinds: H, N = glued(H, v, P.tx, P.rx), glued(N, v, P.tx, P.rx)
    raw, base = P.volts(G[:, None]*N+n[:, 0], o), P.volts((G*h)[:, None]*H+n[:, 1], o); return rounded(raw, base, room) if 'scope' in kinds else (raw, base)
