"""Time per step with the real settings: batch, A, B."""
from . import safe
import time, numpy as np, torch
from dataclasses import asdict
from .train import *
from .model import ConfigB


def main():
    with guard('speed') as g:
        S = Store(PLATES); a = S.part('reconstruction_training'); s, A = settings_for(12000, 0); t = time.time(); P = Pool(S, a, 2000, seed=0); print('plates loaded', round(time.time()-t), 's', flush=True); t = time.time(); scale = fit_scale(P, s); prep = Prepare(scale, s, True); fit_left(P, s, prep); print('scales', round(time.time()-t), 's'); B = Batches(P, prep, s); rng = np.random.default_rng(1); gen = torch.Generator('cuda').manual_seed(1)
        nets = dict(A=build(A).cuda(), B1=build(asdict(ConfigB())).cuda(), B2=build(asdict(ConfigB(frequencies=True))).cuda()); O = {k: optimizer_for(n, s)[0] for k, n in nets.items()}; T = dict(batch=0., **{k: 0. for k in nets}); print({k: weights(n) for k, n in nets.items()}, flush=True)
        for i in range(130):
            if i == 10: T = dict.fromkeys(T, 0.); begin = time.time()
            torch.cuda.synchronize(); t = time.time(); obs, maps = B(rng, gen, .5); torch.cuda.synchronize(); T['batch'] += time.time()-t
            for k, n in nets.items(): t = time.time(); L = loss_of(n, obs, maps)[0]; O[k].zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(n.parameters(), 1.); O[k].step(); torch.cuda.synchronize(); T[k] += time.time()-t
            if i % 10 == 0: g.check()
        print({k: round(v/120, 4) for k, v in T.items()}, 'GPU memory GB', round(torch.cuda.max_memory_allocated()/2**30, 1), flush=True)
        t = time.time(); V = Pool(S, plates(S), 48); print(curve_point({k: nets[k] for k in ('A', 'B1')}, prep, V, s, g, load_settings(safe.COPIES/'settings.json')['differences']), round(time.time()-t, 1), 's for a curve point of two')


if __name__ == '__main__': main()
