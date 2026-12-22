"""Speed and memory of each step, before choosing experiment sizes."""
import json
import time

import numpy as np
import torch

from .guard import Guard
from .engine import Scans, score_maps
from .options import OptionTester
from .rule import Geometry, rule_score
from .score import SmoothTruth, Truth
from .setup import HERE, build_options, load_config
from .world import Bank, make_split, option_recordings, recordings


def main():
    cfg = load_config(); opt = build_options(cfg); out = {}
    with Guard(cfg, 'profile') as g:
        def timed(name, fn, n=5):
            fn(); torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(n): fn(); g.check()
            torch.cuda.synchronize(); out[name] = round((time.perf_counter()-t)/n*1000, 2); print(f'{name}: {out[name]} ms', flush=True)
        t = time.perf_counter(); bank = Bank(cfg, 'cuda', opt); torch.cuda.synchronize(); out['build_list_s'] = round(time.perf_counter()-t, 1); g.check(force=True)
        out['layouts'] = bank.count; out['list_vram_mib'] = round(torch.cuda.memory_allocated()/2**20); print(out, flush=True)
        plates = make_split(cfg, opt, 'calibration')[:16]; s = Scans(bank, plates, np.stack([recordings(cfg, opt, p, 0) for p in plates])); truths = [Truth(cfg, p.defects) for p in plates]
        rng = np.random.default_rng(0); perm = np.stack([rng.permutation(280) for _ in plates])
        for k in range(8): s.acquire(perm[:, k])
        lw = s.logw[5].clone(); timed('update_one_scan', lambda: bank.update(lw, 7, s._hidden[5, 7]), 50); timed('maps_16_scans', lambda: bank.maps(s.logw), 10)
        m = bank.maps(s.logw); timed('strict_score_16_scans_cpu', lambda: score_maps(cfg, m, truths), 3)
        geo = Geometry(cfg, opt, 'cuda'); u = torch.nn.functional.avg_pool2d((m['variance'].sqrt()+m['probability']*(1-m['probability']))[:, None], 2)[:, 0]; timed('rule_16_scans', lambda: rule_score(geo, u, s.acquired), 10)
        p = plates[8]; st = SmoothTruth(cfg, p.defects, 'cuda'); timed('atom_sums_once_per_plate', lambda: st.sums_of_atoms(bank)); a = st.sums_of_atoms(bank); y = torch.tensor(option_recordings(cfg, opt, p, 2, 0), device='cuda')
        full = OptionTester(bank, 10**9)
        for M in (4096, 16384, 65536):
            T = OptionTester(bank, M); timed(f'test_all_options_{M}_layouts', lambda: T.improvements(s.logw[8], a, st, y)); some = rng.permutation(280)[:20]
            f, _ = T.improvements(s.logw[8], a, st, y); r, _ = full.slow(s.logw[8], st, y[:1], some); f0 = f[0, some]; r = r[0]
            out[f'error_{M}'] = dict(largest=round(float((f0-r).abs().max()), 5), spread_of_true=round(float(r.std()), 5), correlation=round(float(torch.corrcoef(torch.stack([f0, r]))[0, 1]), 5)); print(out[f'error_{M}'], flush=True)
        g.check(force=True); out.update(peak_rss_mib=round(g.peak_rss), peak_vram_allocated_mib=round(g.peak_vram), peak_vram_with_context_mib=round(g.peak_reserved), gpu_seconds=round(g.elapsed(), 1))
    (HERE/'results/profile.json').write_text(json.dumps(out, indent=1)); print(out)


if __name__ == '__main__': main()
