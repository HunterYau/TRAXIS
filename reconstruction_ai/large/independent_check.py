"""Independent check of the correction (unequal.py) with directly simulated signals: a 3.205 mm plate, and tilted PZTs. For testing only, never for training or for choosing settings (user, 2026-12-29).

  python -B -u -m reconstruction_ai.large.independent_check                              (graphics card, a minute, never beside a training)
  CUDA_VISIBLE_DEVICES= python -B -u -m reconstruction_ai.large.independent_check cpu N   (processor only, slow, beside a training: case N, without noise)

~/independent_check: sender P1 to all 7 receivers at 5 frequencies = 35 recordings per scan, no noise, no holes. The other plate is always the directly simulated 3.175 mm plate with even glue.
The same steps as the finished AI with crosstalk removal (preparation 3). The program is not told the thickness; "told" is only shown to compare. It estimates with noise (2% of the usual signal, as in training) or without, and is judged on the signals without noise.
Left = size of (corrected healthy signal - signal of the tested plate) / size of (healthy signal - signal of the tested plate): 0% = perfect, 100% = nothing gained. 0-400 us."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .core import DT, FREQ, KHZ, T, now, save_json
from .crosstalk import with_crosstalk_removed
from .fit import load_model
from .prepare import Prepare
from .store import LONG, WHERE, resample, wave_speeds
from .tune_plan import Tune

HOME = Path.home()/'independent_check'; TIMES = 10


def read(name):
    with np.load(HOME/f'{name}_signals.npz', allow_pickle=False) as z:
        y, t, r, hz = z['y'], z['t'], z['receiver'], z['burst_hz']; assert str(z['transmitter']) == 'P1' and 'never training' in str(z['meta']) and list(hz) == [k*1e3 for k in KHZ]
        o = np.array([WHERE[0, int(j[1:])-1, k] for j in r for k in KHZ]); return o, resample(y.reshape(-1, y.shape[2]), t, LONG)[:, :T]


def main(d='cuda', only=None):
    torch.set_num_threads(4); p = Tune(); s = with_crosstalk_removed(p.settings_of(p.finished)); _, _, z = load_model(p.finished, s, d); prep = Prepare(json.loads(z['scale']), s, z['model_config']['arrival_mixed'], d)
    f32 = lambda v: torch.tensor(v, dtype=torch.float32, device=d); o, thin = read('healthy_3175'); signals = {k: read(k) for k in ('healthy_3205', 'tilted_glue')}; assert all((v[0] == o).all() for v in signals.values())
    opt = torch.tensor(o, device=d); H = f32(thin); g, ph = (f32(wave_speeds()[k])[None] for k in ('group', 'phase')); m = torch.ones(1, 35, dtype=torch.bool, device=d); freq = FREQ[o]; window = torch.arange(T, device=d)*DT < 400e-6; at = torch.tensor(freq, device=d); usual = torch.stack([H[at == k].square().mean().sqrt() for k in range(5)])[at][:, None]; clean = lambda y: prep.clean(y, opt); out = {}
    size = lambda v: (v*window).norm(dim=1).double().cpu().numpy(); every = lambda v: float(np.sqrt((v**2).sum()))
    cases = (('plate 0.03 mm thicker', .03, f32(signals['healthy_3205'][1]), H), ('plate 0.03 mm thinner than its healthy plate', -.03, H, f32(signals['healthy_3205'][1])), ('tilted PZTs', 0., f32(signals['tilted_glue'][1]), H))
    for name, true, a, b in cases if only is None else cases[only:only+1]:
        R, B = clean(a), clean(b); change = size(R-B); out[name] = {}
        for way, noisy, told in (('alone, no noise', 0, None), ('alone, noise', 1, None), ('told, no noise', 0, true)):
            if noisy and only is not None: continue
            rows = []
            for k in range(TIMES if noisy else 1):
                gen = torch.Generator(d).manual_seed(k); r, h = (clean(v+noisy*.02*usual*torch.randn(35, T, generator=gen, device=d)) for v in (a, b)); more = {} if told is None else dict(thickness=(told, .001)); line = prep.other.estimate(r[None], h[None], opt[None], m, g, ph, **more); left = size(prep.other(R, B, opt, 0*opt, line, g, ph)-R); rows.append((left, float(line['thickness'][0]), float(line['direction'][0])))
            L = np.array([q[0] for q in rows]); share = L/change; out[name][way] = dict(times=len(rows), left_all_together=float(np.mean([every(v)/every(change) for v in L])), left_median=float(np.median(share)), left_worst=float(share.max()), left_per_khz={str(KHZ[k]): float(np.mean([every(v[freq == k])/every(change[freq == k]) for v in L])) for k in range(5)},
                left_per_receiver={f'P{j+1}': float(np.mean([every(v[w])/every(change[w]) for v in L])) for j in range(1, 8) for w in [np.array([q in {int(WHERE[0, j, k]) for k in KHZ} for q in o])]}, thickness_mm=[float(np.mean([q[1] for q in rows])), float(np.std([q[1] for q in rows]))], thickness_true=true, direction=float(np.mean([q[2] for q in rows])), made_worse=int((share > 1).sum()))
        out[name]['change_against_the_signal'] = every(change)/every(size(B)); out[name]['change_per_khz'] = {str(KHZ[k]): every(change[freq == k])/every(size(B)[freq == k]) for k in range(5)}
    save_json(p.logs/f"independent/{'result' if only is None else f'processor_{only}'}.json", dict(files=str(HOME), recordings=35, table=out, made=now())); return out


if __name__ == '__main__':
    if sys.argv[1:2] == ['cpu']: got = main('cpu', int(sys.argv[2]))
    else:
        with Tune().work('independent check'): got = main()
    for n, q in got.items():
        print(f"\n{n}: change {q['change_against_the_signal']:.1%} of the signal; per kHz "+', '.join(f'{k}: {v:.1%}' for k, v in q['change_per_khz'].items()))
        for w, v in q.items():
            if isinstance(v, dict) and 'left_median' in v: print(f"  {w:16s} left {v['left_all_together']:.1%} together, median {v['left_median']:.1%}, worst {v['left_worst']:.1%}, worse than before {v['made_worse']}; thickness {v['thickness_mm'][0]:+.4f} (sd {v['thickness_mm'][1]:.4f}) true {v['thickness_true']:+.3f}, direction {v['direction']:+.4f}\n      per kHz "+', '.join(f'{k}: {x:.1%}' for k, x in v['left_per_khz'].items())+' | '+', '.join(f'{k}: {x:.1%}' for k, x in v['left_per_receiver'].items()))
