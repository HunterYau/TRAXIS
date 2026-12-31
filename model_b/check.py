"""Is the DAS picture for the graphics card the same as in das.py? And the number of weights. Scans of adaptive training plates."""
from . import safe
import json, time
import numpy as np, torch
from reconstruction_ai.large import das
from reconstruction_ai.large.examples import Effects, fixed_scan
from reconstruction_ai.large.fit import load_model
from reconstruction_ai.large.retrain import condition
from reconstruction_ai.large.store import Pool, Store
from .das_picture import DasPicture, STRENGTH, CONTRAST
from .model import build, ConfigB, weights
from dataclasses import asdict


def main():
    from .train import guard, PLATES
    with guard('check of the DAS picture') as g:
        net, prep, z = load_model(safe.COPIES/'reconstruction_tuned.pt'); S = Store(PLATES); n = S.part('adaptive_training')[::40][:12]; P = Pool(S, n, 12); s = z['settings']; R = json.loads((safe.COPIES/'settings.json').read_text())['differences']; T = das.Das(safe.COPIES/'das_tables.npz'); D = DasPicture(safe.COPIES/'das_tables.npz', True).cuda(); fx = Effects(s, P.unit); fx.varied = condition('all medium', R); worst = [0., 0.]; got = []
        for i in range(len(P)):
            raw, base, have, x, rng, _ = fixed_scan(P, i, fx, 'real life', 0); ga, ph = fx.assumed(prep, P.group[i:i+1], P.phase[i:i+1], x, None); o = torch.tensor(rng.permutation(have.nonzero()[:, 0].cpu().numpy())[:(3, 10, 35, 70)[i % 4]].copy(), device='cuda')[None]; obs, _ = prep(raw[o], base[o], o, torch.ones_like(o, dtype=torch.bool), ga, ph); got.append(obs)
            l, t = das.curves(obs); rec = o[0].cpu().numpy(); q = das.rise(l, t, rec, T.c, T.tables['usual']); I = das.picture(q, das.weights(rec, T.c), rec, T.c, T.tables['flat']); J = das.standard(I)+das.standard(das.fit(l, t, rec, T.tables)); out = D(obs)[0].cpu().numpy(); worst = [max(worst[0], np.abs(out[1]*STRENGTH-I).max()/np.abs(I).max()), max(worst[1], np.abs(out[0]*CONTRAST-J.clip(-20, 20)).max())]
        print('largest difference to das.py: strength', worst[0], '(share of the largest value), combined picture', worst[1], 'usual deviations', flush=True)
        m = max(v['signals'].shape[1] for v in got); pad = lambda v: torch.nn.functional.pad(v, (0,)*(2*(v.dim()-2))+(0, m-v.shape[1])) if v.dim() > 1 else v; many = {k: torch.cat([pad(v[k]) for v in got]) for k in got[0]}; one = torch.cat([D(v) for v in got]); print('whole batch against one by one:', float((D(many)-one).abs().max()), flush=True); assert worst[0] < 1e-3 and worst[1] < .02
        A = build(z['model_config']); print('weights A', weights(A), flush=True)
        for f in (False, True): b = build(asdict(ConfigB(frequencies=f))).cuda(); print('weights B', f, weights(b), {k: weights(m) for k, m in b.named_children() if weights(m)}, {k: tuple(v.shape) for k, v in b(many).items()}['footprint'], flush=True)


if __name__ == '__main__': main()
