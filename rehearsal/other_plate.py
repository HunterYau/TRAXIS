"""What does the reconstruction AI do without a healthy scan, or with a healthy scan of ANOTHER plate? Finished models only, nothing is trained.  python -B -m rehearsal.other_plate

Another plate = its own PZTs, so its own strength, glue and position errors, and its own timing. Finished recordings can't show a really moved PZT: a time shift per PZT stands in (0.5 us is about
1.5 mm for A0 and 2.7 mm for S0). Another thickness or metal is NOT included; it would come on top. Sizes "as group C" are those of settings.json, "careful" is a quarter of them."""
import json

import numpy as np
import torch

from reconstruction_ai.large.bad import Check
from reconstruction_ai.large.core import Guard, RESULTS, load_settings, save_json, seed_of
from reconstruction_ai.large.examples import Effects
from reconstruction_ai.large.fit import load_model
from reconstruction_ai.large.prepare import LineUp, maps_of
from reconstruction_ai.large.score import Judge, order_of
from reconstruction_ai.large.store import Pool, Store

from .common import main

E = 'E:/TRAXIS Project Outputs/two-ai-rehearsal/large/'; MODELS = {'trained with groups A-E, 3000 steps': E+'stability/long_all.pt', 'rehearsal, about 25 minutes of training, without group C': E+'link-check/best_arrivals_new_format.pt'}
ERRORS = {'same plate': (), 'no healthy scan': None, 'other plate, only strength': ('gain',), 'other plate, only position': ('delay',), 'other plate, only glue': ('curve',), 'other plate, all': ('gain', 'delay', 'curve'), 'other plate, all, careful (a quarter)': ('gain', 'delay', 'curve')}; COUNTS = (10, 35)


def scans(fx, H, D, seed, clean=False):
    """New recording and one healthy recording per row of ERRORS, 280 recordings each. The normal always-on effects are in all of them. clean: without noise."""
    o = torch.arange(280, device='cuda'); on = torch.ones(1, dtype=torch.bool, device='cuda'); own = fx.draw(1, torch.Generator('cuda').manual_seed(seed_of('new plate', seed)), on); other = fx.draw(1, torch.Generator('cuda').manual_seed(seed_of('other plate', seed)), on); raw, base = None, {}
    for name, what in ERRORS.items():
        k = .25 if 'quarter' in name else 1.; mine = lambda x: dict(x, stretch=0*x['stretch'], speed_error=0*x['speed_error'], fade=0*x['fade'], gain=1+(x['gain']-1)*k, delay=x['delay']*k, curve=x['curve']*k, drift=1+0*x['drift'] if clean else x['drift'], level=0*x['level'] if clean else x['level']); a, b = mine(own), mine(other); go = lambda x: fx.record(H, D, o, 0*o, x, torch.Generator('cuda').manual_seed(seed_of('noise', seed)))
        if what is None: continue
        base[name] = go(a)[0], go({**a, **{q: b[q] for q in what}})[1]
    return base, own


def run():
    s = load_settings(**{'C.same_in_both_scans.scope_bits': 0}); out = dict(kind='ARTIFICIAL - NOT REALISTIC', about=__doc__.split('\n\n')[1], what_is_left=[], maps=[])
    with Guard(s, 'healthy scan of another plate') as g:
        for name, n in (('pilot', 10), ('made-up-nine-shapes', 30)):                              # how much of the healthy signal does not cancel, against the signal of the defect
            S = Store(E+'test-datasets/'+name); idx = [i for i, p in enumerate(S.plates) if len(p['options']) == 280][:n]; P = Pool(S, idx, n); fx = Effects(s, P.unit); L = LineUp(s['lining_up']); o = torch.arange(280, device='cuda'); R = {k: [] for k in ERRORS}
            for i in range(n):
                H, D = P.healthy(0*o+i, o), P.change(0*o+i, o); u = P.unit[fx.freq][:, None]; ratio = (P.group/P.phase)[i:i+1]
                for k, (raw, base) in scans(fx, H, D, f'{name} {i}', True)[0].items(): e, l = L.estimate(raw[None], base[None], fx.freq[None], torch.ones(1, 280, dtype=torch.bool, device='cuda'), ratio); (raw0, _), = [v for q, v in scans(fx, H, 0*D, f'{name} {i}', True)[0].items() if q == k]; left = (raw0-L(raw0, base, fx.freq, e.expand(280), l.expand(280), ratio[0][:, fx.freq]))/u; R[k].append((float(left.norm()/(raw0/u).norm()), float(left.norm()/((raw-raw0)/u).norm())))
                g.check()
            for k, v in R.items():
                if v: a, b = np.median(v, 0); out['what_is_left'].append(dict(plates=S.info['label'], healthy_scan=k, share_of_healthy_signal=a, times_the_defect_signal=b)); print(name, f'{k:40s} left {a:.3f} of the healthy signal = {b:.2f} x the defect signal', flush=True)
        fxs = Effects(s, P.unit); check = Check(s['bad_readings'], P.usual_rms)
        for title, path in MODELS.items():
            net, prep, z = load_model(path, s); rows = {}
            for i in range(n+20):
                sick = i < n; j = i if sick else 0; o = torch.arange(280, device='cuda'); H, D = P.healthy(0*o+j, o), P.change(0*o+j, o)*sick; J = Judge(P.defects[j] if sick else []); order = order_of(P.ids[j] if sick else f'healthy {i}', 'all', np.ones(280, bool)); got = scans(fxs, H, D, f'maps {i}')[0]
                for k in ERRORS:
                    raw, base = got[k] if k in got else (got['same plate'][0], None); ok = check(raw, base, o) == 0; m = maps_of([net], prep, raw, base, P.group[j], P.phase[j], [order[:c] for c in COUNTS], ok)
                    for h, c in enumerate(COUNTS): rows.setdefault((k, c, sick), []).append((J(m, h), int((~ok).sum())))
                g.check()
            for k in ERRORS:
                for c in COUNTS:
                    a, b = rows[k, c, True], rows[k, c, False]; r = dict(model=title, healthy_scan=k, recordings=c, defects_found=float(np.mean([f for v, _ in a for f in v['found']])), map_score=float(np.mean([v['score'] for v, _ in a])), false_defects_per_damaged_plate=float(np.mean([v['facts'][2] for v, _ in a])), healthy_scans_with_a_false_defect=float(np.mean([v['facts'][2] > 0 for v, _ in b])), recordings_skipped_by_the_check=float(np.mean([w for _, w in a+b]))/280, damaged_plates=len(a), healthy_scans=len(b)); out['maps'].append(r); print(title[:12], f'{k:40s}', c, ' '.join(f'{r[q]:.2f}' for q in ('defects_found', 'map_score', 'false_defects_per_damaged_plate', 'healthy_scans_with_a_false_defect', 'recordings_skipped_by_the_check')), flush=True)
            del net; torch.cuda.empty_cache()
    save_json(RESULTS/'healthy_scan_of_another_plate.json', out)


if __name__ == '__main__': main(run)
