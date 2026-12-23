"""Why are the targets rarely met? Validation plates only. The targets themselves are never changed.

  python -B -m adaptive_ai.targets

Parts of the chain are replaced by ideal ones, one at a time (this cheats on purpose and is only a diagnosis):
* the reconstructor: normal; with every plate's true layout added to its list; or a "best fit" that starts at the truth, knows
  how many defects there are, and moves them freely until the signals match best (no fixed list at all);
* the signals: normal; without random noise; without plate differences (sensor gains, strength); without both;
* the number of measurements: 5 to all 280, in one random order per plate (reverses only after the first 140)."""
from dataclasses import replace
import itertools
import json

import numpy as np
import torch

from .engine import run
from .guard import Guard
from .score import Truth, find_defects, match, strict
from .setup import HERE, build_options, load_config, seed_of
from .world import Bank, coverage, make_split, recordings, response

COUNTS = [5, 12, 20, 30, 50, 140, 280]
CHECKS = ('all found, no false alarm', 'location', 'diameter', 'depth')
SIGNALS = {'normal signals': (True, True), 'no random noise': (False, True), 'no plate differences': (True, False), 'neither': (False, False)}


def plain(cfg, opt, p, noise=True, differences=True):
    """The same plate with random noise and/or plate differences switched off."""
    if not differences: p = replace(p, strength=1., gain_tx=np.ones_like(p.gain_tx), gain_rx=np.ones_like(p.gain_rx), clean=response(cfg, p.defects, opt).sum(1).numpy()[opt.und])
    return p if noise else replace(p, noise=0.)


def world_of(cfg, opt, plates, name): return [plain(cfg, opt, p, *SIGNALS[name]) for p in plates]


def order_of(opt, plate):
    """A random order; the reverse direction of a finished pair and frequency only comes after everything else."""
    first, second, seen = [], [], set()
    for o in np.random.default_rng(seed_of('targets', plate.id)).permutation(opt.n).tolist(): (second if opt.reverse[o] in seen else first).append(o); seen.add(o)
    return np.array(first+second)


def checks(cfg, prob, loss, depth, truth):
    """Which targets one map meets. If a defect is missed, the other targets fail too; false alarms only fail the first one."""
    found = find_defects(cfg, prob, depth); pairs = match(cfg, found, truth); n = len(truth.defects); t = cfg['targets']; every = len(pairs) == n; e = np.array([[np.hypot(found[i]['x']-truth.defects[j][0], found[i]['y']-truth.defects[j][1]) <= t['location_mm'], abs(found[i]['diameter']-truth.defects[j][2]) <= max(t['diameter_fraction']*truth.defects[j][2], t['diameter_mm']), abs(found[i]['depth']-truth.defects[j][3]) <= t['depth_mm']] for i, j in pairs]).reshape(-1, 3)
    return dict(zip(CHECKS, [every and len(found) == n, *(bool(every and v) for v in e.all(0))]))


def picture(cfg, defects):
    """The exact maps of a layout: probability, loss, depth."""
    d = np.asarray(defects, float); c = coverage(d, cfg['map_size']).numpy(); p = c.sum(0).clip(0, 1); q = (c*d[:, 3, None, None]).sum(0); return p, q, np.where(p > 0, q/np.maximum(p, 1e-6), 0)


def best_fit(cfg, opt, start, y, options, steps=80):
    """Least-squares fit of freely moving defects (Levenberg-Marquardt). start [B, k, 4]; y [B, 280, 6]; options [B, m]."""
    dev = y.device; b, k, _ = start.shape; unit = torch.tensor([10., 10., 5., .3], device=dev); und = torch.as_tensor(opt.und, device=dev)[options]; row = torch.arange(b, device=dev)[:, None]; c = cfg['defects']; lo = torch.tensor([0., 0., c['diameter_mm'][0], c['depth_mm'][0]], device=dev); hi = torch.tensor([500., 500., c['diameter_mm'][1], c['depth_mm'][1]], device=dev)
    sd = torch.tensor(cfg['world']['noise'], dtype=torch.float32, device=dev)[torch.as_tensor(opt.freq, device=dev)[options]][..., None]; Y = y[row, options]/sd
    signal = lambda x: response(cfg, x.reshape(-1, 4), opt)                                                              # [140, B*k, 6]
    pick = lambda r: r.reshape(r.shape[0], b, k, 6)[und, row]/sd[..., None, :]                                          # [B, m, k, 6]
    def residual(x): return pick(signal(x)).sum(2)-Y
    x = start.clamp(lo, hi); r = residual(x); cost = r.square().sum((1, 2)); damp = torch.full((b,), 1e-2, device=dev)
    for _ in range(steps):
        cols = [pick(signal(x+h)-signal(x-h))/.02 for h in .01*torch.diag(unit)]             # small central differences
        J = torch.stack(cols, -1).permute(0, 1, 3, 2, 4).reshape(b, -1, 4*k).double(); A = J.transpose(1, 2) @ J; g = J.transpose(1, 2) @ r.reshape(b, -1, 1).double(); D = torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2)+1e-6)
        step = torch.linalg.solve(A+damp[:, None, None]*D, g)[..., 0].float().reshape(b, k, 4)*unit; new = (x-step).clamp(lo, hi); rn = residual(new); cn = rn.square().sum((1, 2)); good = cn < cost
        x = torch.where(good[:, None, None], new, x); r = torch.where(good[:, None, None], rn, r); cost = torch.where(good, cn, cost); damp = torch.where(good, damp/3, damp*4).clamp(1e-9, 1e9)
    return x


def in_list(cfg, bank, plates):
    """For each plate: how many atoms, and how many whole layouts, are within all targets of the truth by themselves."""
    t = cfg['targets']; at = bank.atoms[:-1]; ends = np.cumsum(bank.kinds); out = []
    for p in plates:
        d = torch.tensor(p.defects, dtype=torch.float32, device=bank.device); k = len(d); near = ((at[:, None, :2]-d[None, :, :2]).norm(dim=2) <= t['location_mm']) & ((at[:, None, 2]-d[None, :, 2]).abs() <= (t['diameter_fraction']*d[:, 2]).clamp_min(t['diameter_mm'])) & ((at[:, None, 3]-d[None, :, 3]).abs() <= t['depth_mm']); idx = bank.idx[int(ends[k-1]):int(ends[k])].long(); hit = torch.zeros(len(idx), dtype=torch.bool, device=bank.device)
        for perm in itertools.permutations(range(k)): hit |= torch.stack([near[idx[:, i], j] for i, j in enumerate(perm)]).all(0)
        out.append(dict(plate=p.id, defects=k, atoms_per_defect=near.sum(0).tolist(), layouts=int(hit.sum())))
    return out


class Order:
    needs_maps = False

    def __init__(self, order): self.o = order

    def __call__(self, v): return self.o[:, v.count]


def main():
    cfg = load_config(); opt = build_options(cfg); plates = [p for s in ('validation', 'validation_b') for p in make_split(cfg, opt, s) if len(p.defects)]; kinds = np.array([len(p.defects) for p in plates]); truths = {p.id: Truth(cfg, p.defects) for p in plates}; path = HERE/'results/targets.json'; out = json.loads(path.read_text()) if path.exists() else {}; save = lambda: path.write_text(json.dumps(out, indent=1))
    rows = lambda c: {k: [round(float(np.mean([all(x.values()) if k == 'all targets' else x[k] for x in col])), 3) for col in c] for k in ('all targets', *CHECKS)}
    def report(name, table): out[name] = dict(counts=COUNTS, damaged=rows(table), **{f'{k} defects': rows([[x for x, n in zip(col, kinds) if n == k] for col in table])['all targets'] for k in (1, 2, 3)}); save(); print(name, out[name]['damaged']['all targets'], flush=True)
    out['true maps meet the targets'] = float(np.mean([all(checks(cfg, *picture(cfg, p.defects), truths[p.id]).values()) for p in plates])); save()
    with Guard(cfg, 'targets') as g:
        orders = np.stack([order_of(opt, p) for p in plates])
        for name in SIGNALS:                                                      # no fixed list at all
            key = f'best fit, {name}'
            if key in out: continue
            W = world_of(cfg, opt, plates, name); table = [[None]*len(plates) for _ in COUNTS]
            for k in (1, 2, 3):
                ix = np.flatnonzero(kinds == k); y = torch.tensor(np.stack([recordings(cfg, opt, W[i], 'val-0') for i in ix]), device='cuda'); d = torch.tensor(np.stack([plates[i].defects for i in ix]), dtype=torch.float32, device='cuda')
                for c, m in enumerate(COUNTS):
                    f = best_fit(cfg, opt, d, y, torch.tensor(orders[ix][:, :m], device='cuda')).cpu().numpy(); g.check()
                    for i, e in zip(ix, f): table[c][i] = checks(cfg, *picture(cfg, e), truths[plates[i].id])
            report(key, table)
        for label, extra in (('normal list', []), ('true layouts added to the list', [p.defects for p in plates])):
            if all(f'{label}, {n}' in out for n in SIGNALS): continue
            bank = Bank(cfg, 'cuda', opt, extra)
            if not extra and 'list' not in out: out['list'] = in_list(cfg, bank, plates); save()
            for name in SIGNALS:
                if f'{label}, {name}' in out: continue
                W = world_of(cfg, opt, plates, name); table = [[None]*len(plates) for _ in COUNTS]
                for j in range(0, len(plates), 15):
                    q = W[j:j+15]
                    def hook(s):
                        if s.count in COUNTS:
                            m = {a: b.float().cpu().numpy() for a, b in s.maps().items()}
                            for i, p in enumerate(q): table[COUNTS.index(s.count)][j+i] = checks(cfg, m['probability'][i], m['loss'][i], m['depth'][i], truths[p.id])
                    run(cfg, bank, q, [truths[p.id] for p in q], ['val-0']*len(q), Order(orders[j:j+15]), 280, [], guard=g, hook=hook)
                report(f'{label}, {name}', table)
            del bank; torch.cuda.empty_cache()


if __name__ == '__main__':
    from .guard import Stop
    try: main()
    except Stop as e: print('STOPPED:', e, '- finished parts are saved; run the same command again'); raise SystemExit(75)
