"""The adaptive AI on the maps of the new reconstruction AI. Network, rule, inputs, loss and score come unchanged from adaptive_ai.

  prepare   tunes the simple uncertainty rule and chooses the fixed list, both on about 100 balanced adaptive TRAINING plates; the checking plates are not opened
  speed     times a small part of labels and single steps of train and compare, on adaptive training plates only (for the GPU-hour plan)
  labels    how much would every possible next measurement improve the map? (adaptive training plates; continues after a stop)
  train     trains the selector, picks the best strength of its correction on the checking plates
  compare   random, fixed list, rule and adaptive AI on the same plates, recordings and noise

Conditions (settings: adaptive.conditions, adaptive.real_life_share): prepare, choosing the best version in train, and the main result of compare use full real-life effects; label scans get them with a
chance of 60%, like the training examples of the reconstruction AI. Until 2026-12-28 everything ran with "normal" conditions by an unnoticed default, so now every Bench must be told.

It only accepts plates that the reconstruction AI never saw, by name and by defect places.

Speed: for one map with one more recording, the past recordings stay as they are. So every recording is read once, its share of the maps is kept, and thousands of
"what if" maps are joined from these shares. They keep the lining up of the recordings that were already taken. Only while there are few recordings (settings: line_up_again_until)
a new one also changes the lining up noticeably, so there every map is calculated completely. With a healthy scan of another plate this is always done: every recording also
changes the estimated strength and delay of the PZTs (kept numbers predicted the real gains badly: correlation 0.36 to 0.82)."""
import copy
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from adaptive_ai import selector as Sel
from adaptive_ai.adapter import check_unseen
from adaptive_ai.compare import interval
from adaptive_ai.engine import SelectorView
from adaptive_ai.methods import FixedList, Random, Rule
from adaptive_ai.options import subset_for_real_models
from adaptive_ai.rule import Geometry
from adaptive_ai.score import SmoothTruth
from adaptive_ai.setup import symmetries
from adaptive_ai.train import TRAIN as NETWORK_TRAINING, loss_fn

from .bad import Check, REASONS
from . import benchmarks
from .core import CFG, FREQ, OPT, RESULTS, THICK, digest, now, read_json, save_json, save_torch, seed_of
from .examples import Effects, fixed_scan, position_checks
from .fit import load_model
from .prepare import KEYS, draw_maps
from .score import MODES, Judge, holes, is_new, senders_for
from .store import Pool, Store, same_places, sha


# ---------------------------------------------------------------- the link to the reconstruction AI
class Drawn(nn.Module):
    """Stands in for the model inside the main prediction code and draws maps from kept shares."""

    def __init__(self, model, tokens, total, weight): super().__init__(); self.parts = [model, tokens, total, weight]

    def forward(self, obs): m, t, a, w = self.parts; return m.draw(t, obs['observed'], m.arrivals.finish(a, w), None, obs['thickness_mm'].reshape(-1, 1, 1, 1))


class Link:
    def __init__(self, paths, settings=None):
        got = [load_model(p, settings) for p in paths]; self.models = [g[0] for g in got]; self.prep = got[0][1]; self.settings = settings or got[0][2]['settings']; self.start = {k: v.to(self.prep.d) for k, v in got[0][2]['start'].items()}; self.provenance = [g[2]['provenance'] for g in got]; self.stamp = digest([sha(p) for p in paths]); self.d = self.prep.d; self.level = torch.ones(5, device=self.d)
        if any(g[2]['scale'] != got[0][2]['scale'] for g in got): raise ValueError('the models use different signal scales')
        if any(not m.config.arrival_lookup or m.config.physics_mode != 'none' for m in self.models): raise ValueError('the adaptive AI needs models with the arrival lookup and without physics maps')

    @torch.no_grad()
    def shares(self, obs):
        """obs with one scan [1, R, ...] -> per model: tokens [R, E], sums [R, hidden, cells], weights [R, 1, cells]."""
        out = []; c = obs['context'][0]
        for m in self.models: first, t = m.read_recordings(obs['signals'], obs['context']); p = [(v, w) for _, v, w in m.arrivals.shares(first, t[0], obs['echo_samples'][0], c)]; out.append((t[0], torch.cat([v for v, _ in p]), torch.cat([w for _, w in p])))
        return out

    @torch.no_grad()
    def one_more(self, shares, past, batch=64):
        """Maps for the first `past` recordings plus each single one of the others: [others, S, S]."""
        n = len(shares[0][0])-past; out = []
        for j in range(0, n, batch):
            i = torch.arange(j, min(j+batch, n), device=self.d)+past; b = len(i); D = [Drawn(m, torch.cat([t[:past].expand(b, -1, -1), t[i][:, None]], 1), v[:past].sum(0)+v[i], w[:past].sum(0)+w[i]) for m, (t, v, w) in zip(self.models, shares)]; out.append(draw_maps(D, dict(observed=torch.ones(b, past+1, dtype=torch.bool, device=self.d), thickness_mm=torch.full((b,), THICK, device=self.d))))
        return {k: torch.cat([o[k] for o in out]) for k in KEYS}


class Bench:
    """Recordings of some plates (one noise version). healthy False: these scans have no healthy recordings. places: PZT positions measured by hand on the new and the healthy plate, each
    [plates, 8, 2] mm or None. case: the conditions, one for all plates or one per plate; there is no default on purpose. draw: one for all plates or one per plate.
    differences: real-world differences between the two plates, as in score.judge: 'settings', None, or a function (1, generator, (plate, draw)) -> values."""

    def __init__(self, link, pool, plates, *, case, draw=0, healthy=True, places=None, differences='settings'):
        self.places = places; plates = list(plates); self.cases = [case]*len(plates) if isinstance(case, str) else list(case)
        if len(self.cases) != len(plates): raise ValueError('one condition per plate is needed')
        draws = draw if isinstance(draw, list) else [draw]*len(plates)
        if len(draws) != len(plates): raise ValueError('one draw per plate is needed')
        fx = Effects(link.settings, pool.unit); fx.varied = fx.varied if differences == 'settings' else differences; check = Check(link.settings['bad_readings'], pool.usual_rms); healthy = healthy and link.prep.mode != 'none'; self.link = link; self.healthy = healthy; self.ids = [pool.ids[i] for i in plates]; self.defects = [pool.defects[i] for i in plates]; R = []
        for i, case, draw in zip(plates, self.cases, draws): raw, base, have, x, *_ = fixed_scan(pool, i, fx, case, draw); g, ph = fx.assumed(link.prep, pool.group[i:i+1], pool.phase[i:i+1], x, None if healthy else torch.zeros(1, dtype=torch.bool, device=pool.d)); R.append((raw, base, have, g[0], ph[0], check(raw, base if healthy else None, torch.arange(280, device=pool.d))))
        self.raw, self.base, self.have, self.group, self.phase, self.reason = (torch.stack(v) for v in zip(*R))


class Scans:
    """Running scans. A policy sees only a SelectorView made from recordings that were taken. Broken recordings are reported, count as taken, and are not used."""

    def __init__(self, bench, at, allowed=None):
        self.t = bench; self.at = torch.tensor(list(at), device=bench.link.d); b = len(self.at); d = bench.link.d; self.allowed = bench.have[self.at] if allowed is None else bench.have[self.at] & torch.as_tensor(np.asarray(allowed), device=d); self.acquired = torch.zeros(b, 280, dtype=torch.bool, device=d); self.history = [[] for _ in at]; self.good = [[] for _ in at]; self.warnings = [[] for _ in at]; self.count = 0; self._maps = None
        there = torch.stack([(self.allowed & ((torch.tensor(OPT.tx, device=d) == k) | (torch.tensor(OPT.rx, device=d) == k))).any(1) for k in range(8)], 1); self.missing = ~there

    def inputs(self, rows, sets, given=None):
        """Model inputs of some scans with these sets of recordings."""
        t, k = self.t, self.t.link; m = max(1, max(map(len, sets))); o = torch.tensor([list(s)+[0]*(m-len(s)) for s in sets], device=k.d); mask = torch.arange(m, device=k.d)[None] < torch.tensor([len(s) for s in sets], device=k.d)[:, None]; at = self.at[rows]; b = len(rows)
        return o, mask, k.prep(t.raw[at[:, None], o], t.base[at[:, None], o], o, mask, t.group[at], t.phase[at], torch.full((b,), t.healthy, device=k.d), given=given, places=None if t.places is None else [None if p is None else p.to(k.d)[at] for p in t.places])

    def numbers(self, i): return {k: v[i:i+1] for k, v in self.line.items()}          # lining-up numbers of scan i

    def maps(self):
        """Maps from the good recordings so far, and the strength of the change in each of them."""
        if self._maps is None:
            k = self.t.link; b = len(self.at); d = k.d; M = {q: v.expand(b, -1, -1).clone() for q, v in k.start.items()}; self.seen = torch.zeros(b, 280, 6, device=d); self.line = {}; use = [i for i in range(b) if self.good[i]]; room = max(1, 1200//max(1, max((len(self.good[i]) for i in use), default=1)))
            for j in range(0, len(use), room):
                q = torch.tensor(use[j:j+room], device=d); sets = [self.good[i] for i in q.tolist()]; o, mask, (obs, line) = self.inputs(q, sets); left = k.prep.left_over(line, mask).tolist()
                for n, v in line.items():
                    if n != 'left': self.line.setdefault(n, torch.zeros(b, *v.shape[1:], device=d))[q] = v
                for i, v, s in zip(q.tolist(), left, sets):
                    if k.prep.too_much(v, len(s)): self.warnings[i].append(f'after {len(s)} recordings: {v:.0%} of the signal is left after subtracting; the healthy scan does not fit, don\'t trust the map')
                z = obs['signals'][:, :, 1].square().mean(2).sqrt() if self.t.healthy else k.level[k.prep.freq[o]]; r, c = mask.nonzero(as_tuple=True); self.seen[q[r], o[r, c], 0] = z[r, c]; p = draw_maps(k.models, obs)
                for n in KEYS: M[n][q] = p[n]
            self._maps = M
        return self._maps

    def view(self, with_maps=True): m = self.maps(); return SelectorView(m if with_maps else None, self.seen, self.acquired, self.allowed & ~self.acquired, self.missing, self.history, self.count)

    def acquire(self, options):
        for i, o in enumerate(options):
            o = int(o)
            if self.acquired[i, o] or not self.allowed[i, o]: raise ValueError(f'{OPT.name(o)} is not available')
            self.acquired[i, o] = True; self.history[i].append(o); r = int(self.t.reason[self.at[i], o])
            if r: self.warnings[i].append(f'{OPT.name(o)}: {REASONS[r]}, skipped')
            else: self.good[i].append(o)
        self.count += 1; self._maps = None

    def answer(self, i, fewest):
        """The final answer of scan i for a person: its maps, or "not enough recordings" (safeguard.py). The policies always see the maps."""
        from .safeguard import answer
        return answer({q: v[i] for q, v in self.maps().items()}, len(self.good[i]), fewest)

    @torch.no_grad()
    def what_if(self, i, options, truth):
        """OFFLINE, knows the truth: change of the smooth score of scan i for each option. A broken recording changes nothing."""
        score = lambda m: truth.score(truth.sums_of_maps(m['probability'], m['loss'])); now_ = score({q: v[i:i+1] for q, v in self.maps().items()})[0]; h = self.good[i]; good = [int(o) for o in options if not int(self.t.reason[self.at[i], int(o)])]; out = torch.full((len(options),), float(now_), device=self.t.link.d)
        if good:
            again = len(h) < self.t.link.settings['adaptive']['line_up_again_until'] or (self.t.healthy and self.t.link.prep.mode == 'other plate'); rows = torch.full((len(good) if again else 1,), i, device=self.t.link.d)
            if not again: _, _, (obs, _) = self.inputs(rows, [h+good], self.numbers(i)); m = self.t.link.one_more(self.t.link.shares(obs), len(h))
            else:
                n = max(1, 1200//(len(h)+1)); parts = [draw_maps(self.t.link.models, self.inputs(rows[j:j+n], [h+[o] for o in good[j:j+n]])[2][0]) for j in range(0, len(good), n)]; m = {q: torch.cat([p[q] for p in parts]) for q in parts[0]}
            out[torch.tensor([j for j, o in enumerate(options) if int(o) in set(good)], device=out.device)] = score(m).to(out.dtype)
        return out-now_, now_


# ---------------------------------------------------------------- running policies
def run(bench, plates, policy, steps, mode='all', repeat=0, guard=None, name=''):
    """One scan per plate. -> rows with the score after every measurement."""
    ok = np.stack([senders_for(mode, bench.have[p].cpu().numpy()) for p in plates]); s = Scans(bench, plates, ok); steps = min(steps, int(ok.sum(1).min())); J = [Judge(bench.defects[p]) for p in plates]; who = [SimpleNamespace(id=bench.ids[p], defects=bench.defects[p]) for p in plates]
    if hasattr(policy, 'repeats'): policy.repeats = [repeat]*len(plates)
    if hasattr(policy, 'reset'): policy.reset(who, [0]*len(plates))
    out = [[] for _ in plates]; end = [None]*len(plates); after = [[] for _ in plates]          # after: what the benchmarks need, after every measurement
    for _ in range(steps):
        try: s.acquire(policy(s.view(policy.needs_maps)))
        except LookupError: break                                     # one plate has no recording left; later steps stay empty
        m = {k: v.float().cpu() for k, v in s.maps().items()}; end = [j(m, i) for i, j in enumerate(J)]; [out[i].append(q['score']) for i, q in enumerate(end)]; [after[i].append(dict(each=q['each'], false=int(q['facts'][2]), met=q['met'], dice=float(1-q['errors'][1]), used=len(s.good[i]))) for i, q in enumerate(end)]
        if guard: guard.check()
    return [dict(plate=bench.ids[p], method=name, senders=mode, repeat=repeat, damaged=bool(len(bench.defects[p])), score=out[i], recordings=s.history[i], warnings=s.warnings[i], defects=np.asarray(bench.defects[p]).tolist(), each=end[i]['each'] if end[i] else [None]*len(bench.defects[p]), facts=end[i]['facts'] if end[i] else [0]*6, count=len(out[i]), warned=bool(s.warnings[i]), steps=after[i]) for i, p in enumerate(plates)]


def groups(pool, plates, size=10):
    """Batches of plates with the same number of senders, so no plate ends the others' scans early."""
    by = {}; [by.setdefault(int(pool.available[p].sum()), []).append(p) for p in plates]; return [v[j:j+size] for _, v in sorted(by.items()) for j in range(0, len(v), size)]


def mean_score(rows):
    """Average over measurements, repeats, then damaged plates."""
    by = {}; [by.setdefault(r['plate'], []).append(np.mean(r['score'])) for r in rows if r['damaged']]; return float(np.mean([np.mean(v) for v in by.values()]))


class Setup:
    """Everything the steps share: dataset, link, plates and tables, all tied to one reconstruction AI."""

    def __init__(self, dataset, models, settings, folder, guard, results=None):
        self.S = Store(dataset); self.link = Link(models, None); self.link.settings = settings; self.s = settings; self.c = settings['adaptive']; self.main = self.c['conditions']; self.differences = 'settings'; self.folder = Path(folder); self.g = guard; self.results = Path(results or RESULTS); self.tables = self.folder/'tables.json'

    def pool(self, part, final=False):
        n = self.S.part(part, final)
        if not n: raise SystemExit(f'no plates in {part}')
        ids = [self.S.plates[i]['id'] for i in n]; check_unseen([(i, i) for i in ids], self.link.provenance, part); used = {g for p in self.link.provenance for k in ('training_groups', 'validation_groups') for g in p[k]}; known = [p for p in self.S.plates if p['id'] in used or p['id'] in set(ids)]; g = same_places(known, self.s['split']['same_place_mm']); old = {a for a, p in zip(g, known) if p['id'] in used}
        if any(a in old for a, p in zip(g, known) if p['id'] not in used and len(p['defects'])): raise ValueError(f'{part}: a plate has the same defect places as a plate the reconstruction AI knows')
        return Pool(self.S, n, len(n))

    def sensitivity(self, pool):
        """[140] expected defect signal against noise per path and frequency (adaptive training plates with one defect; if there are none, all damaged ones)."""
        one = [i for i, d in enumerate(pool.defects) if len(d) == 1] or [i for i, d in enumerate(pool.defects) if len(d)]; a, n = np.zeros(140), np.zeros(140)
        for i in one: e = pool.power(i).cpu().numpy(); h = pool.available[i].cpu().numpy(); np.add.at(a, OPT.und[h], e[h]); np.add.at(n, OPT.und[h], 1)
        f = np.array([FREQ[np.flatnonzero(OPT.und == u)[0]] for u in range(140)]); usual = np.array([a[f == k].sum()/max(n[f == k].sum(), 1) for k in range(5)]); s = np.sqrt(np.where(n > 0, a/np.maximum(n, 1), usual[f])+1e-20); return s/s.mean()

    def geometry(self, rule, sens): c = copy.deepcopy(CFG); c['rule'].update(rule); return Geometry(c, OPT, 'cuda', np.array(sens))

    def load(self):
        t = read_json(self.tables)
        if t['reconstruction_ai'] != self.link.stamp: raise ValueError('these tables belong to another reconstruction AI: use a new folder')
        if t.get('conditions', 'normal') != self.main: raise ValueError(f"these tables were chosen with other conditions ({t.get('conditions', 'normal')}, now {self.main}): use a new folder")
        self.link.level = torch.tensor(t['change_level'], device=self.link.d, dtype=torch.float32); return t, self.geometry(t['rule'], t['sensitivity'])


TUNED_ON = 102          # 68 plates with one hole and 34 with two: every one of the 17 sizes 4 times in each group


def balanced(defects, count):
    """Chooses `count` plates (numbers in `defects`): one- and two-hole plates in the same mix as all plates, every hole size equally often in each group, and holes as far apart as possible all over the
    plate, without using a place twice (turned and mirrored copies count) while there are others. Always the same choice for the same plates."""
    from .labels import fold
    kinds = {}; [kinds.setdefault(len(d), []).append(i) for i, d in enumerate(defects) if len(d)]; total = sum(map(len, kinds.values())); count = min(count, total); want = {k: int(np.floor(count*len(v)/total)) for k, v in kinds.items()}
    for k in sorted(kinds, key=lambda k: (want[k]-count*len(kinds[k])/total, k)): want[k] += sum(want.values()) < count
    D = [np.asarray(d, float).reshape(-1, 4) for d in defects]; F = [fold(d[:, :2]) for d in D]; size = lambda d: [(round(q[2], 1), round(q[3], 2)) for q in d]; at, places, out = np.zeros((0, 2)), np.zeros((0, 2)), []
    for k in sorted(kinds, reverse=True):                             # two-hole plates first: they are harder to fit
        used = {s: 0 for i in kinds[k] for s in size(D[i])}; left = list(kinds[k]); gap = lambda a, b: float(np.linalg.norm(a[:, None]-b[None], axis=2).min()) if len(b) else 1e9
        for _ in range(want[k]):
            def cost(i): n = sorted((used[s] for s in size(D[i])), reverse=True); return n, gap(F[i], places) < 2., -gap(D[i][:, :2], at), i
            i = min(left, key=cost); left.remove(i); out.append(i); at, places = np.concatenate([at, D[i][:, :2]]), np.concatenate([places, F[i]])
            for s in size(D[i]): used[s] += 1
        mine = out[len(out)-want[k]:]
        while left and mine:                                          # exchange plates as long as the sizes get more even
            def after(i, j): n = dict(used); [n.__setitem__(s, n[s]-1) for s in size(D[i])]; [n.__setitem__(s, n[s]+1) for s in size(D[j])]; return sum(v*v for v in n.values())
            now_ = sum(v*v for v in used.values()); best = min((after(i, j), gap(F[j], np.concatenate([F[q] for q in out if q != i] or [np.zeros((0, 2))])) < 2., i, j) for i in mine for j in left)
            if best[0] >= now_: break
            _, _, i, j = best; mine[mine.index(i)] = out[out.index(i)] = j; left[left.index(j)] = i; [used.__setitem__(s, used[s]-1) for s in size(D[i])]; [used.__setitem__(s, used[s]+1) for s in size(D[j])]
        at, places = (np.concatenate([np.zeros((0, 2)), *(X[i] for i in out)]) for X in ([d[:, :2] for d in D], F))
    return sorted(out)


def next_best(s, truth, ok, chosen):
    """The recording that helps the average plate most, without reverses of the chosen ones. ok [280]: every plate has it."""
    can = ok.copy(); can[chosen] = False; can[OPT.reverse[chosen] if chosen else []] = False; o = np.flatnonzero(can); o = o[~np.isin(OPT.reverse[o], o) | (OPT.tx[o] < OPT.rx[o])]; gain = torch.stack([s.what_if(i, o, t)[0] for i, t in enumerate(truth)]).mean(0); return int(o[int(gain.argmax())])


def prepare(u, tries=12, plates=TUNED_ON):
    """Rule and fixed list come from the adaptive training plates only (user, 2026-12-27; before, 40 and 20 of the 52 adaptive checking plates chose them, which made a weak opponent and mixed choosing with checking)."""
    if u.tables.exists(): u.load(); print('rule and fixed list exist already'); return
    A = u.pool('adaptive_training'); sens = u.sensitivity(A); lev = torch.zeros(5, device='cuda'); k = min(20, len(A))
    b = Bench(u.link, A, range(k), case=u.main, draw='level'); s = Scans(b, range(k)); rng = np.random.default_rng(0); s.good = [sorted(rng.permutation(np.flatnonzero(h))[:35].tolist()) for h in b.have.cpu().numpy()]; s.maps(); f = torch.tensor(FREQ, device='cuda'); lev = [float(s.seen[:, f == q, 0][s.seen[:, f == q, 0] > 0].mean()) for q in range(5)]
    most = int(A.available.sum(1).max()); can = [i for i, d in enumerate(A.defects) if len(d) and int(A.available[i].sum()) == most]; idx = [can[j] for j in balanced([A.defects[i] for i in can], plates)]; bench = Bench(u.link, A, idx, case=u.main); full = list(range(len(idx))); print(f'rule and fixed list are chosen on {len(idx)} adaptive training plates, conditions: {u.main}', flush=True); rng = np.random.default_rng(seed_of('rule search')); T = [dict(u.c['rule'])]; base = u.c['rule']
    while len(T) < tries: T.append(dict(look_mm=float(rng.choice([40, 100, 150, 250])), focus=float(rng.choice([1, 2, 4, 6])), novelty=float(rng.choice([2, 4, 8, 16])), novelty_power=float(rng.choice([1, 2, 4, 6]))))
    rows = []; G = groups(SimpleNamespace(available=bench.have), range(len(idx)))
    for t in T: geo = u.geometry(t, sens); rows.append(dict(t, score=mean_score([r for q in G for r in run(bench, q, Rule(geo), u.c['measurements'], guard=u.g)]))); print(rows[-1], flush=True)
    best = max(rows, key=lambda r: r['score']); ok = bench.have[full].all(0).cpu().numpy(); s = Scans(bench, full); truth = [SmoothTruth(CFG, bench.defects[i], 'cuda') for i in full]; chosen = []
    for _ in range(min(u.c['measurements'], len(set(OPT.und[ok].tolist())))):                             # greedy: always the recording that helps the average plate most
        chosen.append(next_best(s, truth, ok, chosen)); s.acquire([chosen[-1]]*len(full)); u.g.check()
    save_json(u.tables, dict(reconstruction_ai=u.link.stamp, rule={k: best[k] for k in base}, tried=rows, fixed_list=chosen, fixed_list_names=[OPT.name(o) for o in chosen], sensitivity=sens, change_level=lev, chosen_on='adaptive training plates', conditions=u.main, plates=bench.ids, holes=[d.tolist() for d in bench.defects], made=now())); save_json(u.results/f'{u.folder.name}_tables.json', read_json(u.tables))


def allowed(rng, have):
    """Sender choice of one practice scan, among the senders this plate has."""
    m = rng.choice(('all', 'few', 'P1', 'P1P2'), p=(.55, .15, .15, .15)); return senders_for(m, have) if m != 'few' else have & np.isin(OPT.tx, rng.permutation(sorted(set(OPT.tx[have].tolist())))[:rng.integers(1, 6)])


def labels(u, limit=None):
    """limit: only so many files of each behaviour, all in the first pass (speed test; they count later). -> also the seconds of every behaviour"""
    t, geo = u.load(); c = u.c; P = u.pool('adaptive_training'); inputs = Sel.Inputs(geo); folder = u.folder/'labels'; folder.mkdir(parents=True, exist_ok=True); stamp = digest(u.link.stamp, t['rule'], t['fixed_list'], c['noise_versions'], c['hidden_healthy_scan'], c['measurements'], P.ids, c['real_life_share']); f = folder/'made_with.json'
    if f.exists() and read_json(f)['stamp'] != stamp: raise SystemExit('labels in this folder were made with something else: use a new folder')
    save_json(f, dict(stamp=stamp, plates=P.ids)); each = {}; make = dict(random=lambda: Random(OPT, True), rule=lambda: Rule(geo), fixed=lambda: FixedList(OPT, [[o] for o in t['fixed_list']])); done = tested = 0; t0 = time.time()
    for r in range(c['passes']):
        for h, name in enumerate(make):
            new = 0; t1 = time.time()
            for j, q in enumerate(groups(P, np.random.default_rng(seed_of('label order', r, h)).permutation(len(P)).tolist())):
                f = folder/f'{r}-{h}-{j:03d}.pt'
                if f.exists(): continue
                if limit and new >= limit: break
                rng = np.random.default_rng(seed_of('labels', r, h, j)); b = len(q); healthy = rng.random() >= c['hidden_healthy_scan']; real = np.random.default_rng(seed_of('labels, real-life effects', r, h, j)).random(b) < c['real_life_share']; bench = Bench(u.link, P, q, case=['real life' if v else 'normal' for v in real], draw=f"labels, noise version {(r*3+h) % c['noise_versions']}", healthy=healthy); av = np.stack([allowed(rng, x) for x in bench.have.cpu().numpy()]); s = Scans(bench, range(b), av); truth = [SmoothTruth(CFG, d, 'cuda') for d in bench.defects]; pol = make[name](); most = min(c['measurements'], int(av.sum(1).min())//2); points = sorted({int(rng.integers(a, min(z, most))) for a, z in ((0, 2), (2, 6), (6, 13), (13, 30)) if a < most}) or [0]; parts = []
                if hasattr(pol, 'reset'): pol.repeats = [seed_of(r, h, j) % 10**6]*b; pol.reset([SimpleNamespace(id=i) for i in bench.ids], [0]*b)
                for k in range(points[-1]+1):
                    if k in points:
                        v = s.view(); x = inputs(v); rule, rem = x['rule'].cpu().numpy(), v.remaining.cpu().numpy(); gain = torch.zeros(b, 280); seen = torch.zeros(b, 280, dtype=torch.bool); base = []
                        for i in range(b): o = subset_for_real_models(rng, rem[i], rule[i], c['tested_random'], c['tested_promising']); d, n = s.what_if(i, o, truth[i]); gain[i, o] = d.float().cpu(); seen[i, o] = True; base.append(float(n)); u.g.check()
                        parts.append(dict(image=x['image'].half().cpu(), facts=x['facts'].cpu(), globals=x['globals'].cpu(), ok=x['ok'].cpu(), tested=seen, gain=gain, base=torch.tensor(base), summary=Sel.summary(x).cpu(), count=torch.full((b,), k), real_life=torch.tensor(real)))
                    if k < points[-1]: s.acquire(pol(s.view(pol.needs_maps)))
                save_torch(f, dict({k: torch.cat([p[k] for p in parts]) for k in parts[0]}, plate=bench.ids*len(points), behaviour=name, version=(r*3+h) % c['noise_versions'], healthy=bool(healthy))); done += 1; new += 1; tested += int(sum(p['tested'].sum() for p in parts))
            each[name] = dict(files=new, seconds=round(time.time()-t1, 1))
        if limit: return dict(files=done, tested=tested, seconds=round(time.time()-t0, 1), each=each, files_per_pass={n: len(groups(P, range(len(P)))) for n in make})
        print('pass', r+1, 'of', c['passes'], 'done', round(time.time()-t0), 's', flush=True)
    return dict(files=done, tested=tested, seconds=round(time.time()-t0, 1))


def train(u, name='selector', seed=0, epochs=None):
    path = u.folder/f'{name}.pt'; live = path.with_suffix('.live.pt')
    if path.exists(): print(name, 'is trained already'); return
    t, geo = u.load(); c = dict(NETWORK_TRAINING, **({'epochs': epochs} if epochs else {})); made = read_json(u.folder/'labels/made_with.json'); files = sorted((u.folder/'labels').glob('*.pt')); d = {}; plates = []; hidden = []; at = 0
    if not files: raise SystemExit('no labels yet')
    sizes = [len(torch.load(f, weights_only=True, mmap=True)['count']) for f in files]
    for f, k in zip(files, sizes):                                    # filled in place, pictures straight on the GPU, so nothing is held twice
        z = torch.load(f, weights_only=True); plates += z['plate']; hidden += [not z['healthy']]*k
        for q, v in z.items():
            if torch.is_tensor(v): d.setdefault(q, torch.empty(sum(sizes), *v.shape[1:], dtype=v.dtype, device='cuda' if q == 'image' else 'cpu'))[at:at+k] = v
        at += k
    P = u.pool('adaptive_training'); same = set(plates) <= set(P.ids); del P
    if not same: raise ValueError('labels from plates outside the adaptive training part')
    V = u.pool('adaptive_checking'); idx = [i for i, q in enumerate(V.defects) if len(q)]; bench = Bench(u.link, V, idx, case=u.main, draw='choosing the best version', differences=u.differences); G = groups(SimpleNamespace(available=bench.have), range(len(idx))); n = len(d['count']); ok = d['tested'] & d['ok']; sc = Sel.Scale.fit(d['count'], d['facts'][..., 0], d['gain'], ok); limits = Sel.training_limits(d['summary']); base, sd = sc.base(d['count'].numpy(), d['facts'][..., 0]); target = d['gain']/sd
    torch.manual_seed(seed_of('selector', seed)); net = Sel.Net(geo, dropout=c['dropout']).cuda(); opt = torch.optim.AdamW(net.parameters(), c['lr'], weight_decay=c['weight_decay']); steps = (n+c['batch']-1)//c['batch']; sched = torch.optim.lr_scheduler.OneCycleLR(opt, c['lr'], total_steps=c['epochs']*steps, pct_start=.1); sym = [(k, f, torch.tensor(np.argsort(p))) for k, f, p in symmetries(OPT)]; fixed = Sel.Inputs(geo).fixed; rng = np.random.default_rng(seed_of('selector batches', seed)); hist, best, bad, start = [], (-1, None), 0, 1
    def value(net): p = Sel.Selector(geo, [net.eval()], sc, limits); return float(np.mean([mean_score([r for q in G for r in run(bench, q, p, u.c['measurements'], m, guard=u.g)]) for m in ('all', 'P1P2')]))
    stamp = digest(made['stamp'], c, seed, u.main)
    if live.exists():
        z = torch.load(live, map_location='cpu', weights_only=False)
        if z['stamp'] != stamp: raise SystemExit(f'{live} was made with other labels or settings: use a new name')
        net.load_state_dict(z['net']); opt.load_state_dict(z['opt']); sched.load_state_dict(z['sched']); rng.bit_generator.state = z['rng']; torch.set_rng_state(z['cpu']); torch.cuda.set_rng_state(z['cuda']); hist, best, bad, start = z['hist'], z['best'], z['bad'], z['epoch']+1; print('continuing after epoch', z['epoch'], flush=True)
    else: hist.append(dict(epoch=0, checking_score=value(net))); print(f"{n} sample points, {int(ok.sum())} tested recordings; before training (= the rule): {hist[0]['checking_score']:.3f}", flush=True)
    for ep in range(start, c['epochs']+1):
        net.train(); order = torch.tensor(rng.permutation(n)); tot = 0.
        for i in range(0, n, c['batch']):
            u.g.check(); ix = order[i:i+c['batch']]; k, flip, inv = sym[rng.integers(8)]; img = torch.rot90(d['image'][ix.cuda()].float(), k, (-2, -1)); img = img.flip(-1) if flip else img; q = lambda v: v[ix][:, inv].cuda(); L, _, _ = loss_fn(q(base)+net(img, q(d['facts']), d['globals'][ix].cuda(), fixed), q(target), q(ok), c); opt.zero_grad(set_to_none=True); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sched.step(); tot += float(L.detach())*len(ix)
        row = dict(epoch=ep, loss=tot/n); hist.append(row)
        if ep % c['evaluate_every'] == 0 or ep == c['epochs']:
            v = row['checking_score'] = value(net); print(row, flush=True); better = v > best[0]; best = (v, {k: x.detach().cpu().clone() for k, x in net.state_dict().items()}) if better else best; bad = 0 if better else bad+1
            save_torch(live, dict(stamp=stamp, net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), rng=rng.bit_generator.state, cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), hist=hist, best=best, bad=bad, epoch=ep))
            if bad >= c['patience']: break
    tried = {}                                                        # how much should the learned correction count? 0 = only the rule
    for a in u.c['strengths']:
        w = {k: v*a if k.startswith('scorer.5.') else v for k, v in best[1].items()}; net.load_state_dict(w); tried[a] = value(net)
    a = max(tried, key=tried.get); net.load_state_dict({k: v*a if k.startswith('scorer.5.') else v for k, v in best[1].items()}); meta = dict(name=name, seed=seed, strength=a, strengths_tried=tried, sample_points=n, training_plates=sorted(set(plates)), selection_plates=V.ids, early_stopping_plates=V.ids, chosen_with_conditions=u.main, share_of_sample_points_with_real_life_effects=float(d['real_life'].float().mean()), share_of_sample_points_without_a_healthy_scan=float(np.mean(hidden)), reconstruction_ai=u.link.stamp, tables=digest(t['rule'], t['sensitivity']), made=now()); Sel.save(path, [net], sc, limits, meta); save_json(u.results/f'{u.folder.name}_{name}.json', dict(meta, history=hist)); live.unlink(missing_ok=True)


def speed(u, files=8, scans=20):
    """Seconds of labels (a few files of every behaviour), of one scan, and of one training step. Opens only adaptive training plates and shows no scores, so nothing can be chosen with it."""
    t, geo = u.load(); r = labels(u, files); P = u.pool('adaptive_training'); idx = [i for i, d in enumerate(P.defects) if len(d)][:scans]; bench = Bench(u.link, P, idx, case=u.main); G = groups(SimpleNamespace(available=bench.have), range(len(idx))); scan = {}
    sc = Sel.Scale([[0., 0., 1., 1.], [4., 0., 1., 1.]]); net = Sel.Net(geo).cuda(); policy = Sel.Selector(geo, [net], sc, None, fallback=False)
    for mode in ('all', 'P1P2'): t0 = time.time(); [run(bench, q, policy, u.c['measurements'], mode, guard=u.g) for q in G]; scan[mode] = (time.time()-t0)/len(idx)
    F = sorted((u.folder/'labels').glob('*.pt')); z = [torch.load(f, weights_only=True) for f in F]; n = sum(len(q['count']) for q in z); d = {k: torch.cat([q[k] for q in z]) for k in ('image', 'facts', 'globals', 'gain', 'tested', 'ok')}; c = NETWORK_TRAINING; opt = torch.optim.AdamW(net.parameters(), c['lr']); fixed = Sel.Inputs(geo).fixed; net.train(); m = 60; rng = np.random.default_rng(0)
    for k in range(m+5):
        if k == 5: torch.cuda.synchronize(); t0 = time.time()
        i = torch.tensor(rng.integers(0, n, c['batch'])); v = {q: x[i].cuda() for q, x in d.items()}; L, _, _ = loss_fn(net(v['image'].float(), v['facts'], v['globals'], fixed), v['gain'], v['tested'] & v['ok'], c); opt.zero_grad(set_to_none=True); L.backward(); opt.step(); float(L.detach()); u.g.check()
    return dict(labels=r, sample_points_per_file=n/len(F), seconds_per_scan=scan, seconds_per_training_step=(time.time()-t0)/m, training=dict(epochs=c['epochs'], batch=c['batch'], evaluate_every=c['evaluate_every']), strengths=len(u.c['strengths']))


def policies(u, name='selector'):
    t, geo = u.load(); m = dict(random=Random(OPT, False), **{'fixed list': FixedList(OPT, [[o] for o in t['fixed_list']]), 'uncertainty rule': Rule(geo)}); f = u.folder/f'{name}.pt'
    if f.exists():
        z, meta = Sel.load(f, geo)
        if meta['reconstruction_ai'] != u.link.stamp or meta['tables'] != digest(t['rule'], t['sensitivity']): raise ValueError('this adaptive AI was trained with another reconstruction AI or other tables')
        m['adaptive AI'] = z
    return m


def combined(u, seeds):
    """The seeds decide together: average of their predictions. Same rule part, same scale, same limits, so only the corrections are averaged."""
    P = [policies(u, name_of(k)).get('adaptive AI') for k in seeds]
    if None in P: raise SystemExit('not all seeds are trained yet')
    if any(p.scale.t != P[0].scale.t or p.limits != P[0].limits or p.reverses != P[0].reverses for p in P): raise ValueError('the seeds were not trained on the same practice scans')
    return Sel.Selector(P[0].geo, [n for p in P for n in p.nets], P[0].scale, P[0].limits, reverses=P[0].reverses)


def methods(u):
    """What compare and the final test run (settings: adaptive.version, adaptive.main_opponent). 'fixed list' is always the main opponent, the one the verdict uses."""
    M = policies(u, name_of(0)); v, other = u.c.get('version', 'seed 0'), u.c.get('main_opponent')
    if v == 'combined': M['adaptive AI'] = combined(u, u.c['seeds'])
    elif v != 'seed 0': raise ValueError(f'unknown version: {v}')
    if other and other != u.folder.name:
        f = u.folder.parent/other/'tables.json'
        if not f.exists(): raise SystemExit(f'the fixed list of the main opponent is missing: {f}')
        t = read_json(f)
        if t['reconstruction_ai'] != u.link.stamp: raise ValueError(f'{f} belongs to another reconstruction AI')
        M = {'random': M.pop('random'), benchmarks.SECOND: M.pop('fixed list'), 'fixed list': FixedList(OPT, [[o] for o in t['fixed_list']]), **M}
    if u.c.get('main_list'): M = {'random': M.pop('random'), benchmarks.SECOND: M.pop('fixed list'), 'fixed list': FixedList(OPT, [[o] for o in read_json(u.c['main_list'])['fixed_list']]), **M}          # the main opponent is an order of recordings chosen with an older reconstruction AI
    return M


def name_of(seed): return 'selector' if seed == 0 else f'selector_seed_{seed}'


def compare(u, part, draws=None, final=False, modes=('all', 'P1P2'), limit=None, seeds=()):
    """All methods on the same plates, recordings and random draws (settings: adaptive.draws); the draws are averaged inside each plate first. Main result: the conditions of the settings (real life), adaptive AI
    (settings: adaptive.version) minus fixed list (the main opponent, adaptive.main_opponent), paired. `benchmarks`: the fixed rules of benchmarks.py. senders: the main conditions; other_conditions: the same for the others. seeds: further trainings of the adaptive AI, only
    to show how much is luck. Random takes a new order in every draw. Glue and position errors of checking and test plates were fixed once and are the same in all draws.
    The scans themselves are saved first (<part>_scans.json, other conditions: <part>_normal_scans.json), for the graphs (graphs.py)."""
    P = u.pool(part, final); idx = [i for i, d in enumerate(P.defects) if len(d)][:limit]; draws = draws or u.c['draws']; both = (u.main, *(c for c in ('real life', 'normal') if c != u.main)); checks = position_checks(u.link.settings); M = methods(u); more = {k: policies(u, name_of(k)).get('adaptive AI') for k in seeds}
    if missing := [k for k, p in more.items() if p is None]: raise SystemExit(f'seed {missing} is not trained yet')
    R = {(c, m): {} for c in both for m in modes}; extra = {(c, m): {k: [] for k in seeds} for c in both for m in modes}; look = {}
    for d in range(draws):
        for case in (*both, *checks):                                 # checks: normal conditions without position errors and with larger ones
            bench = Bench(u.link, P, idx, case=case, draw=d); G = groups(SimpleNamespace(available=bench.have), range(len(idx))); go = lambda p, mode, m: [dict(r, case=case) for q in G for r in run(bench, q, p, u.c['measurements'], mode, d, u.g, m)]
            if case in checks: [look.setdefault(m, []).extend(go(M[m], modes[0], m)) for m in ('adaptive AI', 'fixed list') if m in M]; continue
            for mode in modes: [R[case, mode].setdefault(m, []).extend(go(p, mode, m)) for m, p in M.items()]; [extra[case, mode][k].extend(go(p, mode, 'adaptive AI')) for k, p in more.items()]
        print(f'random draw {d+1} of {draws} done', flush=True)
    small = lambda rows: [dict({k: v for k, v in q.items() if k not in ('warnings', 'recordings')}, recordings=[int(o) for o in q['recordings']]) for q in rows]; shapes, within = u.S.new_shapes(); ids = [P.ids[i] for i in idx]; new = {P.ids[i] for i in idx if any(is_new(d, shapes, within) for d in P.defects[i])}; S = {}; done = {}
    for case in both:
        tag = part if case == u.main else f"{part}_{case.replace(' ', '_')}"; kind = u.S.info['label']; what = {'real life': 'real-life effects', 'normal': 'normal conditions'}[case]
        S[tag] = dict(plates_are=f"{part.replace('_', ' ')} plates, {'simulated' if kind.startswith('PHYSICS') else kind}, {what}", kind=kind, conditions=case, draws=draws, senders={m: small([r for v in R[case, m].values() for r in v]) for m in modes}, seeds={m: {str(k): small(v) for k, v in extra[case, m].items()} for m in modes}); save_json(u.results/f'{tag}_scans.json', S[tag])
    for case, tag in zip(both, S):
        out = done[case] = {}
        for mode in modes:
            Q = R[case, mode]; one = lambda rows: {i: np.mean([np.mean(r['score']) for r in rows if r['plate'] == i]) for i in {r['plate'] for r in rows}}; at = lambda rows, k: float(np.mean([r['score'][min(k, len(r['score']))-1] for r in rows])); o = out[mode] = {m: dict(average=mean_score(r), after={k: at(r, k) for k in (5, 10, 20, 30)}) for m, r in Q.items()}
            o['benchmarks'] = benchmarks.report(S[tag]['senders'][mode]); benchmarks.show(o['benchmarks'], f'{part}, conditions: {case}, senders: {mode}')
            if 'adaptive AI' in Q: a, b = one(Q['adaptive AI']), one(Q['fixed list']); o['adaptive AI minus fixed list'] = interval(np.array([a[i]-b[i] for i in sorted(a)]))
            if new: o['known_and_new_shapes'] = {name: dict(plates=sum((i in new) == want for i in ids), **{m: mean_score(q) for m, r in Q.items() if (q := [v for v in r if (v['plate'] in new) == want])}) for name, want in (('known shapes only', False), ('with a new shape', True))}
            o['holes'] = {m: holes(r+(look.get(m, []) if case == 'normal' and mode == modes[0] else []), u.link.settings['trial']) for m, r in Q.items()}; o['warnings'] = sorted({w for r in Q.values() for q in r for w in q['warnings']})[:20]
            if seeds: o['seeds'] = {str(k): benchmarks.report([q for q in S[tag]['senders'][mode] if q['method'] != 'adaptive AI']+S[tag]['seeds'][mode][str(k)]) for k in seeds}
    from .graphs import make
    for tag, z in S.items():
        try: print('graphs:', make(z, u.results/f'{tag}_graphs'))
        except Exception as e: print(f'the graphs failed ({type(e).__name__}: {e}); the results are safe. Again: python -B -m reconstruction_ai.large.graphs {u.results}/{tag}_scans.json FOLDER')
    return dict(part=part, version=u.c.get('version', 'seed 0'), main_opponent=u.c.get('main_opponent'), plates=len(idx), kind=u.S.info['label'], conditions=u.main, draws=draws, senders=done[u.main], other_conditions={c: done[c] for c in both[1:]}, made=now())
