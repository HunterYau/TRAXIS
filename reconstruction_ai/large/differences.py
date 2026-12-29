"""How well does the finished reconstruction AI cope with real-world differences it never practised? Asked for by the user on 2026-12-28. No training, no changed settings, no final test.

  python -B -u -m reconstruction_ai.large.differences            (in tmux; given again, it continues)

The 105 reconstruction checking plates, 10, 35 and 70 recordings, all senders, full real-life effects, always the same recordings and random numbers. One difference at a time is added, small and large.
The tested plate and the healthy plate get their own: each between half and all of the size, with its own sign or direction. Small and large use the same random numbers, only the size differs.

How. The simulator's signals are known at 807 frequencies, split by the wave that leaves the sender and the wave that arrives (S0 or A0). A part of kind m is a sum of waves exp(-i k_m(f) L) that travelled the distance L.
With the known wave numbers k_m(f) every part is turned into "how much arrives after which distance", changed there, and turned back. Only the change is added, so size 0 gives exactly the old signal.
  thickness   A plate that is (1+e) times as thick has k(f) = k_old(f (1+e))/(1+e): the exact scaling law of Lamb waves. S0 and A0 change by their own, different amounts.
  direction   speed(angle) = speed (1 + a cos 2 angle): the rolling direction lies along one side of the plate. A wave that travels L at this angle behaves like one that travels L (1 - a cos 2 angle).
  edges       every reflection at a plate edge makes the echo weaker by the share of that edge. Which waves are echoes, how often they were reflected and where they run comes from mirror images of the plate.
  crosstalk   the electrical burst itself, without any delay, is added to the start of the recording. Its peak is the given share of the usual peak of a healthy recording at that frequency (median of all paths).

What is only approximate:
* Checked against the simulator's own arrival directions (healthy signals): the paths fit almost perfectly up to 900 mm (correlation 0.97-1.00) and well up to 1400 mm (0.88-0.97). That covers all of A0. S0 after 1400 mm
  (38% of its energy in a recording) gets a direction change of about the right size, but not the right one for each path.
* Several waves that arrive after the same distance can't be told apart; they get the average of their paths, weighted with their energy. Direct waves and first echoes are right, late echoes get a too even change.
  Close to an edge the first echo comes only 8-15 mm after the direct wave, so there both share the change.
* Waves that left as S0 and arrived as A0 (or the other way round) are treated as if they changed at the hole on the direct way; the unexplained rest of the healthy signal (about 8%) as half S0, half A0.
* Thickness changes only the travel, not how strongly a PZT excites a wave (about 1-3%) and not the hole itself. The direction effect is taken to be equally strong for S0 and A0,
  and it also stretches each short wave packet by its 0.5-1.5%.
* With thickness and direction, the strength at each frequency moves along a little. Tested on calculated waves: the timing is right, the error is 1-5% of the signal, while the change itself is 45-190% of it. The echo of the hole at the driven PZT
  itself is left as it was. Edges: S0 that turns into a sideways wave at an edge is not followed.
* Crosstalk is the same burst in every recording, only its strength differs from path to path."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from .core import DT, FREQ, HERE, OPT, PLATE, THICK, save_json, seed_of

LIMIT, TASK, COUNTS, DRAWS = .5, 'real differences', (10, 35, 70), 2
SIZES = {'thickness': (.03, .10), 'crosstalk': (.05, .30), 'direction': (.005, .015), 'edges': (.10, .30)}          # mm; share of the usual peak; share of the speed; share of an echo per reflection
CONDITIONS = {'no extra difference': {}, **{f'{k}, {n}': {k: v[i]} for k, v in SIZES.items() for i, n in enumerate(('small', 'large'))}, 'all small': {k: v[0] for k, v in SIZES.items()}, 'all large': {k: v[1] for k, v in SIZES.items()}}
FAR, STEP, BIN, MIXES = 2600., 3.5, 10., (0., .25, .5, .75, 1.); MATTERS = 5.


def own_numbers(plate, role, sizes):
    """The differences of one plate. role: tested or healthy."""
    r = np.random.default_rng(seed_of('real differences', plate, role)); part = lambda *n: r.uniform(.5, 1., n or None); a = dict(thickness=r.choice((-1, 1))*part(), direction=r.choice((-1, 1))*part(), edges=part(4), crosstalk=part(56)); return {k: np.asarray(a[k])*sizes.get(k, 0.) for k in a}


class Waves:
    """Signals by travelled distance. All lengths in mm."""

    def __init__(self, device='cuda'):
        import torch
        z = np.load(HERE/'glue_tables/move.npz'); self.f = z['frequency_hz']; self.k = z['wavenumber'][:, :2].T/1e3; self.d = device; self.L = np.arange(0, FAR, STEP)+STEP/2; put = lambda v, t=torch.complex64: torch.tensor(v, dtype=t, device=device); self.put = put; self.there = {}
        for m in MIXES: k = self.mix(self.k, m); self.there[m] = put(np.exp(1j*k[:, None]*self.L[None])*np.gradient(k)[:, None]*STEP/(2*np.pi))          # [807, distances]
        self.Lt = put(self.L, torch.float32); self.s = OPT.sensors; i = np.arange(-3, 4); self.images = [(sx, 2*PLATE*a, sy, 2*PLATE*b) for sx in (1, -1) for a in i for sy in (1, -1) for b in i]; count = lambda s, n: (abs(n), abs(n)) if s == 1 else (n-1, n) if n > 0 else (abs(n)+1, abs(n))
        self.hits = put(np.array([[*count(sx, round(a/(2*PLATE))), *count(sy, round(b/(2*PLATE)))] for sx, a, sy, b in self.images]), torch.float32)          # reflections at x = 0, x = 500, y = 0, y = 500

    @staticmethod
    def mix(k, m): return (1-m)*k[0]+m*k[1]

    def thicker(self, e):
        """[2, 807] wave numbers of a plate that is (1+e) times as thick."""
        return np.stack([self._longer(k, self.f*(1+e)) for k in self.k])/(1+e)

    def _longer(self, k, f):
        from scipy.interpolate import CubicSpline
        return CubicSpline(self.f, k)(f)

    def legs(self, a, b):
        """Straight ways from points a [n, 2] to all mirror images of points b [n, 2] -> length and the part length x cos(2 angle), [n, images]."""
        import torch
        I = self.put(np.array(self.images), torch.float32); x, y = b[:, :1]*I[:, 0]+I[:, 1]-a[:, :1], b[:, 1:]*I[:, 2]+I[:, 3]-a[:, 1:]; L = (x*x+y*y).sqrt().clamp_min(1.); return L, (x*x-y*y)/L

    def ways(self, a, b, holes, lost):
        """What happens to waves by travelled distance: [n, distances] factor of the echoes and length x cos(2 angle). a, b [n, 2]: sender, receiver. holes [h, 2]: over a hole; None: the healthy waves; [n, h, 2]: own holes for every row, NaN = no hole. lost [4] or [n, 4]: share lost per reflection at each edge."""
        import torch
        n = len(a); size = int(FAR/BIN)+2; top = torch.zeros(3, n, size, device=self.d); keep = torch.log1p(-(lost if torch.is_tensor(lost) else self.put(np.asarray(lost), torch.float32))); f = (keep.expand(n, 4) @ self.hits.T).exp()
        def add(L, c, w, p):
            ok = L < FAR; i = (L/BIN).clamp(max=size-1).long(); p = p*ok; [top[j].scatter_add_(1, i, v) for j, v in enumerate((p, p*w, p*c/L.clamp_min(1.)))]
        if holes is None: L, c = self.legs(a, b); add(L, c, f, 1/L)
        else:
            for h in (holes.unbind(1) if torch.is_tensor(holes) else holes):
                h = h if torch.is_tensor(h) else self.put(np.asarray(h)[None, :2], torch.float32).expand(n, 2); real = ~torch.isnan(h).any(1); h = h.nan_to_num(250.); (L1, c1), (L2, c2) = self.legs(h, a), self.legs(h, b); near = 60          # the nearest images carry nearly all energy
                (L1, i1), (L2, i2) = L1.topk(near, 1, largest=False), L2.topk(near, 1, largest=False); c1, c2 = c1.gather(1, i1), c2.gather(1, i2); add((L1[:, :, None]+L2[:, None]).flatten(1), (c1[:, :, None]+c2[:, None]).flatten(1), (f.gather(1, i1)[:, :, None]*f.gather(1, i2)[:, None]).flatten(1), (1/(L1[:, :, None]*L2[:, None])).flatten(1)*real[:, None])
        g = torch.exp(-.5*(torch.arange(-3, 4, device=self.d)*BIN/12.)**2)[None, None]; p, w, c = (torch.nn.functional.conv1d(t[:, None], g, padding=3)[:, 0] for t in top); first = p > 0; at = ((self.Lt/BIN-.5).clamp(0, size-2)); i = at.long(); u = (at-i)[None]
        # empty distances (before the first wave) take the value of the first wave
        idx = torch.arange(size, device=self.d)[None].expand(n, -1); start = torch.where(first, idx, size-1).amin(1, keepdim=True); last = torch.where(first, idx, torch.zeros_like(idx)).cummax(1).values; last = torch.maximum(last, start); w, c = ((v/p.clamp_min(1e-20)).gather(1, last) for v in (w, c)); read = lambda v: v[:, i]*(1-u)+v[:, i+1]*u; return read(w), read(c)*self.Lt

    def change(self, R, m, k_new, factor, turn, block=28):
        """R [n, 807], a part of mix m. k_new [2, 807]: wave numbers of the changed plate. factor, turn [n, distances]: echo factor and extra way (mm). -> the changed part."""
        import torch
        k0, k1 = (self.put(self.mix(k, m), torch.float32) for k in (self.k, k_new)); out = []
        for j in range(0, len(R), block):
            a = R[j:j+block] @ self.there[m]; w, t = factor[j:j+block], turn[j:j+block]; far = self.Lt+t; new = torch.polar(w[:, None].expand(-1, len(k1), -1), -(k1[None, :, None]*far[:, None])); old = torch.polar(torch.ones((), device=self.d), -(k0[:, None]*self.Lt[None])); out.append(R[j:j+block]+torch.einsum('nfl,nl->nf', new-old[None], a))
        return torch.cat(out)


class Different:
    """Stands in for pool.signals: the same signals with the differences."""

    def __init__(self, pool, waves):
        import torch
        self.p = pool; self.g = pool.glue; self.w = waves; self.sizes = {}; self.plain = pool.signals; o = torch.arange(280, device=pool.d); self.pairs = self.g.pair; first = [int(np.flatnonzero(self.pairs.cpu().numpy() == q)[0]) for q in range(56)]; self.first = torch.tensor(first, device=pool.d); self.a, self.b = (torch.tensor(OPT.sensors[v[first]], dtype=torch.float32, device=pool.d) for v in (OPT.tx, OPT.rx))
        H = self.g.bursts(self.g.H[0, self.pairs[o]], o).abs().amax(1); burst = self.g.bursts(torch.ones(280, 807, dtype=torch.complex64, device=pool.d)*self.g.window, o); self.usual = torch.stack([H[self.g.freq == f].median() for f in range(5)]); self.burst = burst/burst.abs().amax(1, keepdim=True)*self.usual[self.g.freq][:, None]

    def numbers(self, plate): return {r: own_numbers(plate, r, self.sizes) for r in ('tested', 'healthy')}

    def healthy(self, key, um, moved, n):
        """[56, 3, 807]: S0, A0 and the rest of a healthy plate, changed by the numbers n."""
        import torch
        g, o = self.g, self.first; own = 0*o; q = g.pair[o]; H, new, there = g.healthy_response(key[o*0], own, o, um, moved); both = g.T.send(um)[own, g.tx[o]]*g.T.receive(um)[own, g.rx[o]]; P = (both-1)*g.X[q]+g.X[q] if moved is None else both*(g.moves.X[q]+g.moves.healthy(g, key[o*0], q, moved[own, g.tx[o]], moved[own, g.rx[o]])); rest = there-P.sum(1); k = self.w.thicker(n['thickness']/THICK); f, c = self.w.ways(self.a, self.b, None, n['edges']); t = -float(n['direction'])*c
        return there, new, torch.stack([self.w.change(P[:, 0], 0., k, f, t), self.w.change(P[:, 1], 1., k, f, t), self.w.change(rest, .5, k, f, t)], 1)

    def __call__(self, who, own, option, x, damaged=True):
        import torch
        if not self.sizes: return self.plain(who, own, option, x, damaged)
        if len(who) != 1 or not damaged: raise ValueError('one damaged plate at a time')
        g, p = self.g, int(who[0]); q = g.pair[option]; name = self.p.ids[p]; key = self.p.key[who]; N = self.numbers(name); (ut, uh), (mt, mh) = x['glue'], (tuple(v['position'] for v in (x['new'], x['old'])) if x['exact'] else (None, None)); o = self.first; zero = 0*o
        there, new, mine = self.healthy(key, ut, mt, N['tested']); mine = mine.sum(1); other = self.healthy(key, uh, mh, N['healthy'])[2].sum(1); i, a, b = g.pair[o], g.tx[o], g.rx[o]; H = g.H[key[zero], i]; D = g.defect_response(who[zero], zero, o, ut, H, new); s, r = g.T.send(ut)[zero, a][:, :, None], g.T.receive(ut)[zero, b][:, None]
        n = N['tested']; k = self.w.thicker(n['thickness']/THICK); holes = self.p.defects[p]; f, c = self.w.ways(self.a, self.b, holes, n['edges']); t = -float(n['direction'])*c; xy = torch.tensor(np.asarray(holes)[:, :2], dtype=torch.float32, device=self.p.d); l1, l2 = (torch.cdist(v, xy) for v in (self.a, self.b)); part = (l2/(l1+l2)*(1/(l1*l2))).sum(1)/(1/(l1*l2)).sum(1)          # share of the way after the hole
        for m in (0, 1):
            for j in (0, 1):
                P = g.window*s[:, m, 0]*r[:, 0, j]*g.G[who[zero], (2*a+m)*16+2*b+j]
                share = torch.full_like(part, float(m)) if m == j else part if m == 0 else 1-part; near = (share*4).round()/4
                for v in near.unique().tolist(): w = near == v; D[w] += self.w.change(P[w], v, k, f[w], t[w])-P[w]
        # the healthy wave that the hole throws back at the driven PZT uses the unchanged healthy signal (small)
        cross = lambda n: self.burst[option]*torch.tensor(n['crosstalk'], dtype=torch.float32, device=self.p.d)[q][:, None]; B = lambda y: g.bursts(y[q], option)
        return B(mine)+cross(N['tested']), B(D), B(other)+cross(N['healthy'])


# ---------------------------------------------------------------- the check
def summary(rows, plates):
    """Per condition and number of recordings, for some of the plates; compared with no extra difference, plate by plate."""
    from .benchmarks import shallow
    from .investigate import boot
    hard = lambda d: shallow(d) and abs(d[2]-20) < .5; groups = {'all': (lambda D: True, lambda d: True), '20x0.75': (lambda D: any(map(hard, D)), hard), 'two-hole plates': (lambda D: len(D) == 2, lambda d: True)}; out = {}
    for g, (which, want) in groups.items():
        for c in COUNTS:
            T = {}
            for r in rows:
                if r['count'] != c or not which(r['defects']): continue
                e = [v for v, d in zip(r['each'], r['defects']) if want(d)]; T.setdefault(r['condition'], {}).setdefault(r['plate'], []).append([len(e), sum(v is not None for v in e), int(r['facts'][2]), sum(v[0] for v in e if v), sum(bool(v) for v in e), r['score'], r['left_over']])
            if not T: continue
            base = {p: np.mean(v, 0) for p, v in T['no extra difference'].items()}
            for k, t in T.items():
                ids = sorted(t); A = np.array([np.mean(t[p], 0) for p in ids]); B = np.array([base[p] for p in ids]); pos = lambda M: float(M[:, 3].sum()/max(M[:, 4].sum(), 1e-9)); d1 = boot(100*(A[:, 1]-B[:, 1]), A[:, 0]); d2 = boot(100*(A[:, 2]-B[:, 2])); out.setdefault(g, {}).setdefault(k, {})[c] = dict(plates=len(ids), holes=int(A[:, 0].sum()), found=float(100*A[:, 1].sum()/A[:, 0].sum()), false_per_100=float(100*A[:, 2].mean()), position_mm=pos(A), score=float(A[:, 5].mean()), left_over=float(A[:, 6].mean()), found_change=[float(v) for v in d1], false_change=[float(v) for v in d2], position_change=pos(A)-pos(B), matters=bool(c == 35 and (d1[0] <= -MATTERS+1e-9 or d2[0] >= MATTERS-1e-9)))
    return out


def main(dataset=None, W=None, model=None, results=None, plates=None, settings=None):
    import torch

    from . import score
    from .core import Guard, load_settings, places
    from .fit import load_model
    from .longer import spent
    from .store import Pool, Store
    s = settings or load_settings(); at = places(s); W = Path(W or at['work']/'plates-work'); R = Path(results or at['work']/'results'); K = W/'real_differences'; K.mkdir(parents=True, exist_ok=True); O = R/'real_differences'; O.mkdir(parents=True, exist_ok=True); ledger = R/'gpu_ledger.jsonl'; before = spent(ledger, TASK); t0 = time.time(); hours = lambda: before+(time.time()-t0)/3600
    with Guard(s, TASK, ledger) as g:
        net, prep, meta = load_model(model or W/'reconstruction.pt'); used = meta['settings']; used['limits'] = s['limits']; S = Store(dataset or at['dataset']); n = S.part('reconstruction_checking')[:plates]; w = Waves(); rows = []
        for j in range(0, len(n), 35):
            P = Pool(S, n[j:j+35], len(n[j:j+35])); P.signals = d = Different(P, w)
            for name, sizes in CONDITIONS.items():
                f = K/f'{name.replace(", ", "_").replace(" ", "_")}-{j}.json'
                if not f.exists():
                    if hours() > LIMIT: raise SystemExit(f'STOPPED: {hours():.2f} of {LIMIT} hours used')
                    d.sizes = sizes; t1 = time.time(); save_json(f, [dict(r, condition=name) for r in score.judge([net], prep, P, used, ('real life',), COUNTS, ('all',), DRAWS, g)]); print(f'{name}, plates {j+1}-{j+len(P)}: {time.time()-t1:.0f} s; {hours():.2f} of {LIMIT} hours', flush=True)
                rows += json.loads(f.read_text())
    out = summary(rows, None); save_json(O/'scans.json', rows); save_json(O/'summary.json', out); print(f'ALL DONE, {spent(ledger, TASK):.2f} of {LIMIT} GPU hours', flush=True); return rows, out


if __name__ == '__main__': main()
