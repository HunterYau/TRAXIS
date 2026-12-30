"""The adaptive AI with the final reconstruction AI (user, 2026-12-29). Plan and all rules, committed before any code: rehearsal/REPORT.md, Later work 32.

  python -B -u -m reconstruction_ai.large.adaptive_final          (in tmux; given again, it continues; progress: TRAXIS-ai/logs/varied_5/state.txt)

timing, choose (uncertainty rule and new fixed list), first (the existing adaptive AI and all opponents on the 52 checking plates; decides the main opponent), labels, train (three seeds), second (the new
adaptive AI on the same draws), decide, longer (the new list up to 70), report (benchmarks, tables, graphs). Every step is a new process. The final test is final_run.py and is never started from here."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from .core import CFG, FREQ, OPT, digest, now, places, read_json, save_json, seed_of
from .honest import Honest
from .retrain import End, NONE, condition, every, one

MODEL_SHA = 'b84d02d54ad8fa878f76fa51b0f5d79323e574189a101dfaa1bb144b0a3d55d1'          # the fine-tuned AI: final
ALL = 26.; MAIN, MEDIUM = 'all small', 'all medium'; CONDITIONS = (MAIN, NONE, MEDIUM); DRAWS, LIST_DRAWS, SEEDS, CHECKING, TUNED = 5, 3, (0, 1, 2), 52, 102; PRACTISED, LONG = 30, 70; PASSES = (4, 8); SPARE = .5          # SPARE: hours kept for tests and the trial of the final test
OLD, NEW, RULE, EXISTING, TRAINED = 'old fixed list', 'new fixed list', 'uncertainty rule', 'existing adaptive AI', 'new adaptive AI'; LISTS = (OLD, NEW); SAFE = 1.15


# ---------------------------------------------------------------- rules, only arithmetic
def average(rows, n=PRACTISED):
    """Average score over the first n recordings: draws inside each plate first, then the plates."""
    by = {}; [by.setdefault(r['plate'], []).append(float(np.mean(r['score'][:n]))) for r in rows]; return float(np.mean([np.mean(v) for v in by.values()]))


def complete(rows, plates=CHECKING, draws=DRAWS, steps=PRACTISED):
    """Exactly one scan per plate and draw, long enough, with valid numbers; otherwise nothing is decided."""
    ids = {(r['plate'], r['repeat']) for r in rows}
    if len(rows) != plates*draws or len(ids) != len(rows) or len({p for p, _ in ids}) != plates: raise End(f'{len(rows)} scans of {len({p for p, _ in ids})} plates instead of {plates} plates with {draws} draws')
    if any(len(r['score']) < steps or not np.isfinite(r['score']).all() for r in rows): raise End('a scan is too short or has invalid numbers')
    return rows


def main_opponent(scores): return max(LISTS, key=lambda k: (scores[k], k == OLD))          # equal: the old one


def choose_version(existing, trained): return TRAINED if trained > existing else EXISTING


def passes_that_fit(used, each, rest): return min(PASSES[1], int((ALL-used-rest)/each+1e-9))


def renamed(rows, opponent, chosen):
    """The names that benchmarks.py knows. Methods that are not compared are left out."""
    from .benchmarks import SECOND
    names = {'random': 'random', RULE: RULE, opponent: 'fixed list', next(k for k in LISTS if k != opponent): SECOND, chosen: 'adaptive AI'}; return [dict(r, method=names[r['method']], score=r['score'][:PRACTISED], steps=r['steps'][:PRACTISED]) for r in rows if r['method'] in names]


def strict(rows, counts=(10, 20, 30, 50, 70)):
    """The user's strict targets after so many recordings -> {condition and senders: {method: {recordings: groups}}}. Counts that not all scans of a method reached are left out."""
    from .safeguard import groups, of_step
    out = {}
    for r in dict.fromkeys((r['condition'], r['senders'], r['method']) for r in rows):
        R = [q for q in rows if (q['condition'], q['senders'], q['method']) == r]
        for n in counts:
            if all(len(q['steps']) >= n for q in R): out.setdefault(f'{r[0]}, senders {r[1]}', {}).setdefault(r[2], {})[str(n)] = groups([dict(plate=q['plate'], defects=q['defects'], each=q['steps'][n-1]['each'], step=q['steps'][n-1]) for q in R], lambda q: of_step(q['defects'], q['step']))
    return out


class Final(Honest):
    sha, eight = MODEL_SHA, False          # eight: every map is the average of eight views (views.py)
    draws, tuned, tries, list_draws, steps, long, checking, epochs, strict = DRAWS, TUNED, 12, LIST_DRAWS, PRACTISED, LONG, CHECKING, None, True

    def __init__(self, **k):
        from .core import load_settings
        s = k.pop('s', None) or load_settings(); at = places(s)['work']; k.setdefault('home', at/'varied_5'); k.setdefault('logs', at/'logs/varied_5'); super().__init__(s=s, **k); self.model = at/'varied_4/work/reconstruction_tuned.pt'; self.A = self.W/'adaptive'; self.before = self.old/'adaptive_real_life'; self.first_round = self.old/'adaptive/tables.json'

    # ---------------------------------------------------------------- shared
    def setup(self, g, folder=None, passes=PASSES[1]):
        import torch

        from . import adaptive as ad
        from .fit import digest_of
        if digest_of(self.model) != self.sha: raise End('the reconstruction AI is not the final one')
        s = json.loads(torch.load(self.model, map_location='cpu', weights_only=True)['settings']); s['adaptive'] = dict(self.s['adaptive'], folder='adaptive', conditions='real life', main_opponent=None, version='seed 0', seeds=list(SEEDS), passes=passes, draws=self.draws, measurements=self.steps); s['limits'] = self.s['limits']
        d = s['differences']; assert s['preparation']['version'] == 3 and d['on'] and d['mix'] == [.5, .35, .15] and d['small_without'] == .5 and s['adaptive']['real_life_share'] == s['C']['share_of_examples'] == .6 and s['adaptive']['hidden_healthy_scan'] == s['every_example']['hidden_healthy_scan'] == .15 and s['adaptive']['noise_versions'] >= 3*passes          # the mix of the fine-tuning
        u = ad.Setup(self.dataset, [self.model], s, folder or self.A, g, self.R); u.differences = condition(MAIN, self.s['differences'])
        if self.eight: from .views import views; u.link.models = views(*u.link.models)
        return u

    def existing(self, u):
        """The adaptive AI of the second round with its own rule and tables, but with the maps of the final reconstruction AI."""
        from adaptive_ai import selector as Sel
        t = read_json(self.before/'tables.json'); z, meta = Sel.load(self.before/'selector.pt', u.geometry(t['rule'], t['sensitivity']))
        if meta['tables'] != digest(t['rule'], t['sensitivity']) or meta['seed'] != 0: raise End('the existing adaptive AI does not fit its tables')
        return z

    def fixed_lists(self):
        """{name: order of recordings}, as far as they are chosen. The old one was continued to 70 on 2026-12-28."""
        old = read_json(self.first_round)['fixed_list']; f = self.old.parent/'results/adaptive_real_life/up_to_70/lists.json'; more = read_json(f)['old'] if f.exists() else old; longer = self.A/'list_to_70.json'; new = read_json(self.A/'tables.json')['fixed_list'] if (self.A/'tables.json').exists() else []; new70 = read_json(longer)['list'] if longer.exists() else new
        if more[:len(old)] != old or new70[:len(new)] != new: raise End('the first recordings of a list changed')
        return {OLD: more, NEW: new70}

    def play(self, u, name, policy, cond, mode, steps, folder):
        """One method on all checking plates and draws; finished draws are kept."""
        from . import adaptive as ad
        if not hasattr(self, 'P'): self.P = u.pool('adaptive_checking'); self.idx = [i for i, d in enumerate(self.P.defects) if len(d)]; self.benches = {}
        folder.mkdir(parents=True, exist_ok=True); out = []
        for d in range(self.draws):
            f = folder/f"{name}-{cond}-{mode}-{steps}-{d}.json".replace(' ', '_')
            if not f.exists():
                if (cond, d) not in self.benches: self.benches = {(cond, d): ad.Bench(u.link, self.P, self.idx, case='real life', draw=d, differences=condition(cond, self.s['differences']))}
                b = self.benches[cond, d]; save_json(f, [dict(plate=q['plate'], method=name, condition=cond, senders=mode, repeat=d, damaged=True, score=q['score'], steps=q['steps'], defects=q['defects'], recordings=[int(o) for o in q['recordings']]) for v in ad.groups(SimpleNamespace(available=b.have), range(len(self.idx))) for q in ad.run(b, v, policy, steps, mode, d, u.g, name)])
            out += read_json(f)
        print(f'{name}, {cond}, senders {mode}, {steps} recordings: {average(out):.3f} over the first {self.steps}', flush=True); return out

    # ---------------------------------------------------------------- the steps
    def timing(self):
        """Seconds of small parts, adaptive training plates only; no scores are shown."""
        import time

        from . import adaptive as ad
        with self.work('adaptive timing') as g:
            T = self.W/'timing'; T.mkdir(parents=True, exist_ok=True); u = self.setup(g, T); t = read_json(self.before/'tables.json'); save_json(u.tables, dict(t, reconstruction_ai=u.link.stamp)); r = ad.speed(u, 2, 10); A = u.pool('adaptive_training'); can = [i for i, d in enumerate(A.defects) if len(d)][:6]; b = ad.Bench(u.link, A, can, case=u.main, draw='timing', differences=u.differences); full = list(range(len(can))); ok = b.have[full].all(0).cpu().numpy(); truth = [ad.SmoothTruth(CFG, d, 'cuda') for d in b.defects]; each = {}
            for n in (0, 10, 29, 50, 69): s = ad.Scans(b, full); h = t['fixed_list']+[o for o in np.flatnonzero(ok).tolist() if o not in t['fixed_list']]; [s.acquire([o]*len(full)) for o in h[:n]]; s.maps(); t0 = time.time(); ad.next_best(s, truth, ok, list(h[:n])); each[n] = (time.time()-t0)/len(full)
        at = lambda n: float(np.interp(n, list(each), list(each.values()))); L = r['labels']; files = sum(L['files_per_pass'].values()); label = sum(q['seconds']/q['files']*L['files_per_pass'][k] for k, q in L['each'].items())/3600; scan = r['seconds_per_scan']; points = r['sample_points_per_file']*files
        h = dict(choose=(self.tuned*self.list_draws*sum(at(n) for n in range(30))+self.tries*self.tuned*self.list_draws*scan['all'])/3600, list_to_70=self.tuned*sum(at(n) for n in range(30, 70))/3600, label_pass=label, train_seed=lambda p: (60*points*p/64*r['seconds_per_training_step']+(16+4)*self.checking*(scan['all']+scan['P1P2']))/3600)
        plays = self.checking*self.draws*scan['all']/3600; long = plays*(70/30)**1.5; h.update(first=4*long+plays+2*5*plays+5*plays, second=long+2*plays+plays+2*plays, train_seed=h['train_seed'](PASSES[1])); return dict(hours={k: v*SAFE for k, v in h.items()}, measured=r, seconds_per_next_recording=each, label_files_per_pass=files)

    def choose(self):
        """The uncertainty rule and the new fixed list, as in adaptive.prepare, but every plate with several random draws. Saved after every step."""
        import torch

        from . import adaptive as ad
        with self.work('adaptive choose') as g:
            u = self.setup(g); A = u.pool('adaptive_training'); sens = u.sensitivity(A); k = min(20, len(A)); part = self.A/'choosing.json'; self.A.mkdir(parents=True, exist_ok=True); z = read_json(part) if part.exists() else dict(tried=[], chosen=[])
            b = ad.Bench(u.link, A, range(k), case=u.main, draw='level', differences=u.differences); s = ad.Scans(b, range(k)); rng = np.random.default_rng(0); s.good = [sorted(rng.permutation(np.flatnonzero(h))[:35].tolist()) for h in b.have.cpu().numpy()]; s.maps(); f = torch.tensor(FREQ, device='cuda'); lev = [float(s.seen[:, f == q, 0][s.seen[:, f == q, 0] > 0].mean()) for q in range(5)]
            most = int(A.available.sum(1).max()); can = [i for i, d in enumerate(A.defects) if len(d) and int(A.available[i].sum()) == most]; idx = [can[j] for j in ad.balanced([A.defects[i] for i in can], self.tuned)]; at = [i for _ in range(self.list_draws) for i in idx]; bench = ad.Bench(u.link, A, at, case=u.main, draw=[f'list {d}' for d in range(self.list_draws) for _ in idx], differences=u.differences); full = list(range(len(at))); rng = np.random.default_rng(seed_of('rule search')); T = [dict(u.c['rule'])]; base = u.c['rule']
            print(f'rule and new fixed list: {len(idx)} adaptive training plates, {len(at)} scans', flush=True)
            while len(T) < self.tries: T.append(dict(look_mm=float(rng.choice([40, 100, 150, 250])), focus=float(rng.choice([1, 2, 4, 6])), novelty=float(rng.choice([2, 4, 8, 16])), novelty_power=float(rng.choice([1, 2, 4, 6]))))          # the same tries as before
            G = ad.groups(SimpleNamespace(available=bench.have), full)
            for t in T[len(z['tried']):]: geo = u.geometry(t, sens); z['tried'].append(dict(t, score=ad.mean_score([r for q in G for r in ad.run(bench, q, ad.Rule(geo), self.steps, guard=g)]))); save_json(part, z); print(z['tried'][-1], flush=True)
            best = max(z['tried'], key=lambda r: r['score']); ok = bench.have[full].all(0).cpu().numpy(); s = ad.Scans(bench, full); truth = [ad.SmoothTruth(CFG, d, 'cuda') for d in bench.defects]; chosen = z['chosen']; [s.acquire([o]*len(full)) for o in chosen]
            while len(chosen) < min(self.steps, len(set(OPT.und[ok].tolist()))): chosen.append(ad.next_best(s, truth, ok, chosen)); s.acquire([chosen[-1]]*len(full)); save_json(part, z); g.check(); print(f'new list, {len(chosen)}: {OPT.name(chosen[-1])}', flush=True)
            if len(set(chosen)) != len(chosen) or not all(np.isfinite(r['score']) for r in z['tried']): raise End('the new list or the rule has invalid numbers')
            save_json(u.tables, dict(reconstruction_ai=u.link.stamp, rule={k: best[k] for k in base}, tried=z['tried'], fixed_list=chosen, fixed_list_names=[OPT.name(o) for o in chosen], sensitivity=sens, change_level=lev, chosen_on='adaptive training plates', conditions=u.main, differences=MAIN, draws_per_plate=self.list_draws, plates=[A.ids[i] for i in idx], holes=[A.defects[i].tolist() for i in idx], made=now()))
        return read_json(u.tables)

    def opponents(self, u):
        from . import adaptive as ad
        t, geo = u.load(); L = self.fixed_lists(); lists = {k: ad.FixedList(OPT, [[o] for o in v]) for k, v in L.items()}; return dict({'random': ad.Random(OPT, False), RULE: ad.Rule(geo)}, **lists), {k: len(v) for k, v in L.items()}

    def compare_first(self):
        with self.work('adaptive first comparison') as g:
            u = self.setup(g); M, length = self.opponents(u); M[EXISTING] = self.existing(u); F = self.W/'scans'; rows = []
            for name, p in M.items(): rows += self.play(u, name, p, MAIN, 'all', self.long if length.get(name, self.long) >= self.long else self.steps, F)
            for cond, mode in ((NONE, 'all'), (MEDIUM, 'all'), (MAIN, 'P1P2')): [rows.extend(self.play(u, n, p, cond, mode, self.steps, F)) for n, p in M.items()]
        save_json(self.R/'first_scans.json', rows); S = {n: average(complete([r for r in rows if (r['method'], r['condition'], r['senders']) == (n, MAIN, 'all')], self.checking, self.draws, self.steps), self.steps) for n in M}; return dict(scores=S, main_opponent=main_opponent(S), lists=self.fixed_lists())

    def labels(self, passes):
        from . import adaptive as ad
        with self.work('adaptive labels') as g: r = ad.labels(self.setup(g, passes=passes))
        return dict(r, passes=passes, **self.check_labels(passes))

    def check_labels(self, passes):
        """Every plate once per pass and behaviour, always with another random version, and the mix that was planned."""
        import torch
        F = sorted((self.A/'labels').glob('*.pt')); seen = {}; real = scans = hidden = 0; S = self.store(); training = {S.plates[i]['id'] for i in S.part('adaptive_training')}
        for f in F:
            z = torch.load(f, weights_only=True, mmap=True); b = len(set(z['plate'])); hidden += not z['healthy']; scans += b; real += int(z['real_life'][:b].sum()); [seen.setdefault(p, []).append(z['version']) for p in z['plate'][:b]]
            if not all(bool(torch.isfinite(z[k]).all()) for k in ('gain', 'facts', 'globals', 'image', 'base')): raise End(f'labels: invalid numbers in {f.name}')
        if set(seen) != training: raise End(f'labels: {len(seen)} plates instead of the {len(training)} adaptive training plates')
        if any(len(v) != 3*passes or len(set(v)) != len(v) for v in seen.values()): raise End('labels: a plate was not used with a new random version every time')
        a, h = real/scans, hidden/len(F); wide = lambda p, n: 4*(p*(1-p)/n)**.5
        if self.strict and (abs(a-.6) > wide(.6, scans) or abs(h-.15) > wide(.15, len(F))): raise End(f'labels: wrong mix: {a:.1%} with real-life effects, {h:.1%} without a healthy scan')
        return dict(plates=len(seen), versions_of_every_plate=3*passes, scans=scans, with_real_life_effects=a, files_without_healthy_scan=h)

    def seed(self, k):
        from . import adaptive as ad
        with self.work(f'adaptive train seed {k}') as g: u = self.setup(g); ad.train(u, ad.name_of(k), k, self.epochs)
        z = read_json(self.R/f'adaptive_{ad.name_of(k)}.json'); v = [h['loss'] for h in z['history'] if h['epoch']]+[h['checking_score'] for h in z['history'] if 'checking_score' in h]+list(z['strengths_tried'].values())
        if not np.isfinite(v).all(): raise End(f'training with seed {k}: invalid numbers')
        return dict(epochs=z['history'][-1]['epoch'], strength=z['strength'], tried=z['strengths_tried'])

    def compare_second(self):
        from . import adaptive as ad
        with self.work('adaptive second comparison') as g:
            u = self.setup(g); F = self.W/'scans'; P = {k: ad.policies(u, ad.name_of(k))['adaptive AI'] for k in SEEDS}; rows = self.play(u, TRAINED, P[0], MAIN, 'all', self.long, F)
            for cond, mode in ((NONE, 'all'), (MEDIUM, 'all'), (MAIN, 'P1P2')): rows += self.play(u, TRAINED, P[0], cond, mode, self.steps, F)
            for k in SEEDS[1:]: rows += self.play(u, f'{TRAINED}, seed {k}', P[k], MAIN, 'all', self.steps, F)
        save_json(self.R/'second_scans.json', rows); pick = lambda n: average(complete([r for r in rows if (r['method'], r['condition'], r['senders']) == (n, MAIN, 'all')], self.checking, self.draws, self.steps), self.steps); return dict(score=pick(TRAINED), other_seeds={str(k): pick(f'{TRAINED}, seed {k}') for k in SEEDS[1:]})

    def longer(self, hours):
        """Continues the new list from 31 to 70, one draw per plate, and plays it."""
        from . import adaptive as ad
        out = self.A/'list_to_70.json'
        with self.work('adaptive list to 70') as g:
            u = self.setup(g); t = u.load()[0]; part = self.A/'list_to_70.part.json'
            if not out.exists():
                A = u.pool('adaptive_training'); b = ad.Bench(u.link, A, [A.ids.index(i) for i in t['plates']], case=u.main, draw='list 0', differences=u.differences); full = list(range(len(b.ids))); ok = b.have[full].all(0).cpu().numpy(); s = ad.Scans(b, full); truth = [ad.SmoothTruth(CFG, d, 'cuda') for d in b.defects]; L = read_json(part) if part.exists() else list(t['fixed_list']); [s.acquire([o]*len(full)) for o in L]
                while len(L) < self.long: L.append(ad.next_best(s, truth, ok, L)); s.acquire([L[-1]]*len(full)); save_json(part, L); g.check(); print(f'new list: {len(L)} of {self.long}', flush=True)
                save_json(out, dict(list=L, first=len(t['fixed_list']), plates=b.ids, draws_per_plate=1, made=now()))
            rows = self.play(u, NEW, ad.FixedList(OPT, [[o] for o in self.fixed_lists()[NEW]]), MAIN, 'all', self.long, self.W/'scans')
        save_json(self.R/'longer_scans.json', rows); return dict(length=self.long)

    def report(self, opponent, chosen):
        from . import benchmarks
        from .longer import make
        rows = [r for f in ('first', 'second') for r in read_json(self.R/f'{f}_scans.json')]; out = {}
        for cond, mode in ((MAIN, 'all'), (NONE, 'all'), (MEDIUM, 'all'), (MAIN, 'P1P2')):
            q = [r for r in rows if (r['condition'], r['senders']) == (cond, mode)]; v = out[f'{cond}, senders {mode}'] = {}
            for name in (EXISTING, TRAINED): v[name] = benchmarks.report(renamed(q, opponent, name)); benchmarks.show(v[name], f"{cond}, senders {mode}: {name}{' (chosen)' if name == chosen else ''} against the {opponent}")
        seeds = {str(k): benchmarks.report(renamed([r for r in rows if (r['condition'], r['senders']) == (MAIN, 'all')], opponent, f'{TRAINED}, seed {k}')) for k in SEEDS[1:]}; more = self.R/'longer_scans.json'; long = [r for r in rows if (r['condition'], r['senders']) == (MAIN, 'all') and r['method'] in ('random', OLD, RULE, chosen)]+(read_json(more) if more.exists() else [r for r in rows if (r['condition'], r['senders'], r['method']) == (MAIN, 'all', NEW)])
        says = make([dict(r, method={chosen: 'adaptive AI'}.get(r['method'], r['method'])) for r in long], self.R/'up_to_70', conditions='real-life effects and small differences between the plates', lists=' Numbers 31 to 70 of both fixed lists were added on adaptive training plates.')
        both = [r for r in rows if not (r['method'] == NEW and more.exists() and (r['condition'], r['senders']) == (MAIN, 'all'))]+(read_json(more) if more.exists() else []); return dict(main_opponent=opponent, chosen=chosen, benchmarks=out, other_seeds=seeds, lead=says, strict_targets=strict(both))

    # ---------------------------------------------------------------- one after the other
    def run(self):
        h = self.step('timing', self.timing)['hours']; self.say('timing, hours with 15% on top: '+', '.join(f'{k} {v:.2f}' for k, v in h.items()), True)
        t = self.step('chosen_tables', self.choose); self.say(f"rule {t['rule']}; new fixed list of {len(t['fixed_list'])} recordings", True)
        a = self.step('first_comparison', self.compare_first); S = a['scores']; self.say('first comparison, average score over 30 recordings: '+', '.join(f'{k} {v:.4f}' for k, v in S.items())+f"; main opponent: {a['main_opponent']}", True); f = self.R/'passes.json'
        if not f.exists():
            rest = 3*h['train_seed']+h['second']+SPARE; n = passes_that_fit(self.hours(), h['label_pass'], rest); save_json(f, dict(passes=n, used=self.hours(), kept_for_the_rest=rest, hours_per_pass=h['label_pass'], made=now()))
        n = read_json(f)['passes']; self.say(f'labels: {n} passes', True)
        if n < PASSES[0]: raise End(f'only {n} passes fit into {ALL:g} GPU hours, at least {PASSES[0]} are needed')
        self.step('labels', lambda: self.labels(n))
        for k in SEEDS: self.step(f'training_seed_{k}', lambda: self.seed(k))
        b = self.step('second_comparison', self.compare_second); chosen = choose_version(S[EXISTING], b['score']); self.say(f"new adaptive AI {b['score']:.4f} (seeds 1, 2: {', '.join(f'{v:.4f}' for v in b['other_seeds'].values())}), existing one {S[EXISTING]:.4f}: {chosen} is used", True); f = self.R/'choice.json'
        if not f.exists(): save_json(f, dict(chosen=chosen, main_opponent=a['main_opponent'], scores=dict(S, **{TRAINED: b['score']}), reconstruction_ai=str(self.model), sha256=MODEL_SHA, made=now()))
        if not (self.R/'list_to_70.json').exists() and self.hours()+h['list_to_70']+SPARE > ALL: self.say(f"the new list stays at {self.steps}: {h['list_to_70']:.2f} more hours don't fit", True)
        else: self.step('list_to_70', lambda: self.longer(h))
        r = self.step('report', lambda: self.report(a['main_opponent'], chosen)); v = r['benchmarks'][f'{MAIN}, senders all'][chosen]; d = v['groups']['all plates']['adaptive_AI_minus_fixed_list']; self.say(f"{chosen} minus {a['main_opponent']}: {d['difference']:+.4f} ({d['low']:+.4f} to {d['high']:+.4f}), {v['verdict']}"); self.say(f'ALL DONE, {self.hours():.2f} of {ALL:g} GPU hours used')


if __name__ == '__main__':
    if sys.argv[1:] == ['one']: sys.exit(one(Final(apart=True)))
    p = Final(); p.say(f'PLAN START ({p.hours():.2f} of {ALL:g} GPU hours used)'); sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.adaptive_final', 'one']))
