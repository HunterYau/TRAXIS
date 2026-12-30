"""The one final test of the night of 2026-12-30, for the version chosen by night.py. Conditions and rules, committed before: rehearsal/REPORT.md, Later work 36. It works once.

  python -B -u -m reconstruction_ai.large.night_final test | report          (started by logs/varied_8/night.sh; after a crash the same command continues with the same random numbers)

The same tests as final_run.py, but saved after every plate (adaptive part: after every group of up to 10 plates, which are measured side by side), for the 239 plates and, apart from them, for the 39 plates with unseen hole sizes.
More than there: 35 and 70 recordings on 500 healthy scans without, with small and medium differences. No result is shown before everything is finished. The verdict comes from the 239 plates only."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from .adaptive_final import CONDITIONS, EXISTING, MAIN, MEDIUM, NEW, NONE, OLD, RULE, average, renamed, strict
from .core import digest, now, places, read_json, save_json
from .extra import PATTERN, errors_by_count, summary, within
from .final_run import FIRST, LEVELS, MANY, PART, Test, measurable
from .fit import digest_of
from .repeat import own_places
from .retrain import AGAIN, End, condition, every
from .tune_plan import exact

UNSEEN = 'unseen sizes'; HEALTHY, NIGHT = 500, 'final test night'; COUNTS = (10, 35, 70); EVERY = (3, *COUNTS); CODE = Path(__file__).parents[2]; RESERVE = 1.15


def code_stamp():
    """Checksum of all programs that can change a result; the limit of the GPU hours is left out."""
    from .final_run import fingerprint
    F = [f for d in ('reconstruction_ai', 'adaptive_ai', 'plate_recordings') for f in sorted((CODE/d).rglob('*.py')) if 'tests' not in f.parts]; return digest([(str(f.relative_to(CODE)), digest_of(f)) for f in F], fingerprint('settings', Path(__file__).with_name('settings.json')))


class NightTest(Test):
    """version: dict(name, model, sha256, eight, tables folder) from night.py. part: final_test, UNSEEN, or adaptive_training with plates (only to try the program)."""
    def __init__(self, version, part=PART, out=None, plates=None, ready=None, **k):
        super().__init__(part='adaptive_training' if part == UNSEEN else part, out=out, plates=plates, **k); at = places(self.s)['work']; self.part = part; self.version = version; self.model, self.sha, self.eight, self.A = Path(version['model']), version['sha256'], version['eight'], Path(version['tables'])
        self.ready = Path(ready or self.out.parent/'final_test_ready.json'); self.unseen = at/'plates-unseen'; self.count = self.s['unseen_sizes']['count']; self.finished = self.out/'finished.json'; self.opened = self.out/'opened.json'; self.once = self.old/'final_test_opened.json'; self.scans_healthy = HEALTHY

    # ---------------------------------------------------------------- what is tested
    def files(self):
        F = dict(reconstruction_ai=self.model, tables=self.A/'tables.json', longer_list=self.A/'list_to_70.json', first_round=self.first_round, choice=self.R/'choice.json', adaptive_ai=self.before/'selector.pt', its_tables=self.before/'tables.json', das=self.das, pattern=self.pattern); D = Path(self.dataset)
        F.update({f'main plates, {n}': D/n for n in ('split.json', 'plates.jsonl', 'glue_fixed.json')}, **{f'unseen plates, {n}': self.unseen/n for n in ('plates.jsonl', 'glue_fixed.json')}); return F

    def freeze(self):
        c = read_json(self.R/'choice.json')
        if self.ready.exists(): return read_json(self.ready)
        if c['chosen'] != EXISTING or c['main_opponent'] != OLD: raise End('another adaptive AI or main opponent than planned')
        save_json(self.ready, dict(what='files, lists and programs of the final test', version=self.version, adaptive_ai=EXISTING, main_opponent=OLD, second_opponent=NEW, main_condition=MAIN, files={k: dict(file=str(f), sha256=digest_of(f)) for k, f in self.files().items()}, code=code_stamp(), lists={k: v[:30] for k, v in self.fixed_lists().items()}, draws=self.draws, healthy_scans=self.scans_healthy, made=now())); return read_json(self.ready)

    def check(self):
        """Stops if a file, a list or a program is not the frozen one. A repair that can't change results is allowed only with its reason in allowed_repairs.json."""
        if not self.ready.exists(): raise End('not frozen yet')
        z = read_json(self.ready); F = self.files(); wrong = [k for k, f in F.items() if not f.exists() or digest_of(f) != z['files'].get(k, {}).get('sha256')]+[k for k, v in self.fixed_lists().items() if v[:30] != z['lists'][k]]; r = self.ready.with_name('allowed_repairs.json'); code = code_stamp(); fine = {z['code'], *(read_json(r) if r.exists() else {})}
        if wrong or set(F) != set(z['files']) or z['version'] != self.version or z['draws'] != self.draws or z['healthy_scans'] != self.scans_healthy: raise End(f'changed or missing: {wrong or "version, draws or files"}')
        if code not in fine: raise End(f'the programs are not the frozen ones ({code})')
        return z

    # ---------------------------------------------------------------- the parts
    def kept(self, name, make):
        """One part, saved as soon as it is finished."""
        f = self.out/f'{name}.json'.replace(' ', '_').replace(',', '')
        if not f.exists(): f.parent.mkdir(parents=True, exist_ok=True); save_json(f, make())
        return read_json(f)

    def reconstruction(self, u):
        from .examples import CASES, STRESS, position_checks
        from .score import judge
        L, s, R = u.link, u.link.settings, self.s['differences']; other = (*(c for c in CASES if c != 'real life'), STRESS, *position_checks(s))
        for i in range(len(self.P)):
            for c in LEVELS: self.kept(f'plates/{c}/{i}', lambda: judge(L.models, L.prep, self.P, s, ('real life', *(other if c == NONE else ())), draws=2, guard=u.g, plates=[i], differences=condition(c, R)))
            self.kept(f'plates/many/{i}', lambda: judge(L.models, L.prep, self.P, s, ('real life',), MANY, ('all',), 2, u.g, plates=[i], differences=condition(MAIN, R)))

    def healthy(self, u):
        from .examples import HEALTHY_CASES, position_checks
        from .score import judge_healthy
        L, s, R = u.link, u.link.settings, self.s['differences']; which = 'final_test' if self.part == PART else 'checking'
        for c in LEVELS: self.kept(f'healthy/planned {c}', lambda: judge_healthy(L.models, L.prep, self.P, s, which, guard=u.g, cases=(*HEALTHY_CASES, *position_checks(s)) if c == NONE else ('real life',), differences=condition(c, R)))

    def more_healthy(self, u):
        from .score import judge_healthy
        L, s, R = u.link, u.link.settings, self.s['differences']; self.P.fixed = dict(self.P.fixed, healthy_scans=dict(self.P.fixed['healthy_scans'], **{f'{NIGHT} {k}': own_places(NIGHT, k, self.s) for k in range(self.scans_healthy)})); q = dict(s, healthy_scans=dict(s['healthy_scans'], **{NIGHT: self.scans_healthy}))
        for c in LEVELS[:3]: self.kept(f'healthy/more {c}', lambda: judge_healthy(L.models, L.prep, self.P, q, NIGHT, (35, 70), u.g, ('real life',), condition(c, R)))

    def methods(self, u):
        M, _ = self.opponents(u); M[EXISTING] = self.existing(u); return M

    def adaptive_scans(self, u):
        from . import adaptive as ad
        M = self.methods(u); self.plan = [*((c, 'all') for c in CONDITIONS), (MAIN, 'P1P2')]
        for cond in CONDITIONS:
            for d in range(self.draws):
                b = None; modes = [m for c, m in self.plan if c == cond]; G = ad.groups(SimpleNamespace(available=self.P.available[self.idx]), range(len(self.idx)))
                for mode in modes:
                    for name, p in M.items():
                        for g, v in enumerate(G):
                            def make():
                                nonlocal b
                                if b is None: b = ad.Bench(u.link, self.P, self.idx, case='real life', draw=d, differences=condition(cond, self.s['differences']))          # the same recordings for all methods
                                return [dict(plate=q['plate'], method=name, condition=cond, senders=mode, repeat=d, damaged=True, score=q['score'], steps=q['steps'], defects=q['defects'], recordings=[int(o) for o in q['recordings']]) for q in ad.run(b, v, p, self.steps, mode, d, u.g, name)]
                            self.kept(f'scans/{name}-{cond}-{mode}-{d}-{g}', make)

    def scans_of(self): return [r for f in sorted((self.out/'scans').glob('*.json')) for r in read_json(f)]

    def das_scans(self, u):
        from . import das
        L, R = u.link, self.s['differences']; s = L.settings; D = self.out/'das'; rows = self.scans_of(); which = 'final_test' if self.part == PART else 'checking'
        def keep(name, **more):
            f = D/f'{name}.pt'.replace(' ', '_')
            if not f.exists(): D.mkdir(exist_ok=True); das.save(f, das.scans(L.prep, self.P, s, guard=u.g, **more))
        O = {m: {(r['plate'], r['repeat']): r['recordings'] for r in rows if (r['method'], r['condition'], r['senders']) == (m, MAIN, 'all')} for m in ('random', OLD, PATTERN)}
        for i in range(len(self.P)):
            for c in LEVELS: keep(f'plates {c}~{i}', differences=condition(c, R), counts=(*COUNTS, *((280,) if c == MAIN else ())), draws=2, plates=[i])
            if i in self.idx: [keep(f'order {m}~{i}', differences=condition(MAIN, R), counts=[n for n in FIRST if n <= self.steps], draws=self.draws, orders=o, plates=[i]) for m, o in O.items()]
        if self.part != UNSEEN: [keep(f'healthy {c}~0', differences=condition(c, R), counts=COUNTS, healthy=(which, s['healthy_scans'][which])) for c in LEVELS]

    def go(self):
        """All recordings and maps, saved; shows no result."""
        from .store import Pool, Store
        if self.finished.exists(): return
        z = self.check(); stamp = digest(z); final = self.part in (PART, UNSEEN); self.out.mkdir(parents=True, exist_ok=True)
        if self.part == PART and self.done.exists(): raise End('the final test was already done')
        if self.opened.exists() and read_json(self.opened)['stamp'] != stamp: raise End('the test was opened with other files')
        exact()                                                       # after a crash the same numbers again, bit by bit
        with self.work(f'final test, {self.part}') as g:
            u = self.setup(g); self.methods(u)                          # stops here if something is missing, before the plates are opened
            if self.part == UNSEEN: S = Store(self.unseen); n = list(range(len(S))); assert len(n) == self.count and all(p['split'] == 'test' for p in S.plates); self.P = Pool(S, n, len(n))
            else: self.P = u.pool(self.part, final=self.part == PART)
            if self.some: n = [self.P.now[i] for i in self.some]; self.P = Pool(self.P.store, n, len(n))
            self.idx = [i for i, d in enumerate(self.P.defects) if len(d)]; self.benches = {}
            if not self.opened.exists(): save_json(self.opened, dict(opened=now(), stamp=stamp, plates=self.P.ids))
            if final and not self.once.exists(): save_json(self.once, dict(opened=now(), stamp=stamp, by='night_final.py'))
            self.say(f'{self.part}: {len(self.P)} plates, starts or continues'); T = {}
            for name, f in dict(reconstruction=self.reconstruction, adaptive=self.adaptive_scans, das=self.das_scans, **({} if self.part == UNSEEN else dict(healthy=self.healthy, more_healthy=self.more_healthy))).items(): t = g.elapsed(); f(u); T[name] = g.elapsed()-t; self.say(f'{self.part}: {name} finished, {T[name]:.0f} s')
        save_json(self.finished, dict(seconds=T, plates=len(self.P), damaged=len(self.idx), finished=now()))

    # ---------------------------------------------------------------- results, only from finished files
    def results(self):
        from . import benchmarks, das
        from .score import healthy_table, holes, shape_table, table
        from .store import Store
        if not self.finished.exists(): raise End(f'{self.part}: not finished')
        n = read_json(self.finished)['plates']; limits = self.s['trial']; new = Store(self.dataset).new_shapes(); every_ = lambda d: [r for f in sorted((self.out/'plates'/d.replace(' ', '_')).glob('*.json')) for r in read_json(f)]; rows = {c: measurable(every_(c)) for c in LEVELS}; many = every_('many'); by = lambda q: {str(k): summary([r for r in q if r['count'] == k]) for k in sorted({r['count'] for r in q})}; full = lambda c: [r for r in rows[c] if (r['case'], r['senders']) == ('real life', 'all') and r['defects']]
        def parts(q):
            out = {'all plates': by(q)}; [out.__setitem__(k, by([r for r in q if len(r['defects']) == m])) for k, m in (('one hole', 1), ('two holes', 2)) if any(len(r['defects']) == m for r in q)]; return out
        def sizes(q):
            out = {}
            for k in sorted({r['count'] for r in q}):
                for r in q:
                    if r['count'] == k:
                        for d, e in zip(r['defects'], r['each']): out.setdefault(f'{d[2]:g} x {d[3]:g}', {}).setdefault(str(k), []).append(e)
            mean = lambda E, j: float(np.mean([e[j] for e in E if e])) if any(E) else None; return {s: {k: dict(holes=len(E), found=100*float(np.mean([e is not None for e in E])), position=mean(E, 0), width=mean(E, 1), depth=mean(E, 2)) for k, E in v.items()} for s, v in sorted(out.items(), key=lambda v: [float(x) for x in v[0].split(' x ')])}
        for c in LEVELS:
            if len({r['plate'] for r in rows[c]}) != n or not np.isfinite([r['score'] for r in rows[c]]).all() or len(full(c)) != 2*len(EVERY)*len({r['plate'] for r in full(c)}): raise End(f'{self.part}, {c}: results are missing or invalid')
        out = dict(part=self.part, plates=n, version=self.version, reconstruction={c: dict(recordings=parts(full(c)), hole_sizes=sizes(full(c)), all_cases=dict(holes=holes(rows[c], limits), maps=table(rows[c], limits), known_and_new_shapes=shape_table(rows[c], *new, limits))) for c in LEVELS})
        q = [r for r in full(MAIN)+many if r['defects']]; out['all_recordings'] = dict(within(errors_by_count(q)), recordings=parts(q))
        S = self.scans_of(); A = out['adaptive'] = {}; self.plan = [*((c, 'all') for c in CONDITIONS), (MAIN, 'P1P2')]
        for cond, mode in self.plan:
            q = [r for r in S if (r['condition'], r['senders']) == (cond, mode)]; M = sorted({r['method'] for r in q}); ids = {r['plate'] for r in q}
            if any(len([r for r in q if r['method'] == m]) != len(ids)*self.draws for m in M) or len(M) != 6 or not all(np.isfinite(r['score']).all() for r in q): raise End(f'{self.part}, {cond}, {mode}: scans are missing or invalid')
            curve = lambda m: np.mean([np.mean([r['score'][:self.steps] for r in q if r['method'] == m and r['plate'] == p], 0) for p in sorted(ids)], 0).tolist() if len({len(r['score']) for r in q}) == 1 else None
            against = lambda m, name=EXISTING: benchmarks.report([dict(r, method={m: 'fixed list', name: 'adaptive AI'}[r['method']], score=r['score'][:30], steps=r['steps'][:30]) for r in q if r['method'] in (m, name)])
            v = A[f'{cond}, senders {mode}'] = dict(average={m: average([r for r in q if r['method'] == m], self.steps) for m in M}, curves={m: curve(m) for m in M}, strict_targets=strict([r for r in q], [k for k in (10, 20, 30) if k <= self.steps]))
            if len(ids) > 1 and self.steps >= 30: v.update(benchmarks=benchmarks.report(renamed(q, OLD, EXISTING)), adaptive_AI_against={m: {g: z['adaptive_AI_minus_fixed_list'] for g, z in against(m)['groups'].items() if 'adaptive_AI_minus_fixed_list' in z} for m in M if m != EXISTING})
        F = sorted((self.out/'das').glob('*.pt')); T = {}; [T.setdefault(k.split('~')[0], []).extend(r) for k, r in das.judge(F, self.das).items()]; pick = lambda *k: T['_'.join(k).replace(' ', '_')]
        out['das'] = dict(plates={c: parts([r for r in pick('plates', c) if r['defects']]) for c in LEVELS}, orders={m: by(pick('order', m)) for m in ('random', OLD, PATTERN)})
        if self.part != UNSEEN:
            false = lambda R: {str(k): 100*sum(r['false_defects'] if 'false_defects' in r else r['facts'][2] for r in q)/len(q) for k in sorted({r['count'] for r in R}) for q in [[r for r in R if r['count'] == k]]}; more = {c: read_json(self.out/f'healthy/more {c}.json'.replace(' ', '_')) for c in LEVELS[:3]}; H = {c: read_json(self.out/f'healthy/planned {c}.json'.replace(' ', '_')) for c in LEVELS}
            out['healthy'] = dict(planned={c: healthy_table(v) for c, v in H.items()}, false_per_100={c: dict(scans=self.scans_healthy, **false(v)) for c, v in more.items()}, das_false_per_100={c: false(pick('healthy', c)) for c in LEVELS})
        return out


def main(what, n=None, T=None):
    from .night import Night
    n = n or Night(); at = n.home/'final_test'; T = T or [NightTest(read_json(n.R/'version.json')['version'], p, at/p.replace(' ', '_'), logs=n.logs) for p in (PART, UNSEEN)]
    if what == 'one':
        if not T[0].opened.exists():
            why = n.may_start(T[0])
            if why: n.say('FINAL TEST NOT STARTED: '+'; '.join(why)); return 3
        for t in T:
            if not t.finished.exists(): t.go(); return AGAIN          # a new process for the next part, see retrain.Next
        n.say(f'final test: everything measured, {n.hours():.2f} GPU hours used'); return 0
    r = dict(test_plates=T[0].results(), unseen_sizes=T[1].results(), made=now()); save_json(n.R/'final_test.json', r)
    if not T[0].done.exists(): save_json(T[0].done, dict(results=str(n.R/'final_test.json'), sha256=digest_of(n.R/'final_test.json'), made=now()))
    n.say('final test: results calculated'); return 0


if __name__ == '__main__':
    if sys.argv[1:] == ['test']: sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.night_final', 'one']))
    if sys.argv[1:] not in (['one'], ['report']): raise SystemExit(__doc__)
    try: sys.exit(main(sys.argv[1]))
    except End as e: from .night import Night; Night().say(f'STOPPED: {e}'); sys.exit(1)
