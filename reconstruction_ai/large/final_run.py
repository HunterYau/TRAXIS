"""The final test of the final reconstruction AI and the chosen adaptive AI against the main opponent, with DAS and the planned pattern beside them. ONLY the user starts it. It works once.

  python -B -m reconstruction_ai.large.final_run check                    (any time: everything there? opens no plate of the final test)
  python -B -u -m reconstruction_ai.large.final_run run --the-user-said-yes      (in tmux, once; after a pause the same command continues)

`freeze` (called once after the plan of adaptive_final.py) writes which files are tested, with checksums. If one of them changes, the test refuses to start. The limit of the GPU hours may change: the user decides about it.
Reconstruction AI: 10, 35 and 70 recordings, 2 draws, full real-life effects without extra differences and with small, medium and strong ones; and the older cases without extra differences. Healthy scans too.
Also 40, 80, 160 and all 280 recordings with small differences. DAS without AI: the same recordings as the AI (10, 35, 70; 280 with small differences), the same healthy scans, and 10, 20, 30 recordings of random, old list and pattern.
Adaptive AI: random, both fixed lists, the planned pattern, uncertainty rule, adaptive AI; 5 draws, 30 recordings; main condition: real-life effects and small differences, all senders. Also: none, medium, and only P1 and P2 sending.
Verdict: benchmarks.py, adaptive AI against the main opponent, main condition, all senders."""
from pathlib import Path
import sys

from .adaptive_final import CONDITIONS, EXISTING, MAIN, MODEL_SHA, NEW, NONE, OLD, RULE, TRAINED, Final, average, renamed, strict
from .core import OPT, digest, now, places, read_json, save_json
from .extra import PATTERN, errors_by_count, summary, within
from .retrain import End, condition
from .safeguard import groups

LEVELS = (NONE, 'all small', 'all medium', 'all strong'); PART = 'final_test'; MANY = (40, 80, 160, 280); FIRST = (10, 20, 30)


def fingerprint(name, file):
    """Checksum; for the settings without the limit of the GPU hours."""
    from .fit import digest_of
    if name != 'settings': return digest_of(file)
    s = read_json(file); return digest(dict(s, limits={k: v for k, v in s['limits'].items() if k != 'gpu_hours'}))


def measurable(rows):
    """In saved files "not measurable" (no hole found) is null; score.table needs it as NaN again."""
    return [dict(r, facts=[float('nan') if v is None else v for v in r['facts']]) for r in rows]


class Test(Final):
    """part and out: other plates and another folder, only to try the program (never a final test plate)."""
    def __init__(self, part=PART, out=None, plates=None, **k):
        super().__init__(**k); self.part, self.some = part, plates; self.out = Path(out or self.home/'final_test'); self.ready = self.home/'final_test_ready_2.json'; w = places(self.s)['work']/'varied_7'; self.das, self.pattern = w/'work/das/das_tables.npz', w/'results/pattern.json'; self.done = self.old/'final_test.json' if part == PART else self.out/'final_test.json'; self.opened = self.old/'final_test_opened.json' if part == PART else self.out/'final_test_opened.json'

    def files(self):
        c = read_json(self.R/'choice.json'); F = dict(reconstruction_ai=self.model, tables=self.A/'tables.json', first_round=self.first_round, choice=self.R/'choice.json', settings=Path(__file__).with_name('settings.json'), das=self.das, pattern=self.pattern)
        F.update(dict(adaptive_ai=self.A/'selector.pt') if c['chosen'] == TRAINED else dict(adaptive_ai=self.before/'selector.pt', its_tables=self.before/'tables.json')); return c, F

    def freeze(self):
        if self.ready.exists(): return read_json(self.ready)
        c, F = self.files(); L = {k: v[:30] for k, v in self.fixed_lists().items()}; save_json(self.ready, dict(what='files of the final test; it was not run', adaptive_ai=c['chosen'], main_opponent=c['main_opponent'], second_opponent=next(k for k in (OLD, NEW) if k != c['main_opponent']), files={k: dict(file=str(f), sha256=fingerprint(k, f)) for k, f in F.items()}, lists=L, main_condition=MAIN, made=now())); return read_json(self.ready)

    def check(self):
        """-> what will be tested. Opens no plate of the final test."""
        z = read_json(self.ready) if self.ready.exists() else None
        if z is None: raise End('not frozen yet')
        c, F = self.files(); wrong = [k for k, f in F.items() if not f.exists() or fingerprint(k, f) != z['files'][k]['sha256']]+[k for k, v in self.fixed_lists().items() if v[:30] != z['lists'][k]]
        if set(F) != set(z['files']) or wrong: raise End(f'changed or missing: {wrong or sorted(set(F) ^ set(z["files"]))}')
        if z['files']['reconstruction_ai']['sha256'] != MODEL_SHA or (z['adaptive_ai'], z['main_opponent']) != (c['chosen'], c['main_opponent']): raise End('this is not what was chosen')
        if self.done.exists(): raise End(f'the final test was already done: {self.done}')
        return z

    def reconstruction(self, u):
        from .examples import CASES, HEALTHY_CASES, STRESS, position_checks
        from .score import healthy_table, holes, judge, judge_healthy, shape_table, table
        s, L, limits = u.link.settings, u.link, u.link.settings['trial']; other = (*(c for c in CASES if c != 'real life'), STRESS, *position_checks(s)); R = self.s['differences']; f = self.out/'reconstruction.json'
        if not f.exists():
            rows = {c: judge(L.models, L.prep, self.P, s, ('real life', *(other if c == NONE else ())), draws=2, guard=u.g, differences=condition(c, R)) for c in LEVELS}; healthy = {c: judge_healthy(L.models, L.prep, self.P, s, 'final_test' if self.part == PART else 'checking', guard=u.g, cases=(*HEALTHY_CASES, *position_checks(s)) if c == NONE else ('real life',), differences=condition(c, R)) for c in LEVELS}; save_json(f, dict(rows=rows, healthy=healthy))
        z = dict(read_json(f)); z['rows'] = {c: measurable(v) for c, v in z['rows'].items()}; return {c: dict(holes=holes(z['rows'][c], limits), maps=table(z['rows'][c], limits), known_and_new_shapes=shape_table(z['rows'][c], *u.S.new_shapes(), limits), healthy_scans=healthy_table(z['healthy'][c]), strict_targets={f'{k}, senders {m}, {n} recordings': groups(q) for k, m, n in dict.fromkeys((r['case'], r['senders'], r['count']) for r in z['rows'][c]) for q in [[r for r in z['rows'][c] if (r['case'], r['senders'], r['count']) == (k, m, n)]]}) for c in LEVELS}

    def opponents(self, u):
        from . import adaptive as ad
        M, n = super().opponents(u); L = read_json(self.pattern)['list']; return dict(M, **{PATTERN: ad.FixedList(OPT, [[o] for o in L])}), dict(n, **{PATTERN: len(L)})

    def all_recordings(self, u):
        """40, 80, 160 and all 280 recordings, small differences; 10, 35 and 70 come from the main table."""
        from .score import judge
        f = self.out/'all_recordings.json'; L = u.link
        if not f.exists(): save_json(f, judge(L.models, L.prep, self.P, L.settings, ('real life',), MANY, ('all',), 2, u.g, differences=condition(MAIN, self.s['differences'])))
        few = [r for r in read_json(self.out/'reconstruction.json')['rows'][MAIN] if (r['case'], r['senders']) == ('real life', 'all')]; return within(errors_by_count([r for r in few+read_json(f) if r['defects']]))

    def das_part(self, u):
        """DAS without AI. Its curves are made on the graphics card, the rest on the processor."""
        from . import das
        L, R, D = u.link, self.s['differences'], self.out/'das'; D.mkdir(exist_ok=True); s = L.settings; name = lambda *a: '_'.join(map(str, a)).replace(' ', '_'); F = {}
        def keep(k, **more):
            F[k] = D/f'{k}.pt'
            if not F[k].exists(): das.save(F[k], das.scans(L.prep, self.P, s, guard=u.g, **more))
        which = 'final_test' if self.part == PART else 'checking'; orders = {}
        for c in LEVELS:
            for r in range(2): keep(name('plates', c, r), differences=condition(c, R), counts=(10, 35, 70, *((280,) if c == MAIN else ())), draws=[r])
            keep(name('healthy', c), differences=condition(c, R), counts=(10, 35, 70), healthy=(which, s['healthy_scans'][which]))
        for m in ('random', OLD, PATTERN):
            for d in range(self.draws): O = {(r['plate'], r['repeat']): r['recordings'] for r in read_json(self.out/'scans'/f'{m}-{MAIN}-all-{self.steps}-{d}.json'.replace(' ', '_'))}; keep(name('order', m, d), differences=condition(MAIN, R), counts=[n for n in FIRST if n <= self.steps], draws=[d], orders=O, plates=self.idx)
        T = das.judge(list(F.values()), self.das); save_json(self.out/'das.json', T); by = lambda q: {str(n): summary([r for r in q if r['count'] == n]) for n in sorted({r['count'] for r in q})}
        return dict(plates={c: by([r for d in range(2) for r in T[name('plates', c, d)] if r['defects']]) for c in LEVELS}, orders={m: by([r for d in range(self.draws) for r in T[name('order', m, d)]]) for m in ('random', OLD, PATTERN)}, healthy_false_per_100={c: {str(n): 100*sum(r['facts'][2] for r in q)/len(q) for n in (10, 35, 70) for q in [[r for r in T[name('healthy', c)] if r['count'] == n]]} for c in LEVELS})

    def adaptive_part(self, u, z):
        from . import adaptive as ad, benchmarks
        M, _ = self.opponents(u); M[z['adaptive_ai']] = self.existing(u) if z['adaptive_ai'] == EXISTING else ad.policies(u)['adaptive AI']; out = {}
        for cond, mode in (*((c, 'all') for c in CONDITIONS), (MAIN, 'P1P2')): rows = [r for n, p in M.items() for r in self.play(u, n, p, cond, mode, self.steps, self.out/'scans')]; b = benchmarks.report(renamed(rows, z['main_opponent'], z['adaptive_ai'])); benchmarks.show(b, f'{self.part}: {cond}, senders {mode}'); out[f'{cond}, senders {mode}'] = dict(benchmarks=b, strict_targets=strict(rows), average={n: average([r for r in rows if r['method'] == n], self.steps) for n in M})
        return out

    def timed(self, name, f, *a):
        import time
        t = time.time(); r = f(*a); print(f'{name}: {time.time()-t:.0f} s', flush=True); return r

    def go(self):
        z = self.check(); self.out.mkdir(parents=True, exist_ok=True); stamp = digest(z)
        if self.opened.exists() and read_json(self.opened).get('stamp') != stamp: raise End('the final test was opened with other files')
        with self.work(f'final test, {self.part}') as g:
            from .store import Pool, need_unseen
            u = self.setup(g); self.opponents(u)                      # stops here if something is missing, before the plates are opened
            if self.part == PART and u.S.new_shapes()[0]: need_unseen(u.S, places(self.s)['unseen'], self.s['unseen_sizes']['count'])
            self.P = u.pool(self.part, final=self.part == PART); self.benches = {}
            if self.some: n = [self.P.now[i] for i in self.some]; self.P = Pool(u.S, n, len(n))
            self.idx = [i for i, d in enumerate(self.P.defects) if len(d)]; save_json(self.opened, dict(opened=now(), stamp=stamp, plates=self.P.ids)); r = dict(part=self.part, plates=len(self.P), tested=z, reconstruction=self.timed('reconstruction', self.reconstruction, u), all_recordings=self.timed('all recordings', self.all_recordings, u), adaptive=self.timed('adaptive', self.adaptive_part, u, z), das=self.timed('DAS', self.das_part, u), made=now())
        save_json(self.done, r); return r


if __name__ == '__main__':
    a = sys.argv[1:]
    try:
        if a == ['check']: z = Test().check(); print(f"ready, not run: {z['adaptive_ai']}; main opponent: {z['main_opponent']}; second: {z['second_opponent']}")
        elif a == ['freeze']: print(Test().freeze())
        elif a == ['run', '--the-user-said-yes']: Test().go()
        else: raise SystemExit(__doc__)
    except End as e: raise SystemExit(f'STOPPED: {e}')
