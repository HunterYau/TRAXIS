"""The final test of the final reconstruction AI and the chosen adaptive AI against the main opponent. ONLY the user starts it. It works once.

  python -B -m reconstruction_ai.large.final_run check                    (any time: everything there? opens no plate of the final test)
  python -B -u -m reconstruction_ai.large.final_run run --the-user-said-yes      (in tmux, once; after a pause the same command continues)

`freeze` (called once after the plan of adaptive_final.py) writes which files are tested, with checksums. If one of them changes, the test refuses to start.
Reconstruction AI: 10, 35 and 70 recordings, 2 draws, full real-life effects without extra differences and with small, medium and strong ones; and the older cases without extra differences. Healthy scans too.
Adaptive AI: random, both fixed lists, uncertainty rule, adaptive AI; 5 draws, 30 recordings; main condition: real-life effects and small differences, all senders. Also: none, medium, and only P1 and P2 sending.
Verdict: benchmarks.py, adaptive AI against the main opponent, main condition, all senders."""
from pathlib import Path
import sys

from .adaptive_final import CONDITIONS, EXISTING, MAIN, MODEL_SHA, NEW, NONE, OLD, RULE, TRAINED, Final, average, renamed, strict
from .core import digest, now, read_json, save_json
from .retrain import End, condition
from .safeguard import groups

LEVELS = (NONE, 'all small', 'all medium', 'all strong'); PART = 'final_test'


def measurable(rows):
    """In saved files "not measurable" (no hole found) is null; score.table needs it as NaN again."""
    return [dict(r, facts=[float('nan') if v is None else v for v in r['facts']]) for r in rows]


class Test(Final):
    """part and out: other plates and another folder, only to try the program (never a final test plate)."""
    def __init__(self, part=PART, out=None, plates=None, **k):
        super().__init__(**k); self.part, self.some = part, plates; self.out = Path(out or self.home/'final_test'); self.ready = self.home/'final_test_ready.json'; self.done = self.old/'final_test.json' if part == PART else self.out/'final_test.json'; self.opened = self.old/'final_test_opened.json' if part == PART else self.out/'final_test_opened.json'

    def files(self):
        c = read_json(self.R/'choice.json'); F = dict(reconstruction_ai=self.model, tables=self.A/'tables.json', first_round=self.first_round, choice=self.R/'choice.json', settings=Path(__file__).with_name('settings.json'))
        F.update(dict(adaptive_ai=self.A/'selector.pt') if c['chosen'] == TRAINED else dict(adaptive_ai=self.before/'selector.pt', its_tables=self.before/'tables.json')); return c, F

    def freeze(self):
        from .fit import digest_of
        if self.ready.exists(): return read_json(self.ready)
        c, F = self.files(); L = {k: v[:30] for k, v in self.fixed_lists().items()}; save_json(self.ready, dict(what='files of the final test; it was not run', adaptive_ai=c['chosen'], main_opponent=c['main_opponent'], second_opponent=next(k for k in (OLD, NEW) if k != c['main_opponent']), files={k: dict(file=str(f), sha256=digest_of(f)) for k, f in F.items()}, lists=L, main_condition=MAIN, made=now())); return read_json(self.ready)

    def check(self):
        """-> what will be tested. Opens no plate of the final test."""
        from .fit import digest_of
        z = read_json(self.ready) if self.ready.exists() else None
        if z is None: raise End('not frozen yet')
        c, F = self.files(); wrong = [k for k, f in F.items() if not f.exists() or digest_of(f) != z['files'][k]['sha256']]+[k for k, v in self.fixed_lists().items() if v[:30] != z['lists'][k]]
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

    def adaptive_part(self, u, z):
        from . import adaptive as ad, benchmarks
        M, _ = self.opponents(u); M[z['adaptive_ai']] = self.existing(u) if z['adaptive_ai'] == EXISTING else ad.policies(u)['adaptive AI']; out = {}
        for cond, mode in (*((c, 'all') for c in CONDITIONS), (MAIN, 'P1P2')): rows = [r for n, p in M.items() for r in self.play(u, n, p, cond, mode, self.steps, self.out/'scans')]; b = benchmarks.report(renamed(rows, z['main_opponent'], z['adaptive_ai'])); benchmarks.show(b, f'{self.part}: {cond}, senders {mode}'); out[f'{cond}, senders {mode}'] = dict(benchmarks=b, strict_targets=strict(rows), average={n: average([r for r in rows if r['method'] == n], self.steps) for n in M})
        return out

    def go(self):
        z = self.check(); self.out.mkdir(parents=True, exist_ok=True); stamp = digest(z)
        if self.opened.exists() and read_json(self.opened).get('stamp') != stamp: raise End('the final test was opened with other files')
        with self.work(f'final test, {self.part}') as g:
            from .store import Pool, need_unseen
            u = self.setup(g); self.opponents(u)                      # stops here if something is missing, before the plates are opened
            if self.part == PART and u.S.new_shapes()[0]: from .core import places; need_unseen(u.S, places(self.s)['unseen'], self.s['unseen_sizes']['count'])
            self.P = u.pool(self.part, final=self.part == PART); self.benches = {}
            if self.some: n = [self.P.now[i] for i in self.some]; self.P = Pool(u.S, n, len(n))
            self.idx = [i for i, d in enumerate(self.P.defects) if len(d)]; save_json(self.opened, dict(opened=now(), stamp=stamp, plates=self.P.ids)); r = dict(part=self.part, plates=len(self.P), tested=z, reconstruction=self.reconstruction(u), adaptive=self.adaptive_part(u, z), made=now())
        save_json(self.done, r); return r


if __name__ == '__main__':
    a = sys.argv[1:]
    try:
        if a == ['check']: z = Test().check(); print(f"ready, not run: {z['adaptive_ai']}; main opponent: {z['main_opponent']}; second: {z['second_opponent']}")
        elif a == ['freeze']: print(Test().freeze())
        elif a == ['run', '--the-user-said-yes']: Test().go()
        else: raise SystemExit(__doc__)
    except End as e: raise SystemExit(f'STOPPED: {e}')
