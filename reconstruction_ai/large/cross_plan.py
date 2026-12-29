"""The plan of 2026-12-29 (user): the short check again on all 105 checking plates; crosstalk removed; one short training with it; then the long training, its test and the adaptive AI.

  python -B -u -m reconstruction_ai.large.cross_plan again      step 1
Folder TRAXIS-ai/varied_3, logs TRAXIS-ai/logs/varied_3. Given again, it continues."""
import sys

from .core import read_json, save_json
from .honest import Honest
from .retrain import COUNTS, DRAWS, End, LEVELS, NONE, go_on_after_short, now, one, show, table, test
from .unequal import NAME

PLATES = 105; TOGETHER = (NONE, *(f'all {l}' for l in LEVELS))


def all_there(rows, n=PLATES, draws=DRAWS):
    """Every way and condition must hold every plate with every draw, for every number of recordings."""
    want = n*draws; got = {}
    for r in rows: got.setdefault((r['way'], r['condition'], r['count']), set()).add((r['plate'], r['draw']))
    bad = {k: len(v) for k, v in got.items() if len(v) != want or len({p for p, _ in v}) != n}
    if bad or not got: raise End(f'not all {n} plates with {draws} draws were tested: {bad}')
    return n


class Cross(Honest):
    def __init__(self, **k):
        from .core import load_settings, places
        s = k.pop('s', None) or load_settings(); at = places(s)['work']; k.setdefault('home', at/'varied_3'); k.setdefault('logs', at/'logs/varied_3'); super().__init__(s=s, **k); self.work_1 = at/'varied/work'

    def plates(self):
        n = self.store().part('reconstruction_checking')
        if len(n) != PLATES: raise End(f'{len(n)} checking plates instead of {PLATES}')
        return n

    def again(self):
        """The two short AIs of the first check, exactly as there, on all 105 checking plates."""
        files = {k: self.work_1/f"short_{k.replace(' ', '_')}.pt" for k in ('old mix', 'new mix')}; ways = {k: (k, NAME) for k in files}; n = self.plates()
        with self.work('short check again') as g: rows = test(files, self.store(), n, self.s['differences'], self.s['limits'], self.W/'short_check_again', g, TOGETHER, ways)
        used = all_there(rows); t = table(rows, ways); show(t, ways); return dict(go_on_after_short(t), table=t, plates=used, draws=DRAWS, made=now())

    def run(self):
        a = self.step('short_check_again', self.again); self.say(f"short check again on {a['plates']} plates, 35 recordings: {a['more_with_medium']:+.1f} points with medium differences (needs +10), {-a['fewer_without']:+.1f} without differences (at most -3): {'go on' if a['go_on'] else 'STOP'}", True)
        if not a['go_on']: raise End('the short check says no again: the user decides')


if __name__ == '__main__':
    from .retrain import every
    if sys.argv[1:] == ['again', 'one']: sys.exit(one(Cross(apart=True)))
    sys.exit(every([sys.executable, '-B', '-u', '-m', 'reconstruction_ai.large.cross_plan', *sys.argv[1:], 'one']))
