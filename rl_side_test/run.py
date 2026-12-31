"""Trials, then the three trainings, one after the other. Given again, it continues.  python -B -u -m rl_side_test.run"""
from .ppo import *  # noqa: F401,F403
import sys

from adaptive_ai.guard import Stop

MAPS = 720000; TRIAL = 72000; TRAININGS = (('b', 0), ('a', 0), ('b', 1))


def main():
    with guard('trials and trainings') as g:
        w = World(g).training(); chosen = {}
        for v in 'ba':
            T = [dict(rate=r, end=train(w, v, 100, TRIAL, r, f'trial_{v}_{k+1}', 2)['curve'][-1]['score']) for k, r in enumerate(RATES[v])]; chosen[v] = max(T, key=lambda t: t['end'])['rate']; save_json(safe.RESULTS/f'trials_{v}.json', dict(trials=T, chosen=chosen[v])); print('version', v, T, 'chosen', chosen[v], flush=True)
        for v, s in TRAININGS: r = train(w, v, s, MAPS, chosen[v], f'rl_{v}_{s}'); print(r['name'], 'finished: best', round(r['best_score'], 4), 'after round', r['best_round'], round(r['seconds']/60), 'min', flush=True)
        print('ALL TRAININGS FINISHED', flush=True)


if __name__ == '__main__':
    try: main()
    except Stop as e: print('STOPPED:', e, flush=True); sys.exit(75 if 'GPU' in str(e) and 'budget' not in str(e) else 1)
