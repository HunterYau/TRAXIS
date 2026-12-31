"""The whole night, one step after the other. Given again, it continues.  python -m model_b.run"""
from . import safe
import datetime
import sys
import traceback
from dataclasses import asdict

from adaptive_ai.guard import Stop

from .model import ConfigB
from .train import *  # noqa: F401,F403
from reconstruction_ai.large.core import read_json
from . import test as t, verdict as v

STEPS, TRIAL, SCANS = 12000, 1500, 500; END_OF_FINAL = datetime.datetime(2026, 12, 31, 6, 10)


def night(g, work, res, steps=STEPS, trial=TRIAL, scans=SCANS, some=None, final='final_test', check_every=1500):
    say = lambda x: print(f'{now()} {x}', flush=True); S = Store(PLATES); real = Store(safe.HOME/'TRAXIS-ai/plates-real'); say(f'write protection: {len(safe.check())} forbidden places refused')
    T = dict(trial_picture=asdict(ConfigB()), trial_frequencies=asdict(ConfigB(frequencies=True))); train(g, work, 'trials', T, trial, 3, trial, res, some); score = {k: x['score'] for k, x in read_json(res/'train_trials.json')['curve'][-1]['held'].items()}; best = max(score, key=score.get); save_json(res/'trials.json', dict(scores=score, chosen=best, steps=trial)); say(f'trials of B: {score}, chosen {best}')
    A = settings_for(steps, 0)[1]
    for seed in (0, 1): train(g, work, f'seed_{seed}', {f'A{seed}': A, f'B{seed}': T[best]}, steps, seed, check_every, res, some); torch.cuda.empty_cache(); say(f'seed {seed} trained')
    names = (*t.FRESH, t.MAIN_AI); n = S.part('reconstruction_checking')[:some]; t.scans(g, work, res/'checking', names, n, S); say('checking plates finished'); t.healthy(g, work, res/'healthy', names, S, n[:1], scans); t.cost(g, work, res, names, S, n[:1]); t.examples(g, work, res, names, S, n, real); say('healthy scans, time, memory and example maps finished')
    if some is None or some >= 4: save_json(res/'verdict_checking.json', dict(v.results(res/'checking', names), healthy=v.healthy(res/'healthy', names), made=now())); say('tables and verdict of the checking plates saved')
    if final == 'final_test' and datetime.datetime.now() > END_OF_FINAL and not (res/'final').exists(): say('too late: the final test is left out'); return
    t.freeze(work, res, t.FRESH); m = S.part('final_test', final=True) if final == 'final_test' else S.part(final)[:some]; t.scans(g, work, res/'final', t.FRESH, m, S)
    save_json(res/'verdict_final.json', dict(v.results(res/'final', t.FRESH, v.saved_final() if final == 'final_test' else None), made=now())); say('final-test plates finished')


def main():
    with guard('night') as g: night(g, safe.WORK, safe.RESULTS)
    print('ALL FINISHED', flush=True)


def start(main):
    try: main()
    except Stop as e: print('STOPPED:', e, flush=True); sys.exit(75 if 'GPU' in str(e) and 'budget' not in str(e) else 1)


if __name__ == '__main__': start(main)
