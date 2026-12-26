"""Short stability trainings of every option, and the whole chain, on ARTIFICIAL PLATES - NOT REALISTIC. Results say only that everything runs and stays stable.

  python -B -m rehearsal.large_chain stable STEPS     one short training per group and with all groups together
  python -B -m rehearsal.large_chain table            the table of these trainings"""
from functools import partial
import json
import sys

import numpy as np

from reconstruction_ai.large.core import Guard, RESULTS, load_settings, read_json, save_json, switched
from reconstruction_ai.large.fit import train
from reconstruction_ai.large.store import Store

from .common import main

load_settings = partial(load_settings, **{'glue.on': False})          # these made-up and older plates have no glue parts

DATA = 'E:/TRAXIS Project Outputs/two-ai-rehearsal/large/test-datasets/'; WORK = 'E:/TRAXIS Project Outputs/two-ai-rehearsal/large/stability'; ON = ('', 'A', 'B', 'C', 'D', 'E', 'ABCDE')


def stable(steps):
    out = RESULTS/'stability'; s = load_settings(**{'training.steps': steps, 'training.check_every': steps//3, 'training.checking_plates': 20, 'training.plates_on_gpu': 200}); S = Store(DATA+'made-up-300'); a, b = list(range(240)), list(range(240, 300))
    with Guard(s, 'stability of the options') as g:
        for on in ON: train(S.folder, switched(s, on), f'stable_{on or "nothing"}', WORK, g, (a, b), results=out)
    table()


def table():
    rows = {}
    for on in ON:
        f = RESULTS/f'stability/train_stable_{on or "nothing"}.json'
        if f.exists(): r = read_json(f); rows[on or 'nothing'] = dict(status=r['status'], steps=r['steps_done'], seconds=r['seconds'], ms_per_step=1000*r['seconds']/max(r['steps_done'], 1), losses=[c['loss'] for c in r['curve']], scores=[c['checking_score'] for c in r['curve']], by_case=r['curve'][-1]['by_case'] if r['curve'] else None)
    save_json(RESULTS/'stability/table.json', dict(kind='ARTIFICIAL - NOT REALISTIC; far too short for good maps', rows=rows)); print(json.dumps(rows, indent=1))


if __name__ == '__main__': main((lambda: stable(int(sys.argv[2]))) if sys.argv[1] == 'stable' else table)
