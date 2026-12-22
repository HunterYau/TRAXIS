import copy
import functools

import torch

from adaptive_ai.setup import build_options, load_config
from adaptive_ai.world import Bank

torch.set_num_threads(2)


def small_config():
    c = copy.deepcopy(load_config()); c['bank'].update(atoms=1500, pairs=6000, triples=6000); c['option_test'].update(active_layouts=4096, active_layouts_early=4096); return c


@functools.lru_cache(1)
def small():
    c = small_config(); o = build_options(c); return c, o, Bank(c, 'cpu', o)
