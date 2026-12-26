"""PZTs that sit a little beside their place. One setting decides how this is made: position_errors.method.

  imitation   sensors.Moved: a finished recording is shifted in time, every moment by its own amount. The only method that works today.
  exact       PLACE FOR THE SIMULATOR SESSION'S METHOD (branch research/glue-table; healthy signals only, 0.8% error in their test). Only the class Exact below has to be filled in. Everything around it
              is ready: the tested plate and the plate of the healthy scan each get their own random x and y error for every PZT, up to position_errors.exact_mm, together with their own glue; the
              imitation switches itself off. The signal of the holes stays at the planned positions. The stress test (1.5 mm) is outside the range of the exact method and keeps the imitation."""
import torch

METHODS = ('imitation', 'exact')


def method(settings):
    m = settings.get('position_errors', {}).get('method', 'imitation')
    if m not in METHODS: raise SystemExit(f'position_errors.method: one of {METHODS}')
    return m


class Exact:
    def __init__(self): raise SystemExit("position_errors.method is 'exact', but the exact calculation does not exist yet (reconstruction_ai/large/positions.py): use 'imitation'")

    def healthy(self, glue, key, pair, sent, received) -> torch.Tensor:
        """Change of the S0 and the A0 part of the healthy response at 30 um glue: [R, 2, 807], complex; glue.py applies the glue to it. R recordings at once on the GPU. key [R]: healthy simulation;
        pair [R]: number of the path in glue.PAIRS; sent, received [R, 2]: how far sender and receiver are beside their places, x and y in mm."""
        raise NotImplementedError
