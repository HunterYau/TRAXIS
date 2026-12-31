"""Does a stopped training continue exactly? 20 steps in one go against 10 + stop + 10, on 8 plates.  python -m model_b.resume"""
from .run import *  # noqa: F401,F403
import shutil
from . import train as tr


def main():
    W = safe.WORK/'resume'; shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); A = settings_for(20, 0)[1]; Q = dict(A0=A, B0=asdict(ConfigB(frequencies=True)))
    with guard('stop and continue') as g:
        (W/'one').mkdir(); (W/'two').mkdir(); train(g, W/'one', 'x', Q, 20, 0, 10, W/'one', 8); real = tr.save_torch
        def once(path, z):
            real(path, z)
            if 'stamp' in z and z['step'] == 10 and not once.done: once.done = True; raise KeyboardInterrupt
        once.done = False; tr.save_torch = once
        try: train(g, W/'two', 'x', Q, 20, 0, 10, W/'two', 8)
        except KeyboardInterrupt: print('stopped at step 10', flush=True)
        train(g, W/'two', 'x', Q, 20, 0, 10, W/'two', 8)
        for k in Q: a, b = (torch.load(W/f/f'{k}.pt', weights_only=True)['model'] for f in ('one', 'two')); print(k, 'largest difference of a weight', max(float((a[q].double()-b[q].double()).abs().max()) for q in a), flush=True)


if __name__ == '__main__': start(main)
