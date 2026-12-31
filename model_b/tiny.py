"""The whole chain with a few plates and steps, on training plates instead of final-test plates, in its own folder; and: does a stopped training continue exactly?  python -m model_b.tiny"""
from .run import *  # noqa: F401,F403
import shutil


def main():
    W, R = safe.WORK/'tiny', safe.RESULTS/'tiny'
    for f in (W, R): shutil.rmtree(f) if f.exists() else None; f.mkdir(parents=True)
    with guard('tiny chain') as g: night(g, W, R, steps=20, trial=20, scans=4, some=8, final='adaptive_training', check_every=10)
    print('TINY CHAIN FINISHED', flush=True)


if __name__ == '__main__': start(main)
