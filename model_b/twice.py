"""How much do two uninterrupted trainings differ? (graphics card rounding; compare with resume.py)  python -m model_b.twice, after resume"""
from .run import *  # noqa: F401,F403


def main():
    W = safe.WORK/'resume'; (W/'three').mkdir(exist_ok=True); [f.unlink() for f in (W/'three').iterdir()]; Q = dict(A0=settings_for(20, 0)[1], B0=asdict(ConfigB(frequencies=True)))
    with guard('two uninterrupted runs') as g:
        train(g, W/'three', 'x', Q, 20, 0, 10, W/'three', 8)
        for k in Q:
            a, b, c = (torch.load(W/f/f'{k}.pt', weights_only=True)['model'] for f in ('one', 'two', 'three')); far = lambda x, y: (max(float((x[q]-y[q]).abs().max()) for q in x), sum(float((x[q].double()-y[q].double()).square().sum()) for q in x)**.5); print(k, 'uninterrupted twice: largest, total', far(a, c), 'with a stop:', far(a, b), flush=True)


if __name__ == '__main__': start(main)
