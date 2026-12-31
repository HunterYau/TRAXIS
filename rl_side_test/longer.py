"""Continues a finished RL training from where it stopped, with exactly the same settings, plates, learning rate and random numbers of every round. NOT started without the user's yes: it needs GPU hours beyond the limit of 4.

  python -B -u -m rl_side_test.longer check                      looks at the saved states, on the processor
  python -B -u -m rl_side_test.longer rl_a_0 945 HOURS           continues to round 945 (2,268,000 maps, as many as our adaptive AI had). HOURS: new limit for all RL work together

Nothing old is changed: the longer training has a new name (rl_a_0_longer) and starts from a copy of the last state. It can be stopped and started again like the first one."""
from .ppo import *  # noqa: F401,F403
import sys

NEEDED = ('made', 'agent', 'critic', 'opt', 'copt', 'hist', 'curve', 'best', 'round', 'seconds'); EVERY = 15          # rounds between two tests, as before


def check():
    bad = 0
    for f in sorted(safe.WORK.glob('*.live.pt')):
        if 'longer' in f.name: continue
        z = torch.load(f, map_location='cpu', weights_only=False); m = z['made']; ok = all(k in z for k in NEEDED) and all(torch.isfinite(v).all() for k in ('agent', 'critic') for v in z[k].values() if v.is_floating_point()) and len(z['opt']['state']) == len(z['opt']['param_groups'][0]['params']) and len(z['copt']['state']) > 0 and z['opt']['param_groups'][0]['lr'] == m['rate'] and m['settings'] == SET and len(z['hist']) == z['round']
        bad += not ok; print('ok ' if ok else 'BAD', f.name, 'round', z['round'], 'of', m['rounds'], '| seed', m['seed'], '| learning rate', m['rate'], '| tests', len(z['curve']), flush=True)
    if bad: sys.exit('a saved state is not complete')


def prepare(name, rounds):
    """Copy of the last state with a new goal. -> what train() needs"""
    if rounds % EVERY: raise SystemExit(f'the number of rounds must be a multiple of {EVERY}')
    f = safe.WORK/f'{name}_longer.live.pt'; z = torch.load(safe.WORK/f'{name}.live.pt', map_location='cpu', weights_only=False); m = dict(z['made'], rounds=rounds)
    if z['round'] != z['made']['rounds'] or rounds <= z['round']: raise SystemExit('this training is not finished, or the new goal is not higher')
    if not f.exists(): save_torch(f, dict(z, made=m))
    return dict(version=m['version'], seed=m['seed'], maps=rounds*(SET['scans']+SET['scans_without_healthy'])*STEPS, rate=m['rate'], name=f'{name}_longer', tests=rounds//EVERY)


if __name__ == '__main__':
    if sys.argv[1:] == ['check']: check()
    else:
        from . import world
        name, rounds, hours = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); world.HOURS = hours; k = prepare(name, rounds)
        with world.guard(f'longer training {name}') as g: train(World(g).training(), **k)
