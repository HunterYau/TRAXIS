"""PPO on whole practice scans. See PLAN.md. Two versions: a = from zero, b = from our adaptive AI (its copy)."""
from .world import *  # noqa: F401,F403, first: write protection
import copy
import time

from torch import nn

from adaptive_ai.methods import some_left
from adaptive_ai.rule import choose
from reconstruction_ai.large.core import now, save_json, save_torch

SET = dict(scans=68, scans_without_healthy=12, epochs=4, batch=240, clip=.2, target_kl=.03, entropy=.01, lam=.95, gamma=1., critic_lr=1e-3, max_norm=.5, tests=20, critic_first=.05, critic_first_least=5, perplexity=8.)
RATES = dict(a=(3e-4, 1e-3), b=(3e-5, 1e-5))          # trial 1, trial 2. b: 3e-4 changed the chances far too fast in the tiny test, because its network is multiplied by the width (about 78)


class Agent(nn.Module):
    """The network of our adaptive AI as a policy. The scores become chances: softmax(width x (start + network)). a: start = 0, new network, width 1. b: start = the rule part of our adaptive AI, copied network."""

    def __init__(self, w, version, width=1., seed=0):
        super().__init__(); self.version = version; self.width = width; self.w = [w]; torch.manual_seed(seed_of('RL network', version, seed)); self.net = (copy.deepcopy(w.ours.nets[0]) if version == 'b' else Sel.Net(w.geo)).to(w.d); self.eval()          # dropout stays off, so the chances of a choice are the same when it is made and when it is learned from

    def prior(self, count, x):
        z = x['facts'][..., 0]; return self.w[0].ours.scale.base([count]*len(z), z)[0] if self.version == 'b' else torch.zeros_like(z)

    def logits(self, z): return (self.width*(z['prior']+self.net(z['image'].float(), z['facts'], z['globals'], self.w[0].inputs.fixed))).masked_fill(~z['ok'], -1e9)


class Critic(nn.Module):
    """Guesses the reward still to come. Sees only what the policy sees; used in training only."""

    def __init__(self, w, width=32):
        super().__init__(); c = len(Sel.IMAGE); n = len(Sel.GLOBAL); self.cnn = nn.Sequential(nn.Conv2d(c, width, 5, 2, 2), nn.GroupNorm(4, width), nn.GELU(), nn.Conv2d(width, width, 3, 2, 1), nn.GroupNorm(4, width), nn.GELU(), nn.Conv2d(width, width, 3, 2, 1), nn.GELU()); self.head = nn.Sequential(nn.Linear(width*(16+1)+n+21, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        one = lambda v, k: torch.eye(k)[torch.tensor(v)]; m = torch.cat([one(OPT.tx, 8), one(OPT.rx, 8), one(OPT.freq, 5)], 1); self.register_buffer('kinds', m/m.sum(0)); self.to(w.d)

    def forward(self, z): h = self.cnn(z['image'].float()); return self.head(torch.cat([nn.functional.adaptive_avg_pool2d(h, 4).flatten(1), h.amax((2, 3)), z['globals'], z['ok'].float() @ self.kinds], 1))[:, 0]


class Greedy:
    """The finished RL AI: always the most likely recording."""
    needs_maps = True

    def __init__(self, w, agent): self.w, self.agent = w, agent

    @torch.no_grad()
    def __call__(self, view): some_left(view); x = self.w.inputs(view); return choose(self.agent.logits(dict(x, prior=self.agent.prior(view.count, x))), view.remaining, self.w.geo.tie).tolist()


def perplexity(logits): p = logits.softmax(1); return float((-(p*p.clamp_min(1e-30).log()).sum(1)).mean().exp())


def width_of(w):
    """How strongly a score difference of our adaptive AI changes the chances: on average 8 options are really in play. From practice scans with its own choices."""
    f = safe.RESULTS/'width.json'
    if not f.exists():
        rng = np.random.default_rng(seed_of('RL width')); s = w.scans(rng, rng.choice(w.practice, 40, False).tolist(), 'RL width', True); a = Agent(w, 'b'); L = []
        with torch.no_grad():
            for _ in range(STEPS): v = s.view(); x = w.inputs(v); L.append(a.logits(dict(x, prior=a.prior(v.count, x)))); s.acquire(w.ours(v))
        L = torch.cat(L); ok = L > -1e8; lo, hi = .01, 1e4
        for _ in range(60): m = (lo*hi)**.5; lo, hi = (m, hi) if perplexity(torch.where(ok, L*m, -1e9)) > SET['perplexity'] else (lo, m)
        save_json(f, dict(width=m, perplexity=perplexity(torch.where(ok, L*m, -1e9)), scans=40))
    return read_json(f)['width']


def advantages(reward, value, gamma, lam):
    """reward, value [scans, 30] -> how much better each choice was than expected, and what the critic should have said."""
    out = torch.zeros_like(reward); last = 0.
    for t in reversed(range(reward.shape[1])): after = value[:, t+1] if t+1 < reward.shape[1] else 0.; last = reward[:, t]+gamma*after-value[:, t]+gamma*lam*last; out[:, t] = last
    return out, out+value


def learn(agent, critic, opt, copt, B, gen, only_critic=False):
    """One round of PPO on finished scans. -> measurements"""
    c = SET; F = {k: v.flatten(0, 1) for k, v in B.items() if k not in ('reward', 'score')}; n = len(F['action'])
    with torch.no_grad(): value = torch.cat([critic({k: v[i] for k, v in F.items()}) for i in torch.arange(n, device=F['action'].device).split(600)]).reshape(B['reward'].shape)
    adv, target = advantages(B['reward'], value, c['gamma'], c['lam']); known = 1-float((target-value).var()/target.var().clamp_min(1e-12)); adv, target = adv.flatten(), target.flatten(); adv = (adv-adv.mean())/adv.std().clamp_min(1e-8); kl = clipped = ent = 0.; stop = only_critic; rounds = 0
    for _ in range(c['epochs']):
        for i in torch.randperm(n, device=adv.device, generator=gen).split(c['batch']):
            q = {k: v[i] for k, v in F.items()}; loss = (critic(q)-target[i]).square().mean(); copt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(critic.parameters(), c['max_norm']); copt.step()
            if stop: continue
            L = agent.logits(q).log_softmax(1); d = L.gather(1, q['action'][:, None])[:, 0]-q['logp']; r = d.exp(); kl = float((r-1-d).mean().detach())
            if kl > 1.5*c['target_kl']: stop = True; continue
            e = -(L.exp()*L.clamp_min(-50)).sum(1).mean(); loss = -torch.minimum(r*adv[i], r.clamp(1-c['clip'], 1+c['clip'])*adv[i]).mean()-c['entropy']*e; opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(agent.parameters(), c['max_norm']); opt.step(); ent = float(e.detach()); clipped = float(((r-1).abs() > c['clip']).float().mean()); rounds += 1
    return dict(kl=round(kl, 4), entropy=round(ent, 3), clipped=round(clipped, 3), critic_explains=round(known, 3), updates=rounds)


def train(w, version, seed, maps, rate, name, tests=None):
    """maps: practice maps of this training. Tested every 1/tests of it on the plates set aside; the best version is kept. Given again, it continues."""
    done = safe.WORK/f'{name}.pt'; live = safe.WORK/f'{name}.live.pt'
    if done.exists(): return read_json(safe.RESULTS/f'{name}.json')
    c = SET; tests = tests or c['tests']; per = (c['scans']+c['scans_without_healthy'])*STEPS; rounds = max(tests, round(maps/per)); at = {round(rounds*k/tests): k for k in range(1, tests+1)}; first = max(c['critic_first_least'], round(c['critic_first']*rounds)) if version == 'b' else 0; width = width_of(w) if version == 'b' else 1.
    agent = Agent(w, version, width, seed); torch.manual_seed(seed_of('RL critic', seed)); critic = Critic(w); opt = torch.optim.Adam(agent.parameters(), rate, eps=1e-5); copt = torch.optim.Adam(critic.parameters(), c['critic_lr'], eps=1e-5); made = dict(version=version, seed=seed, rate=rate, rounds=rounds, settings=c, width=width); hist, curve, best, start = [], [], (-1., None), 0; seconds = 0.
    if live.exists():
        z = torch.load(live, map_location=w.d, weights_only=False)
        if z['made'] != made: raise SystemExit(f'{live} was made with other settings')
        agent.load_state_dict(z['agent']); critic.load_state_dict(z['critic']); opt.load_state_dict(z['opt']); copt.load_state_dict(z['copt']); hist, curve, best, start, seconds = z['hist'], z['curve'], z['best'], z['round'], z['seconds']; print('continuing after round', start, flush=True)
    t0 = time.time()-seconds
    def test(r):
        nonlocal best
        v, _ = w.aside_score(Greedy(w, agent)); curve.append(dict(round=r, maps=r*per, score=v)); better = v > best[0]; best = (v, copy.deepcopy(agent.state_dict()), r) if better else best; torch.save(agent.state_dict(), safe.WORK/f'{name}.at_{r:04d}.pt'); print(f"{name}: {r*per} maps, plates set aside {v:.4f}{' (best)' if better else ''}, {time.time()-t0:.0f} s", flush=True)
    if not start: test(0)
    for r in range(start, rounds):
        rng = np.random.default_rng(seed_of('RL round', seed, r)); gen = torch.Generator(w.d).manual_seed(seed_of('RL choices', seed, r)); p = rng.choice(w.practice, c['scans']+c['scans_without_healthy'], False).tolist(); k = c['scans']; parts = [w.play(w.scans(rng, q, f'RL seed {seed} round {r}', h), agent, gen) for q, h in ((p[:k], True), (p[k:], False)) if q]; B = {q: torch.cat([v[q] for v in parts]) for q in parts[0]}
        m = learn(agent, critic, opt, copt, B, gen, r < first); hist.append(dict(round=r+1, maps=(r+1)*per, score=round(float(B['score'].mean()), 4), **m))
        if (r+1) % 5 == 0: print(name, hist[-1], f'{time.time()-t0:.0f} s', flush=True)
        if r+1 in at: test(r+1); save_torch(live, dict(made=made, agent=agent.state_dict(), critic=critic.state_dict(), opt=opt.state_dict(), copt=copt.state_dict(), hist=hist, curve=curve, best=best, round=r+1, seconds=time.time()-t0)); save_json(safe.RESULTS/f'{name}.live.json', dict(made, curve=curve, history=hist))
    out = dict(name=name, **made, practice_maps=rounds*per, test_maps=(tests+1)*ASIDE*STEPS*2, best_round=best[2], best_score=best[0], curve=curve, history=hist, seconds=time.time()-t0, plates_practised=len(w.practice), plates_set_aside=[w.P.ids[i] for i in w.aside], finished=now()); save_torch(done, dict(version=version, width=width, state=best[1], round=best[2])); save_json(safe.RESULTS/f'{name}.json', out); return out


def finished(w, name): z = torch.load(safe.WORK/f'{name}.pt', map_location=w.d, weights_only=True); a = Agent(w, z['version'], z['width']); a.load_state_dict(z['state']); return Greedy(w, a)
