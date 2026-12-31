"""The tiny test: write protection, small checks of the method, one short round of each version, and the speed. No result of RL is shown."""
from .ppo import *  # noqa: F401,F403
import sys


def checks(w):
    ok = {}; ok['writing elsewhere refused'] = len(safe.check()) == 10
    r = torch.rand(3, 30, device=w.d); v = torch.rand(3, 30, device=w.d); a, t = advantages(r, v, 1., 1.); ok['advantage = everything that follows minus the guess'] = bool(torch.allclose(a, r.flip(1).cumsum(1).flip(1)-v, atol=1e-5))
    rng = np.random.default_rng(1); s = w.scans(rng, w.practice[:12], 'tiny', True); gen = torch.Generator(w.d).manual_seed(1); agent = Agent(w, 'b', 20.); J = [ad.Judge(d) for d in s.t.defects]; zero = torch.tensor(w.score(s, J), device=w.d); B = w.play(s, agent, gen)
    ok['reward adds up to average score minus start'] = bool(torch.allclose(B['reward'].sum(1), B['score'].mean(1)-zero, atol=1e-5)); ok['30 different allowed recordings'] = all(len(set(h)) == STEPS for h in s.history) and bool((s.acquired <= s.allowed).all())
    with torch.no_grad(): F = {k: x.flatten(0, 1) for k, x in B.items() if k not in ('reward', 'score')}; L = agent.logits(F).log_softmax(1).gather(1, F['action'][:, None])[:, 0]; ok['same chances again when learning'] = float((L-F['logp']).abs().max()) < .02
    # turned back, a turned picture and its facts are the original
    v = s.view(); x = w.inputs(v); 
    for q, (k, f, i) in enumerate(SYM):
        z = w.turned(x, x['facts'][..., 0], torch.full((12,), q, device=w.d)); back = torch.empty_like(z['facts']); back[:, w.inv[q]] = z['facts']; m = z['image'].flip(-1) if f else z['image']; ok[f'position {q} turned back'] = torch.equal(back, x['facts']) and torch.equal(torch.rot90(m, -k, (-2, -1)), x['image'])
    xy = OPT.sensors/500          # the picture of the PZTs and the numbers of the options turn the same way
    for q, (k, f, i) in enumerate(SYM):
        g = torch.zeros(1, 1, 50, 50); g[0, 0, int(xy[OPT.tx[i[3]]][1]*50), int(xy[OPT.tx[i[3]]][0]*50)] = 1; m = torch.rot90(g, k, (-2, -1)); m = m.flip(-1) if f else m; y, p = divmod(int(m.flatten().argmax()), 50); ok[f'position {q} picture and options agree'] = abs(p-xy[OPT.tx[3]][0]*50) <= 1.01 and abs(y-xy[OPT.tx[3]][1]*50) <= 1.01
    fresh = Agent(w, 'a'); z = w.turned(x, fresh.prior(v.count, x), torch.zeros(12, dtype=torch.long, device=w.d)); p = fresh.logits(z).detach().softmax(1); ok['from zero: equal chances'] = float((p.amax(1)*z['ok'].sum(1)-1).abs().max()) < 1e-3
    b, W = Greedy(w, Agent(w, 'b', width_of(w))), w.ours; ok['version b starts with the choices of our adaptive AI'] = np.mean([i == j for i, j in zip(b(v), W(v))]) == 1.
    c1, c2 = Agent(w, 'b'), Agent(w, 'a'); n = lambda m: sum(p.numel() for p in m.net.parameters()); ok['same network size'] = n(c1) == n(c2) == sum(p.numel() for p in W.nets[0].parameters()); print('numbers in the network', n(c1), 'critic', sum(p.numel() for p in Critic(w).parameters()), 'width', width_of(w)); return ok


def same_as_before(w, plates=20):
    """Our adaptive AI, played with the copies on some checking plates, must give the saved scans. Two runs of the same program are not exactly equal either (rounding on the graphics card turns a near tie), so the average may differ by 0.001."""
    V = w.u.pool('adaptive_checking'); idx = list(range(plates)); b = ad.Bench(w.u.link, V, idx, case='real life', draw=0, differences=w.small); old = {r['plate']: r for r in read_json(safe.COPIES/'results/adaptive_and_lists_scans.json') if r['method'] == 'existing adaptive AI' and r['condition'] == 'all small' and r['senders'] == 'all' and r['repeat'] == 0}; d = []; same = 0
    for j in range(0, plates, 10):
        for r in ad.run(b, idx[j:j+10], w.ours, STEPS, 'all', 0, w.g): o = old[r['plate']]; same += r['recordings'] == o['recordings'][:STEPS]; d.append(np.mean(r['score'])-np.mean(o['score'][:STEPS]))
    return same, plates, float(abs(np.mean(d)))


if __name__ == '__main__':
    with guard('tiny test') as g:
        w = World(g).training(); s, n, d = same_as_before(w); print(f'our adaptive AI again: {s} of {n} scans with the same recordings, difference of the average score {d:.6f}', flush=True); K = checks(w); [print('ok  ' if v else 'BAD ', k) for k, v in K.items()]; t = time.time(); m0 = w.maps_made; w.aside_score(w.ours); te = time.time()-t; T = {}
        for v in 'ab':
            agent = Agent(w, v, width_of(w) if v == 'b' else 1.); critic = Critic(w); o, q = torch.optim.Adam(agent.parameters(), 3e-4), torch.optim.Adam(critic.parameters(), 1e-3); 
            for r in range(2):
                rng = np.random.default_rng(seed_of('tiny', r)); gen = torch.Generator(w.d).manual_seed(r); t = time.time(); p = rng.choice(w.practice, 80, False).tolist(); A = w.play(w.scans(rng, p[:68], f'tiny {r}', True), agent, gen); t1 = time.time(); C = w.play(w.scans(rng, p[68:], f'tiny {r}', False), agent, gen); t2 = time.time(); m = learn(agent, critic, o, q, {k: torch.cat([A[k], C[k]]) for k in A}, gen); torch.cuda.synchronize(); T[v] = [round(z, 2) for z in (t1-t, t2-t1, time.time()-t2)]
            print(v, 'seconds with healthy scan, without, learning:', T[v], {k: m[k] for k in ('kl', 'entropy', 'updates')}, flush=True)
        save_json(safe.RESULTS/'tiny.json', dict(checks={k: bool(v) for k, v in K.items()}, same=[s, n, d], seconds_per_test=te, seconds_per_round=T, maps_per_round=2400, made=now())); print('one test on the plates set aside', round(te, 1), 's; peak', round(torch.cuda.max_memory_allocated()/2**30, 1), 'GB', flush=True)
        if not all(K.values()) or d > .001: sys.exit('a check failed')
