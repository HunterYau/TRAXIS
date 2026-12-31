"""The comparison on the 52 checking plates and the verdict by the rule of PLAN.md. Written before any RL result.
  play    the trained RL AIs on 52 plates x 5 draws, and plate P05 (draw 4) for the pictures. Graphics card
  report  tables, ranges and the verdict from saved scans. No graphics card, nothing is chosen here"""
from .ppo import *  # noqa: F401,F403
import sys

from reconstruction_ai.large import benchmarks as bm

RL = dict(a=('rl_a_0',), b=('rl_b_0', 'rl_b_1')); OURS = 'existing adaptive AI'; PATTERN = 'planned pattern'; OTHERS = (OURS, PATTERN, 'new fixed list', 'old fixed list', 'uncertainty rule', 'random'); DRAWS = 5; TYPICAL = 4; NAMES = dict(a='RL from zero', b='RL from our adaptive AI')


def policy(w, name):
    f = safe.WORK/f'{name}.pt'
    if f.exists(): return finished(w, name)
    z = torch.load(safe.WORK/f'{name}.live.pt', map_location=w.d, weights_only=False); a = Agent(w, z['made']['version'], z['made']['width']); a.load_state_dict(z['best'][1]); print(name, 'was not finished: best version up to round', z['round'], flush=True); return Greedy(w, a)


def play(names=None):
    from reconstruction_ai.large.store import Pool, Store
    with guard('comparison') as g:
        w = World(g); V = w.u.pool('adaptive_checking'); assert len(V) == 52; names = names or [n for k in 'ab' for n in RL[k]]; P = {n: policy(w, n) for n in names}
        for d in range(DRAWS):
            b = None
            for n in names:
                f = safe.RESULTS/'scans'/f'{n}-{d}.json'
                if f.exists(): continue
                b = b or ad.Bench(w.u.link, V, range(52), case='real life', draw=d, differences=w.small); rows = [r for j in (0, 26) for r in ad.run(b, range(j, j+26), P[n], STEPS, 'all', d, g, n)]; f.parent.mkdir(exist_ok=True); save_json(f, [dict(plate=r['plate'], method=n, condition='all small', senders='all', repeat=d, damaged=True, score=r['score'], steps=r['steps'], defects=r['defects'], recordings=[int(o) for o in r['recordings']]) for r in rows]); print(n, 'draw', d, 'played', flush=True)
        S = Store(str(places(load_settings(safe.COPIES/'settings.json'))['dataset']).rstrip('/')+'-real'); Q = Pool(S, range(len(S)), len(S)); at = [i for i, k in enumerate(Q.ids) if k.endswith('P05')]; assert len(at) == 1; b = ad.Bench(w.u.link, Q, at, case='real life', draw=TYPICAL, differences=w.small); J = Judge(b.defects[0])
        for n, p in (*P.items(), ('ours', w.ours)):
            s = ad.Scans(b, [0]); loss, score, found, false = [], [], [], []
            if hasattr(p, 'reset'): p.reset([SimpleNamespace(id=b.ids[0], defects=b.defects[0])], [0])
            for _ in range(STEPS): s.acquire(p(s.view())); m = {k: v.float().cpu() for k, v in s.maps().items()}; q = J(m, 0); loss.append(m['loss'][0].numpy()); score.append(q['score']); found.append(sum(q['found'])); false.append(int(q['facts'][2]))
            np.savez_compressed(safe.RESULTS/f'p05_{n}.npz', loss=np.array(loss, np.float32), score=score, found=found, false=false, path=s.history[0])
        old = np.load(safe.COPIES/'pictures/p05_adaptive.npz'); new = np.load(safe.RESULTS/'p05_ours.npz'); print('P05, our adaptive AI against the saved scan: largest score difference', float(np.abs(old['score'][TYPICAL]-new['score']).max()), flush=True); print('ALL PLAYED', flush=True)


def saved_scans():
    """All scans of the comparison, exactly one per plate and draw. Both seeds of b count as one method ('b'); every seed is also there alone."""
    R = [r for f in ('adaptive_and_lists_scans', 'pattern_scans') for z in [read_json(safe.COPIES/f'results/{f}.json')] for r in (z['rows'] if isinstance(z, dict) else z) if r['condition'] == 'all small' and r['senders'] == 'all' and r['method'] in OTHERS]; R = [dict(r, score=r['score'][:STEPS], steps=r['steps'][:STEPS], recordings=r['recordings'][:STEPS]) for r in R]
    for v, names in RL.items():
        for n in names:
            for d in range(DRAWS): z = read_json(safe.RESULTS/f'scans/{n}-{d}.json'); R += z; R += [dict(r, method=v) for r in z]
    want = {(p, d) for p in {r['plate'] for r in R if r['method'] == OURS} for d in range(DRAWS)}; assert len(want) == 260; count = {}
    for r in R: k = r['method'], r['plate'], r['repeat']; count[k] = count.get(k, 0)+1; assert len(r['score']) == STEPS and np.isfinite(r['score']).all()
    for m in {r['method'] for r in R}: n = 2 if m == 'b' else 1; assert {k[1:] for k in count if k[0] == m} == want and all(v == n for k, v in count.items() if k[0] == m), m
    return R


def verdict(i): return 'RL is better' if i['low'] > 0 else 'RL is worse' if i['high'] < 0 else 'no proven difference'


def curve_facts(names):
    """Was RL still improving? Last quarter of the tests against the quarter before."""
    C = [read_json(safe.RESULTS/f'{n}.json') if (safe.RESULTS/f'{n}.json').exists() else read_json(safe.RESULTS/f'{n}.live.json') for n in names]; S = np.array([[q['score'] for q in c['curve']][1:21] for c in C]); q = S.shape[1]//4; gain = float((S[:, -q:].mean(1)-S[:, -2*q:-q].mean(1)).mean()); return dict(start=[c['curve'][0]['score'] for c in C], best=[max(q['score'] for q in c['curve']) for c in C], best_at_maps=[max(c['curve'], key=lambda q: q['score'])['maps'] for c in C], practice_maps=[c['curve'][-1]['maps'] for c in C], gain_of_last_quarter=gain, still_improving=gain >= .005, learning_rate=[c['rate'] for c in C])


def report():
    R = saved_scans(); X, T = bm.tidy(R); B = bm.report(R); ids = sorted(T); one, two = [[p for p in ids if len(T[p]) == k] for k in (1, 2)]; avg = lambda m, P: np.array([X[m][p]['score'].mean() for p in P]); G = {'all plates': ids, 'one hole': one, 'two holes': two}; out = dict(plates={k: len(v) for k, v in G.items()}, methods={}, lead={}, verdict={}, curve={v: curve_facts(n) for v, n in RL.items()})
    for m in X:
        t = X[m]; f = {}
        for g, P in G.items():
            r = {k: v for k, v in dict(average_score=float(avg(m, P).mean())).items()}; c = {k: bm.share_curve(t, P, k) for k in ('goal1', 'goal2')}; r.update(recordings_goal_1=bm.needed(c['goal1'], bm.RULES['share_goal1']), recordings_goal_2=bm.needed(c['goal2'], bm.RULES['share_goal2'])); H = np.array([[t[p]['found'].mean((0, 2))*len(T[p]), t[p]['false'].mean(0)] for p in P]); n = sum(len(T[p]) for p in P); r.update({f'found_percent_after_{k}': float(100*H[:, 0, k-1].sum()/n) for k in (3, 5, 10, 20, 30)}, false_per_100_scans_after_10=float(100*H[:, 1, 9].mean()), false_per_100_scans_after_30=float(100*H[:, 1, 29].mean()), false_per_100_maps=float(100*H[:, 1].mean())); f[g] = r
        out['methods'][m] = f
    for m in (*RL, *(n for v in RL.values() for n in v), PATTERN, 'new fixed list', 'old fixed list', 'random'): out['lead'][m] = {g: ad.interval(avg(m, P)-avg(OURS, P)) for g, P in G.items()}
    for v in RL: out['verdict'][v] = verdict(out['lead'][v]['all plates'])
    old = read_json(safe.COPIES/'results/choice.json')['scores'][OURS]; out['our_adaptive_AI_as_saved_before'] = old; assert abs(out['methods'][OURS]['all plates']['average_score']-old) < 1e-4; check = B['groups']['all plates']['methods']; assert all(abs(check[m]['average_score']-out['methods'][m]['all plates']['average_score']) < 1e-9 and check[m]['recordings_until_80_percent_reached_goal_1'] == out['methods'][m]['all plates']['recordings_goal_1'] for m in X)
    led = [json.loads(l) for l in (safe.RESULTS/'gpu_ledger.jsonl').read_text().splitlines()]; out['gpu_hours'] = sum(q['seconds'] for q in led)/3600; save_json(safe.RESULTS/'comparison.json', out)
    print(f"{'':26s}{'score':>7s}{'lead':>9s}{'95% range':>20s}{'goal 1':>8s}{'goal 2':>8s}{'1 hole':>8s}{'2 holes':>8s}{'found10':>8s}{'found30':>8s}{'false30':>8s}")
    for m in ('a', 'b', 'rl_b_0', 'rl_b_1', *OTHERS):
        z = out['methods'][m]; a = z['all plates']; l = out['lead'].get(m, {}).get('all plates'); print(f"{NAMES.get(m, m):26s}{a['average_score']:7.3f}"+(f"{l['difference']:+9.4f}{l['low']:+11.4f}{l['high']:+9.4f}" if l else ' '*29)+f"{a['recordings_goal_1']!s:>8s}{a['recordings_goal_2']!s:>8s}{z['one hole']['average_score']:8.3f}{z['two holes']['average_score']:8.3f}{a['found_percent_after_10']:8.1f}{a['found_percent_after_30']:8.1f}{a['false_per_100_scans_after_30']:8.1f}")
    print('verdict', out['verdict'], '\ncurve', out['curve'], '\nGPU hours', round(out['gpu_hours'], 2)); [print(v, g, out['lead'][v][g]) for v in RL for g in G]


if __name__ == '__main__': play() if sys.argv[1:] != ['report'] else report()
