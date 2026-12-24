"""TEST 4: first look at S1, S2 and S1S3, a second version with a little practice on physics-simulated plates, and stress tests.

  python -B -m rehearsal.test4 choose     settings of the second version: practice on one-defect only, check on the defect that only two-defects has
  python -B -m rehearsal.test4 adapt      makes the second version of every model
  python -B -m rehearsal.test4 plan       writes down everything that will be reported
  python -B -m rehearsal.test4 freeze     fingerprints of code, settings, models and plans -> results/frozen.json; opens the sealed plates
  python -B -m rehearsal.test4 pick       Test 3's one planned run on its 60 test plates (needs the freeze)
  python -B -m rehearsal.test4 final      the one run on the physics-simulated plates
  python -B -m rehearsal.test4 stress     stress tests on new artificial plates"""
import argparse
import gc
import json

import numpy as np
import torch

from adaptive_ai.compare import interval
from adaptive_ai.methods import Random, Rule
from adaptive_ai.rule import choose as best_of
from adaptive_ai.score import SmoothTruth, combine

from .common import CFG, FROZEN, Guard, HERE, OPT, OUT, RESULTS, ROOT, clean, main, now, save_json, save_torch, sealed_ok, seed_of
from .connect import KEYS, Judge, RealScans, encode_plates
from .pick import LISTS, RULE, STEPS, check_new, compare, curve, digest, geometry, link_up, load_selector, models_used, read, scan, summary_of
from .plates import SYMMETRY, WORLD, Plates, truth_maps, turn
from .recon import OPTIONS, Batches, judge_split, shared_scale, table, train
from .test1 import physics_plates, verdict

PLAN = RESULTS/'test4_plan.json'; CHOICE = RESULTS/'test4_second_version.json'; LEVELS = RESULTS/'test3_plan.json'
TRIES = [dict(lr=lr, steps=n, physics=f) for lr, n, f in ((3e-5, 400, .3), (1e-4, 400, .3), (1e-4, 1000, .3), (3e-4, 600, .3), (1e-4, 1000, .6))]


def practice(plates, share, link_ctx, batch=16):
    """Mixes physics-simulated practice plates into training: random recordings, all 8 symmetries of the square plate, sometimes no healthy recording."""
    x = [p['obs']['signals'][0] for p in plates]; opt = [np.array(p['options']) for p in plates]; truth = torch.stack([truth_maps(p['defects']) for p in plates]); inv = [(k, f, np.asarray(q)) for k, f, q in SYMMETRY]
    def make(rng, step):
        if rng.random() >= share: return None
        m = int(np.exp(rng.uniform(0, np.log(70.4)))); k, flip, perm = inv[rng.integers(8)]; w = rng.integers(0, len(plates), batch); pick = [rng.permutation(len(opt[i]))[:m] for i in w]; s = torch.stack([x[i][torch.tensor(q, device='cuda')] for i, q in zip(w, pick)]).clone(); has = torch.tensor(rng.random(batch) >= .15, device='cuda'); s[:, :, 1] *= has[:, None, None]; new = torch.tensor(np.stack([perm[opt[i][q]] for i, q in zip(w, pick)]), device='cuda')
        return dict(signals=s, context=link_ctx[has.long()[:, None], new], observed=torch.ones(batch, m, dtype=torch.bool, device='cuda'), thickness_mm=torch.full((batch,), 3.175, device='cuda')), turn(truth[torch.tensor(w, device='cuda')], k, flip), m
    return make


def second(name, source, setting, names):
    scale = json.loads((RESULTS/'signal_scales.json').read_text()); P, _ = physics_plates('train', scale); P = [p for p in P if p['name'] in names]; ctx = link_up([source]).ctx
    train(name, seed_of('second version', source) % 1000, settings=dict(lr=setting['lr'], steps=setting['steps'], warmup=.1, validate_every=setting['steps']), init=OUT/f'models/{source}.pt', extra=practice(P, setting['physics'], ctx), model=vars(link_up([source]).models[0].config))
    del P, ctx; gc.collect(); torch.cuda.empty_cache()             # otherwise the next limit check takes the leftovers for another GPU job


def physics_scans(link, plates, healthy=True):
    """Encodings of physics-simulated plates in the adaptive AI's numbering; recordings that don't exist stay unavailable."""
    out = []
    for p in plates:
        x = p['obs']['signals'][0].clone(); o = torch.tensor(p['options'], device='cuda'); torch.testing.assert_close(p['obs']['context'][0], link.ctx[1, o], rtol=0, atol=1e-6); full = torch.zeros(OPT.n, 2, x.shape[-1], device='cuda'); full[o] = x; av = np.zeros(OPT.n, bool); av[p['options']] = True; e = link.encode(full); out.append(dict(p, enc=e, energy=full[:, 1].square().mean(1).sqrt()[None], available=av))
    return out


def physics_judge(link, plate, counts=(5, 10, 20), repeats=10):
    """All available recordings, and random smaller sets. The same sets for every model version."""
    J = Judge(plate['defects']); S = SmoothTruth(CFG, plate['defects'], 'cuda'); jobs = [('all', 0, plate['options'])]+[(n, r, np.random.default_rng(seed_of('physics subset', plate['id'], n, r)).permutation(plate['options'])[:n].tolist()) for n in counts for r in range(repeats)]; m = link.maps_of([j[2] for j in jobs], plate['enc'], [j[2] for j in jobs], [True]*len(jobs)); sm = S.score(S.sums_of_maps(m['probability'], m['loss'])); from .recon import details
    rows = [dict(plate=plate['name'], defects=len(plate['defects']), senders='physics', count=str(n), repeat=r, smooth=float(sm[i]), **J(m, i), **details(J, m, i)) for i, (n, r, _) in enumerate(jobs)]; return rows, {k: m[k][0].half().cpu() for k in KEYS}


def choose():
    """Practice on one-defect only (model m0), then look at two-defects: it holds one practised defect and one at a new place. No S plate is involved."""
    if CHOICE.exists(): print('already chosen'); return
    src = models_used()[0]; rows = []
    for i, s in enumerate([None, *TRIES]):
        name = f'try{i}'
        if s: second(name, src, s, ['one-defect'])
        with Guard(f'second version {name}') as g:
            link = link_up([name if s else src]); P = physics_scans(link, physics_plates('train', json.loads((RESULTS/'signal_scales.json').read_text()))[0]); two = next(p for p in P if p['name'] == 'two-defects'); R, _ = physics_judge(link, two, repeats=20); new = lambda r: any(abs(d['true'][0]-180) < 1 for d in r['matched']); V = Plates('validation'); t = table(judge_split(link, V, (10, 35), ('all', 'P1P2'), guard=g))
            rows.append(dict(setting=s, two_defects={n: dict(smooth_score=float(np.mean([r['smooth'] for r in R if r['count'] == n])), score=float(np.mean([combine(CFG, np.array(r['errors'])) for r in R if r['count'] == n])), new_defect_found=float(np.mean([new(r) for r in R if r['count'] == n])), false_alarms=float(np.mean([r['facts'][2] for r in R if r['count'] == n]))) for n in ('all', '20', '10', '5')}, artificial_validation_score=float(np.mean([r['score'] for r in t])))); print(clean(rows[-1]), flush=True)
    ok = [r for r in rows[1:] if r['artificial_validation_score'] >= rows[0]['artificial_validation_score']-.03] or rows[1:]; best = max(ok, key=lambda r: np.mean([v['smooth_score'] for v in r['two_defects'].values()]))
    save_json(CHOICE, clean(dict(rule='highest average smooth score on two-defects (all, 20, 10, 5 recordings) after practising on one-defect only, among settings that lose at most 0.03 on artificial validation plates', chosen=best['setting'], tried=rows, made=now(), note='S1, S2 and S1S3 were not used')))


def adapt():
    s = json.loads(CHOICE.read_text())['chosen']
    for n in models_used(): second(f'{n}_practised', n, s, ['one-defect', 'two-defects'])


def plan(selector='s0', levels=None):
    if PLAN.exists(): print('already written'); return
    t = json.loads((RESULTS/'compare_val.json').read_text())['senders']['all']['damaged']; top = max(r['curve'][-1] for r in t.values()); levels = [round(x, 2) for x in np.linspace(.1, max(.2, np.floor(top*20)/20), 5)]
    save_json(LEVELS, dict(written=now(), plates='60 new artificial pick_test plates', methods=['random', 'random without reverses', 'fixed list', 'uncertainty rule', 'adaptive AI', 'cheating oracle on 12 damaged plates'], main='average strict map score over measurements 1-30, damaged plates, all senders, adaptive AI minus random without reverses, paired 95% interval from resampling plates', random_repeats=10, counts=[1, 2, 3, 5, 8, 12, 20, 30], score_levels=levels, how_levels_were_set='five even steps up to the best validation score after 30 measurements', senders=['all', 'P1', 'P1P2'], selector=selector, healthy_plates='reported separately'))
    save_json(PLAN, dict(written=now(), reconstruction='originals and practised copies on S1, S2, S1S3: all available recordings, and 5, 10 and 20 (10 random sets per plate, the same for both versions); one-defect and two-defects separately because they were used to adjust the artificial signals and to practise', did_practice_help='difference in map score and smooth score, practised minus original, per plate and count; three plates, so no significance claim', adaptive='originals only; choosing from existing recordings, measurements 1-20, against random without reverses (20 repeats) and the uncertainty rule', stress=dict(noise='3 x', sensor_strength='sd 10% instead of 5%', time_stretch='waves 1% slower, healthy recording not stretched', missing_pzt='P3 neither sends nor receives', no_healthy_recording='flag set'), practice_plates_only_had='defects 40 mm wide and 2 mm deep'))


def fingerprints():
    code = sorted(p for d in ('rehearsal', 'adaptive_ai', 'reconstruction_ai', 'plate_recordings', 'traxis') for p in (ROOT/d).glob('*.py') if p.name not in ('plots.py',)); t = lambda q: {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name: digest([p]) for p in q}
    return dict(code=t(code), settings=t([*sorted((ROOT/'adaptive_ai/configs').glob('*.json')), RULE, LISTS, RESULTS/'signal_scales.json', RESULTS/'change_level.json', PLAN, LEVELS, CHOICE]), models={n: digest([OUT/f'models/{n}.pt']) for m in models_used() for n in (m, f'{m}_practised')}, selector={n: digest([OUT/f'pick/{n}.pt']) for n in [json.loads(LEVELS.read_text())['selector']]}, plates={s: digest([OUT/f'artificial/{s}.pt']) for s in ('test', 'pick_test', 'stress')})


def freeze():
    if FROZEN.exists(): raise SystemExit('already frozen')
    save_json(FROZEN, dict(frozen=now(), **fingerprints()))


def check_frozen():
    sealed_ok(); f = json.loads(FROZEN.read_text()); f.pop('frozen')
    if json.loads(json.dumps(fingerprints())) != f: raise SystemExit('something changed after the freeze')


def pick_final():
    check_frozen(); p = json.loads(LEVELS.read_text())
    from adaptive_ai.adapter import check_final_test
    link = link_up(); meta = json.loads(torch.load(OUT/f"pick/{p['selector']}.pt", weights_only=True)['meta']); check_final_test(Plates('pick_test', 'cpu').ids, meta, [i for q in link.provenance for i in q['training_groups']+q['validation_groups']]); del link
    if not (RESULTS/'compare_final.json').exists(): compare('pick_test', 'final', [p['selector']], p['random_repeats'], guard_name='test 3 final')
    oracle(); summary_of('pick_test', 'final', levels=p['score_levels'])


def oracle(split='pick_test', n=12):
    """Greedy and cheating: tries every remaining recording and looks at the true defects. A reference, not a limit."""
    f = OUT/f'pick/oracle_{split}.pt'
    if f.exists(): return
    with Guard('oracle') as g:
        link = link_up(); P = Plates(split); idx = [i for i, d in enumerate(P.defects) if len(d)][:n]; enc, en = encode_plates(link, P, idx); s = RealScans(link, enc, en, range(len(idx))); T = [SmoothTruth(CFG, P.defects[i], 'cuda') for i in idx]; J = [Judge(P.defects[i]) for i in idx]; E = np.zeros((len(idx), STEPS, 7)); F = E.copy(); M = E[..., 0] > 0
        for k in range(STEPS):
            pick = []
            for i, t in enumerate(T): o = np.flatnonzero((s.allowed & ~s.acquired)[i].cpu().numpy()); o = o[~np.isin(OPT.reverse[o], s.history[i])]; pick.append(int(o[int(s.what_if(i, o, t)[0].argmax())])); g.check()
            s.acquire(pick); m = s.maps()
            for i, j in enumerate(J): r = j(m, i); E[i, k], F[i, k], M[i, k] = r['errors'], r['facts'], r['met']
        save_torch(f, [dict(method='oracle (cheating)', view='normal', senders='all', plate=P.ids[p], draw=0, repeat=0, options=np.array(s.history[i]), errors=E[i], facts=F[i], met=M[i], fallbacks=0, seconds=0.) for i, p in enumerate(idx)])
        R = read('final' if split == 'pick_test' else 'val', 'all'); ids = [P.ids[i] for i in idx]; out = {m: float(curve([r for r in R if r['method'] == m and r['plate'] in ids]).mean()) for m in sorted({r['method'] for r in R})}; out['oracle (cheating)'] = float(curve(torch.load(f, weights_only=False)).mean()); save_json(RESULTS/f'oracle_{split}.json', dict(plates=ids, average_score_1_to_30=out)); print(out)


def final(dry=False):
    """dry: the same code on one-defect and two-defects only, before the freeze."""
    if not dry: check_frozen()
    name = 'dry_run_test4' if dry else 'test4'
    if (RESULTS/f'{name}.json').exists(): raise SystemExit('already done once')
    with Guard(name) as g:
        scale = json.loads((RESULTS/'signal_scales.json').read_text()); A = ([] if dry else physics_plates('test', scale)[0])+physics_plates('train', scale)[0]; N = models_used(); out = dict(made=now(), kind='PHYSICS-SIMULATED PLATES', unseen=['S1', 'S2', 'S1S3'], used_before=['one-defect', 'two-defects'], reconstruction={}, adaptive={}); keep = {}; rows = []
        for version, names in (('original', N), ('practised', [f'{n}_practised' for n in N])):
            link = link_up(names)
            for p in physics_scans(link, A):
                R, m = physics_judge(link, p); rows += [dict(r, version=version) for r in R]; keep[version, p['name']] = m; r = next(r for r in R if r['count'] == 'all'); sc = lambda q: float(combine(CFG, np.array(q['errors'])))
                out['reconstruction'].setdefault(p['name'], dict(true=p['defects'], recordings=len(p['options'])))[version] = dict(all_recordings=verdict(r), highest_probability=float(m['probability'].max()), by_count={n: dict(score=np.mean([sc(q) for q in R if q['count'] == n]), smooth_score=np.mean([q['smooth'] for q in R if q['count'] == n]), found_share=np.mean([len(q['matched'])/q['defects'] for q in R if q['count'] == n]), false_alarms=np.mean([q['facts'][2] for q in R if q['count'] == n]), dice=np.mean([1-q['errors'][1] for q in R if q['count'] == n])) for n in ('all', '20', '10', '5')}); g.check()
            if version == 'original':
                guess = link.maps_of([[]], None, [[]], [True]); geo = geometry(); sel = load_selector(json.loads(LEVELS.read_text())['selector'], geo)
                for p in physics_scans(link, A):
                    J = Judge(p['defects']); r = J(guess); out['reconstruction'][p['name']]['average_guess_score'] = float(combine(CFG, np.array(r['errors']))); res = {}
                    for method, pol, k in (('random without reverses', Random(OPT, False), 20), ('uncertainty rule', Rule(geo), 1), ('adaptive AI', sel, 1)):
                        s = RealScans(link, p['enc'], p['energy'], [0]*k, available=np.stack([p['available']]*k)); from types import SimpleNamespace as NS
                        if hasattr(pol, 'reset'): pol.repeats = list(range(k)); pol.reset([NS(id=p['id'])]*k, [0]*k)
                        T = SmoothTruth(CFG, p['defects'], 'cuda'); C, Q, H = [], [], []
                        for _ in range(20): s.acquire(pol(s.view(pol.needs_maps))); m = s.maps(); Q.append(T.score(T.sums_of_maps(m['probability'], m['loss'])).mean().item()); e = [J(m, i) for i in range(k)]; C.append(float(np.mean([combine(CFG, np.array(q['errors'])) for q in e]))); H.append(float(np.mean([1-q['facts'][1]/len(p['defects']) for q in e]))); g.check()
                        res[method] = dict(score_curve=C, smooth_curve=Q, found_curve=H, average_score_1_to_20=np.mean(C), average_smooth_1_to_20=np.mean(Q), choices=[OPT.name(o) for o in s.history[0]] if k == 1 else None)
                    out['adaptive'][p['name']] = res
        save_torch(OUT/f'{name}/maps.pt', {f'{a}/{b}': v for (a, b), v in keep.items()}); (OUT/f'{name}/rows.jsonl').write_text('\n'.join(json.dumps(clean(r)) for r in rows)); save_json(RESULTS/f'{name}.json', clean(out)); print(json.dumps(clean(out['reconstruction']), indent=1)); print({p: {m: (round(r['average_score_1_to_20'], 3), round(r['average_smooth_1_to_20'], 3)) for m, r in v.items()} for p, v in out['adaptive'].items()})


def stress(dry=False):
    if not dry: check_frozen()
    name = 'dry_run_stress' if dry else 'stress'
    if (RESULTS/f'{name}.json').exists(): raise SystemExit('already done')
    from .signals import Maker, load_fit
    with Guard('stress tests') as g:
        link = link_up(); P = Plates('pick_validation' if dry else 'stress'); check_new(link, P); geo = geometry(); sel = load_selector(json.loads(LEVELS.read_text())['selector'], geo); M = Maker(load_fit(), stretch=1.01); n = lambda y: (y.reshape(28, 5, -1)/P.unit[None, :, None].double()).reshape(140, -1).float(); slow_h = n(M.healthy()); slow = [(slow_h, n(M.change(d))) for d in P.defects]; no3 = (OPT.tx != 2) & (OPT.rx != 2); out = {}
        cases = {'normal': {}, '3x noise': dict(noise=3.), '10% sensor strength differences': dict(gain_sd=.10), '1% time stretch': dict(stretch=True), 'P3 missing': dict(missing=(2,)), 'no healthy recordings (flag set)': dict(healthy=False)}
        for case, c in cases.items():
            kw = {k: v for k, v in c.items() if k in ('noise', 'gain_sd')}; H = c.get('healthy', True); idx = list(range(6 if dry else len(P))); parts = [encode_plates(link, P, [i], 0, H, **kw, **(dict(stretched=slow[i]) if c.get('stretch') else {})) for i in idx]; enc = [[torch.cat([p[0][m][j] for p in parts]) for j in range(len(parts[0][0][m]))] for m in range(len(link.models))]; en = torch.cat([p[1] for p in parts])
            rows = [r for i in idx for r in judge_split(link, P, (10, 35), ('all',), [i], 3, g, H, missing=c.get('missing', ()), **kw, **(dict(stretched=slow[i]) if c.get('stretch') else {}))]; res = dict(reconstruction=table(rows)); av = no3 if c.get('missing') else None
            for method, pol, reps in (('random without reverses', Random(OPT, False), 5), ('uncertainty rule', Rule(geo), 1), ('adaptive AI', sel, 1)): R = [q for r in range(reps) for q in scan(link, P, idx, pol, 'all', 20, 0, [r]*len(idx), g, method, (enc, en), H, av)]; res[method] = dict(damaged=curve(R).mean(0).tolist(), average_1_to_20=float(curve(R).mean()), per_plate=curve(R).mean(1).tolist())
            res['adaptive AI minus random'] = interval(np.array(res['adaptive AI']['per_plate'])-np.array(res['random without reverses']['per_plate'])); out[case] = res; print(case, {k: round(v['average_1_to_20'], 3) for k, v in res.items() if isinstance(v, dict) and 'average_1_to_20' in v}, [(r['count'], r['found_share'], r['dice'], r['score']) for r in res['reconstruction']], flush=True)
        save_json(RESULTS/f'{name}.json', clean(dict(plates=f'{len(idx)} ARTIFICIAL plates ({P.split})', cases=out)))


if __name__ == '__main__': a = argparse.ArgumentParser(); a.add_argument('step', choices=('choose', 'adapt', 'plan', 'freeze', 'pick', 'final', 'stress', 'oracle_val', 'dry')); a.add_argument('--selector', default='s0'); v = a.parse_args(); main({'choose': choose, 'adapt': adapt, 'plan': lambda: plan(v.selector), 'freeze': freeze, 'pick': pick_final, 'final': final, 'stress': stress, 'oracle_val': lambda: oracle('pick_validation'), 'dry': lambda: (final(True), stress(True))}[v.step])
