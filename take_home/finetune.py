"""Later, at home: a small fine-tuning of the reconstruction AI with REAL scans of P02 and P06, also on a card with 8 GB. The frozen AI is only read; the new one gets its own file. README.md, "Fine-tuning".

  python -m take_home.finetune plan     PLAN.json          what would be used, nothing is trained
  python -m take_home.finetune train    PLAN.json          continues after a stop
  python -m take_home.finetune compare  PLAN.json          frozen AI against new AI: real test plates and the 105 simulated checking plates

How: most steps are ordinary simulated examples, so the AI forgets nothing; a share of the steps uses the real scans, every time with other recordings, turned or mirrored, and with a little new noise. The learning rate is small.
The scales, the start map and all steps before the AI stay as they were."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from reconstruction_ai.large.core import OPT, Guard, T, save_json, save_torch, seed_of
from reconstruction_ai.large.examples import Batches, truth_maps, turn
from reconstruction_ai.large.fit import batch_loss, loss_from, more_often, optimizer_for
from reconstruction_ai.large.store import Pool, Store

from .ai import AIs, ai_folder

DEFAULT = dict(name='real_1', plates='../finetune/plates', out='../finetune/results', steps=3000, lr=5e-5, real_share=.25, batch=24, recordings_per_step=600, plates_on_gpu=300, save_every=250, seed=1, max_gpu_hours=6., train=[], test=[])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


class RealScans:
    """Measured scans with known holes -> examples in the same form as Batches."""

    def __init__(self, ais, rows, base):
        from .scans import load
        self.a = ais; self.items = []
        for r in rows:
            s = load((base/r['folder']).resolve(), ais); ok = s['there_new'] & s['there_healthy'] & (s['reason'] == 0) & (s['healthy_bad'] == 0)
            if ok.sum() < 70: raise SystemExit(f"{r['folder']}: only {ok.sum()} good recordings. For training at least 70 are needed, all 280 are best.")
            t = lambda v: torch.as_tensor(np.nan_to_num(v), device=ais.d, dtype=torch.float32); self.items.append(dict(name=r['folder'], new=t(s['new']), healthy=t(s['healthy']), ok=torch.as_tensor(ok, device=ais.d), truth=truth_maps(r['holes'], ais.d), holes=r['holes'], notes=s['notes'], good=int(ok.sum())))

    def __call__(self, batches, rng, c):
        """One batch: the same number of recordings for every example, as in the ordinary training."""
        d = self.a.d; k, flip, inv = batches.sym[rng.integers(8)]; m = int(min(round(math.exp(rng.uniform(math.log(3), math.log(70.49)))), min(int(i['ok'].sum()) for i in self.items))); b = min(c['batch'], max(2, c['recordings_per_step']//m)); raw, base, pick, maps = [], [], [], []
        for _ in range(b):
            q = self.items[rng.integers(len(self.items))]; can = q['ok'][inv].nonzero()[:, 0].cpu().numpy(); p = torch.tensor(rng.choice(can, m, replace=False), device=d); o = inv[p]; x, h = q['new'][o], q['healthy'][o]; e = lambda y: y+.01*y.square().mean(1, keepdim=True).sqrt()*torch.randn_like(y); raw.append(e(x)); base.append(e(h)); pick.append(p); maps.append(turn(q['truth'][None], k, flip)[0])
        prep = self.a.link.prep; has = torch.tensor(rng.random(b) >= .15, device=d); mask = torch.ones(b, m, dtype=torch.bool, device=d); obs, _ = prep(torch.stack(raw), torch.stack(base), torch.stack(pick), mask, self.a.group.expand(b, -1, -1), self.a.phase.expand(b, -1, -1), has); return obs, torch.stack(maps)


class Plan:
    def __init__(self, path):
        self.path = Path(path).resolve(); given = json.loads(self.path.read_text(encoding='utf-8-sig')); given.pop('what', None)
        if (u := set(given)-set(DEFAULT)): raise SystemExit(f'{path}: unknown entries {sorted(u)}')
        self.c = c = {**DEFAULT, **given}; self.base = self.path.parent; self.out = (self.base/c['out']).resolve(); self.file = self.out/f"{c['name']}.pt"; self.live = self.out/f"{c['name']}.live.pt"; self.frozen = ai_folder()/'reconstruction_ai.pt'
        if {str(Path(r['folder'])) for r in c['train']} & {str(Path(r['folder'])) for r in c['test']}: raise SystemExit('a plate is in train and in test: then the test says nothing')
        for r in c['train']+c['test']:
            for h in r['holes']:
                if len(h) != 4 or not (0 < h[0] < 500 and 0 < h[1] < 500 and 5 <= h[2] <= 60 and 0 < h[3] < 3.175): raise SystemExit(f"{r['folder']}: holes are [x, y, width, depth] in mm, for example [205, 240, 30, 1.5]")

    def settings(self, frozen):
        s = copy.deepcopy(frozen); c = self.c; t = s['training']; t.pop('start_from', None); t.update(steps=c['steps'], lr=c['lr'], batch=c['batch'], recordings_per_step=c['recordings_per_step'], plates_on_gpu=c['plates_on_gpu'], seed=c['seed']); s['limits']['gpu_hours'] = c['max_gpu_hours']; return s

    def guard(self, s): self.out.mkdir(parents=True, exist_ok=True); return Guard(s, f"fine-tuning {self.c['name']}", self.out/'gpu_hours.jsonl')

    def show(self): c = self.c; print(json.dumps(c, indent=1)); print('new file:', self.file, '\nfrozen AI (only read):', self.frozen, sha(self.frozen)[:16])


def train(P, limit=None):
    c = P.c
    if P.file.exists(): raise SystemExit(f'{P.file} is there already. Choose another name in the plan; nothing is overwritten.')
    if not c['train']: raise SystemExit('the plan names no real scans in "train"')
    A = AIs('cuda'); s = P.settings(A.link.settings); before = sha(P.frozen)
    with P.guard(s) as g:
        S = Store((P.base/c['plates']).resolve()); a = S.part('reconstruction_training'); real = RealScans(A, c['train'], P.base); [print(f"{i['name']}: {i['good']} good recordings, holes {i['holes']}", *i['notes'], sep='\n  ') for i in real.items]
        pool = Pool(S, a, c['plates_on_gpu'], seed=c['seed']); pool.show_more(more_often(S, a, s)); prep = A.link.prep; net = A.link.models[0].train().requires_grad_(True); opt, sched = optimizer_for(net, s); B = Batches(pool, prep, s); rng = np.random.default_rng(seed_of('fine-tuning at home', c['seed'])); gen = torch.Generator('cuda').manual_seed(seed_of('fine-tuning at home, noise', c['seed'])); torch.manual_seed(c['seed']); step = 0; stamp = hashlib.sha256(json.dumps([{k: v for k, v in c.items() if k not in ('out', 'max_gpu_hours')}, before]).encode()).hexdigest()[:16]
        if P.live.exists():
            z = torch.load(P.live, map_location='cpu', weights_only=False)
            if z['stamp'] != stamp: raise SystemExit(f'{P.live} belongs to another plan: use a new name')
            net.load_state_dict(z['model']); opt.load_state_dict(z['opt']); sched.load_state_dict(z['sched']); pool.resume(z['pool']); rng.bit_generator.state = z['rng']; gen.set_state(z['gen']); torch.set_rng_state(z['cpu']); torch.cuda.set_rng_state(z['cuda']); step = z['step']; print('continuing at step', step)
        def keep(): save_torch(P.live, dict(stamp=stamp, model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), pool=pool.state(), rng=rng.bit_generator.state, gen=gen.get_state(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(), step=step))
        t0 = time.time(); total = dict(simulated=[], real=[]); end = min(c['steps'], limit or c['steps'])
        try:
            while step < end:
                if rng.random() < c['real_share']: obs, maps = real(B, rng, c); L = loss_from(net(obs), obs, maps)[0]; kind = 'real'
                else: obs, maps = B(rng, gen, step/c['steps']); L = batch_loss(net, obs, maps, B, s['training'].get('measure')); kind = 'simulated'
                opt.zero_grad(set_to_none=True); L.backward(); n = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                if not torch.isfinite(n): raise ArithmeticError(f'the training broke at step {step}')
                opt.step(); sched.step(); step += 1; total[kind].append(float(L)); pool.exchange(s['training']['new_plates_per_step'])
                if step % 10 == 0: g.check()
                if step % 50 == 0 or step == end: print(step, {k: round(float(np.mean(v)), 3) for k, v in total.items() if v}, f'{time.time()-t0:.0f} s, most GPU memory {torch.cuda.max_memory_reserved()/2**30:.1f} GB', flush=True); total = dict(simulated=[], real=[])
                if step % c['save_every'] == 0: keep()
        except (KeyboardInterrupt, SystemExit, Exception): keep(); print('saved at step', step, '- give the same command to continue'); raise
        keep()
        if step < c['steps']: return print('stopped on purpose at step', step)
        z = torch.load(P.frozen, map_location='cpu', weights_only=True); p = json.loads(z['provenance']); p.update(name=c['name'], fine_tuned_from=before, real_scans=[r['folder'] for r in c['train']], real_holes=[r['holes'] for r in c['train']], fine_tuning=c); save_torch(P.file, dict(z, model={k: v.cpu() for k, v in net.state_dict().items()}, provenance=json.dumps(p))); assert sha(P.frozen) == before; print('finished:', P.file)


def compare(P):
    """Real test plates: 20 random choices of 35 and 70 recordings each. Simulated: the 105 checking plates, 35 and 70 recordings, small differences."""
    from reconstruction_ai.large.prepare import maps_of
    from reconstruction_ai.large.retrain import condition
    from reconstruction_ai.large.score import Judge, judge
    c = P.c; A = AIs('cuda'); new = AIs('cuda', reconstruction=P.file); s = P.settings(A.link.settings); out = {}
    with P.guard(s) as g:
        real = RealScans(A, c['test'], P.base) if c['test'] else None; S = Store((P.base/c['plates']).resolve()); n = S.part('reconstruction_checking'); mean = lambda R: dict(holes_found_percent=100*float(np.sum([sum(r['found']) for r in R])/max(1, sum(len(r['found']) for r in R))), false_holes_per_100_scans=100*float(np.mean([r['facts'][2] for r in R])), map_score=float(np.mean([r['score'] for r in R])))
        for name, a in (('frozen AI', A), ('fine-tuned AI', new)):
            q = out[name] = {}
            for i in real.items if real else ():
                J = Judge(i['holes']); ok = i['ok'].nonzero()[:, 0].cpu().numpy(); sets = [np.random.default_rng(seed_of('compare', i['name'], r)).permutation(ok)[:k].tolist() for k in (35, 70) for r in range(20)]; m = maps_of(a.link.models, a.link.prep, i['new'], i['healthy'], a.group, a.phase, sets); R = [J(m, h) for h in range(len(sets))]; q[i['name']] = {f'{k} recordings': mean(R[j:j+20]) for j, k in ((0, 35), (20, 70))}; g.check()
            R = [r for j in range(0, len(n), 40) for r in judge(a.link.models, a.link.prep, Pool(S, n[j:j+40], len(n[j:j+40])), a.link.settings, ('real life',), (35, 70), ('all',), 1, g, differences=condition('all small', a.link.settings['differences']))]; q['105 simulated checking plates'] = {f'{k} recordings': mean([r for r in R if r['count'] == k]) for k in (35, 70)}
    save_json(P.out/f"{c['name']}_compared.json", out); print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser(prog='python -m take_home.finetune'); p.add_argument('what', choices=('plan', 'train', 'compare')); p.add_argument('plan'); p.add_argument('--steps', type=int, help='stop after this step, to try it out'); a = p.parse_args(); P = Plan(a.plan); P.show()
    if a.what == 'train': train(P, a.steps)
    if a.what == 'compare': compare(P)


if __name__ == '__main__': main()
