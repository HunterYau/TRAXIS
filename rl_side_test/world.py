"""Practice scans for RL: the same plates, frozen reconstruction AI, effects, inputs and options as for our adaptive AI. Everything comes from the copies in TRAXIS-rl-results/copies."""
from . import safe  # noqa: F401, first: nothing can be written elsewhere
import json
from types import SimpleNamespace

import numpy as np
import torch

from adaptive_ai import selector as Sel
from adaptive_ai.setup import symmetries
from reconstruction_ai.large import adaptive as ad
from reconstruction_ai.large.core import Guard, OPT, digest, load_settings, places, read_json, seed_of
from reconstruction_ai.large.retrain import condition
from reconstruction_ai.large.score import Judge

STEPS = 30; ASIDE = 48; HOURS = 4.; MODEL_SHA = 'b84d02d54ad8fa878f76fa51b0f5d79323e574189a101dfaa1bb144b0a3d55d1'; SELECTOR_SHA = '60cd6ba8172651802e32844ecad168cc4e2c19bff41993eaf58244c1a19b769b'
SYM = [(k, f, np.argsort(p)) for k, f, p in symmetries(OPT)]; WEIGHT = torch.tensor([(STEPS-t)/STEPS for t in range(STEPS)])          # an improvement at recording t+1 stays for all recordings after it


def guard(task):
    s = load_settings(safe.COPIES/'settings.json'); s['limits']['gpu_hours'] = HOURS; return Guard(s, task, safe.RESULTS/'gpu_ledger.jsonl')


class World:
    def __init__(self, g):
        from reconstruction_ai.large.store import sha
        if sha(safe.COPIES/'reconstruction_tuned.pt') != MODEL_SHA or sha(safe.COPIES/'adaptive_selector.pt') != SELECTOR_SHA: raise SystemExit('the copies are not the frozen AIs')
        own = load_settings(safe.COPIES/'settings.json'); model = safe.COPIES/'reconstruction_tuned.pt'; s = json.loads(torch.load(model, map_location='cpu', weights_only=True)['settings']); s['adaptive'] = dict(own['adaptive'], conditions='real life', measurements=STEPS); s['limits'] = own['limits']; d = s['differences']          # as adaptive_final.Final.setup
        assert s['preparation']['version'] == 3 and d['on'] and s['adaptive']['real_life_share'] == .6 and s['adaptive']['hidden_healthy_scan'] == .15
        self.g = g; self.u = u = ad.Setup(places(own)['dataset'], [model], s, safe.WORK/'setup', g, safe.RESULTS); self.small = condition('all small', own['differences']); t = read_json(safe.COPIES/'adaptive_tables.json'); u.link.level = torch.tensor(t['change_level'], device=u.link.d, dtype=torch.float32)
        self.geo = u.geometry(t['rule'], t['sensitivity']); self.ours, meta = Sel.load(safe.COPIES/'adaptive_selector.pt', self.geo)
        if meta['tables'] != digest(t['rule'], t['sensitivity']) or meta['seed'] != 0: raise SystemExit('our adaptive AI does not fit its tables')
        self.inputs = self.ours.inputs; self.d = u.link.d; self.inv = torch.tensor(np.stack([i for *_, i in SYM]), device=self.d); self.maps_made = 0

    def training(self):
        """The 483 adaptive training plates; 48 of them are set aside."""
        self.P = P = self.u.pool('adaptive_training'); D = P.defects; self.aside = ad.balanced(D, ASIDE); self.practice = [i for i in range(len(P)) if i not in set(self.aside)]; assert len(P) == 483 and all(map(len, D)); return self

    # ------------------------------------------------------------ practice scans
    def scans(self, rng, plates, draw, healthy):
        """New practice scans, with the mix of the training of our adaptive AI."""
        b = len(plates); real = rng.random(b) < self.u.c['real_life_share']; bench = ad.Bench(self.u.link, self.P, plates, case=['real life' if v else 'normal' for v in real], draw=draw, healthy=healthy); return ad.Scans(bench, range(b), np.stack([ad.allowed(rng, x) for x in bench.have.cpu().numpy()]))

    def turned(self, x, prior, which):
        """Inputs as the policy sees them: every scan in its own turned or mirrored position. -> image, facts, globals, ok, prior"""
        inv = self.inv[which]; img = torch.empty_like(x['image'])
        for q in which.unique().tolist(): k, f, _ = SYM[q]; r = which == q; m = torch.rot90(x['image'][r], k, (-2, -1)); img[r] = m.flip(-1) if f else m
        pick = lambda v: v.gather(1, inv if v.dim() == 2 else inv[..., None].expand(-1, -1, v.shape[2])); return dict(image=img, facts=pick(x['facts']), globals=x['globals'], ok=pick(x['ok']), prior=pick(prior))

    @torch.no_grad()
    def play(self, s, agent, gen, turn=True):
        """Plays whole scans with chances (not always the best option). -> inputs, choices, chances [scans, 30, ...] and rewards"""
        b = len(s.at); J = [Judge(s.t.defects[i]) for i in s.at.tolist()]; which = torch.randint(8, (b,), device=self.d, generator=gen) if turn else torch.zeros(b, dtype=torch.long, device=self.d); out = []; score = [self.score(s, J)]
        for _ in range(STEPS):
            v = s.view(); x = self.inputs(v); z = self.turned(x, agent.prior(v.count, x), which); logits = agent.logits(z); a = torch.multinomial(logits.softmax(1), 1, generator=gen); logp = logits.log_softmax(1).gather(1, a)[:, 0]; s.acquire(self.inv[which].gather(1, a)[:, 0].tolist()); score.append(self.score(s, J)); z['image'] = z['image'].half(); out.append(dict(z, action=a[:, 0], logp=logp)); self.g.check()
        self.maps_made += b*STEPS; S = torch.tensor(np.array(score), dtype=torch.float32, device=self.d); r = ((S[1:]-S[:-1])*WEIGHT.to(self.d)[:, None]).T; return dict({k: torch.stack([q[k] for q in out], 1) for k in out[0]}, reward=r, score=S[1:].T)

    @staticmethod
    def score(s, J): m = {k: v.float().cpu() for k, v in s.maps().items()}; return [j(m, i)['score'] for i, j in enumerate(J)]

    # ------------------------------------------------------------ test on the plates set aside
    def aside_score(self, policy, size=24, draws=2):
        """Average score over 30 recordings, small differences, full real-life effects, all senders, always the most likely option."""
        if not hasattr(self, 'benches'): self.benches = [ad.Bench(self.u.link, self.P, self.aside, case='real life', draw=f'RL, plates set aside {d}', differences=self.small) for d in range(draws)]
        rows = [r for b in self.benches for j in range(0, ASIDE, size) for r in ad.run(b, range(j, min(j+size, ASIDE)), policy, STEPS, guard=self.g)]; return ad.mean_score(rows), rows
