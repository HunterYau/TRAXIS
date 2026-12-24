"""The shared input code of the improved models: same maps as the reader, same results as before, and lining up that works."""
import unittest

import numpy as np
import torch

from reconstruction_ai.model import ModelConfig, build_model
from reconstruction_ai.physics import physics_maps
from rehearsal.common import DT, KHZ, OPT, T
from rehearsal.connect import Linked
from rehearsal.feed import Feed, echo_table, estimate, line_up, maps_for, ratios
from rehearsal.recon import MODEL, loss_of

SCALE = dict(domain='traxis-artificial', observable='voltage_v', rms=1., per_frequency=[dict(frequency_hz=k*1e3, signal_rms=.5+.1*i, change_rms=.05+.02*i) for i, k in enumerate(KHZ)])
SMALL = dict(width=8, embedding=32, heads=4)


def link(**k): torch.manual_seed(0); return Linked([build_model(ModelConfig(**{**MODEL, **SMALL, **k})).cuda().eval()], SCALE)


def volts(seed=0): g = torch.Generator('cuda').manual_seed(seed); a = torch.randn(280, T, device='cuda', generator=g); return a, a+.1*torch.randn(280, T, device='cuda', generator=g)


def packets(f, delays, e=0., ratio=1.):
    """Bursts whose travel time grows by 1+e and whose inner waves shift by e * ratio * carrier * time."""
    t = np.arange(T)*DT; mid = 2.5/f; y = np.zeros(T)
    for d, a in delays: x = t-d*(1+e); y += a*np.where((x >= 0) & (x <= 5/f), np.sin(np.pi*x*f/5)**2, 0)*np.cos(2*np.pi*f*(t-mid)-2*np.pi*f*d*ratio*(1+e))
    return y


class FeedTests(unittest.TestCase):
    def test_same_maps_as_the_reader(self):
        L = link(); F = Feed(L, maps=True); raw, base = volts(); every = torch.arange(280, device='cuda'); x, di = F.signals(raw, base, every); P = F.parts(x, di, every); s = [3, 77, 140, 279, 201]
        mine = F.join([p[s].sum(0, keepdim=True) for p in P], torch.tensor([len(s)], device='cuda')); ratio = torch.tensor([[SCALE['per_frequency'][OPT.freq[o]]['change_rms']/SCALE['per_frequency'][OPT.freq[o]]['signal_rms'] for o in s]], dtype=torch.float64)
        o = dict(signals=x[s][None].double().cpu(), context=L.ctx[1, s][None].cpu(), observed=torch.ones(1, len(s), dtype=torch.bool), clock_s=torch.tensor([[[DT, 0.]]*len(s)], dtype=torch.float64), change_scale_ratio=ratio); want, st = physics_maps(o, F.entry, 128); self.assertEqual(st['valid_records'], dict(das=5, rapid=5)); np.testing.assert_allclose(mine.cpu().numpy(), want.numpy(), atol=2e-3)

    def test_current_models_give_the_same_results_as_before(self):
        L = link(); F = Feed(L); raw, base = volts(1); x, _ = F.signals(raw, base, torch.arange(280, device='cuda')); sets = [[5, 9, 200], [1], list(range(0, 70, 2))]; new = maps_for(L.models, F, raw, base, sets); old = L.maps_of(sets, L.encode(x), sets, [True]*3)
        for k in new: torch.testing.assert_close(new[k], old[k], atol=1e-5, rtol=1e-4)

    def test_result_depends_only_on_the_chosen_recordings(self):
        for kind, feed in ((dict(physics_mode='both', physics_skip=True), dict(maps=True)), (dict(architecture='accuracy', accuracy_version=2, accuracy_width=8, accuracy_embedding=16, heads=2, roi_count=0, accuracy_checkpoint=False, physics_mode='both'), dict(maps=True, accuracy=True)), (dict(physics_mode='both', physics_skip=True), dict(maps=True, lined_up=True)), (dict(arrival_lookup=True), dict(arrivals=True, lined_up=True))):
            torch.manual_seed(0); net = build_model(ModelConfig(**{**MODEL, **SMALL, **kind})).cuda().eval(); F = Feed(link(), **feed); raw, base = volts(2); s = [4, 90, 91]; a = maps_for([net], F, raw, base, [s, list(range(20))]); raw2 = raw.roll(9, 1)*3; raw2[s] = raw[s]; b = maps_for([net], F, raw2, base, [s])
            torch.testing.assert_close(a['loss'][:1], b['loss'], atol=1e-5, rtol=1e-3); c = maps_for([net], F, raw, None, [s]); self.assertTrue(torch.isfinite(c['loss']).all())

    def test_new_options_leave_the_old_model_unchanged(self):
        a, b = ModelConfig(**MODEL), ModelConfig(**MODEL, temporal_stride=32, physics_skip=False); torch.manual_seed(0); A = build_model(a); torch.manual_seed(0); B = build_model(b); self.assertEqual(A.state_dict().keys(), B.state_dict().keys()); self.assertEqual(build_model(ModelConfig(**{**MODEL, 'temporal_stride': 16, 'temporal_bins': 125})).encoder.temporal[:3](torch.zeros(1, 2, T)).shape[-1], 125)
        with self.assertRaises(ValueError): ModelConfig(**MODEL, physics_skip=True)

    def test_echo_positions(self):
        """Same A0 times as the physics maps, S0 checked by hand, later when waves are slower, and unknown without healthy recordings."""
        travel, wait = echo_table(128, 'cuda'); F = Feed(link(), maps=True, arrivals=True); torch.testing.assert_close(travel[:, 1], F.path, atol=1e-2, rtol=0); torch.testing.assert_close(wait[:, 1], F.start, atol=1e-3, rtol=0); travel, _ = echo_table(64, 'cpu'); o, cell = 137, 64*10+50; x, y = (50+.5)*500/64, (10+.5)*500/64; a, b = OPT.sensors[OPT.tx[o]], OPT.sensors[OPT.rx[o]]
        self.assertAlmostEqual(float(travel[o, 0, cell]), (np.hypot(x-a[0], y-a[1])+np.hypot(x-b[0], y-b[1]))/1e3/{100: 5328, 150: 5298, 200: 5253, 250: 5190, 300: 5104}[KHZ[OPT.freq[o]]]/DT, delta=.3)
        q = torch.tensor([[o], [o]], device='cuda'); m = torch.ones(2, 1, dtype=torch.bool, device='cuda'); s = F.observe(torch.zeros(2, 1, 2, T, device='cuda'), None, q, m, torch.tensor([True, False], device='cuda'), torch.tensor([.01, .01], device='cuda'))['echo_samples'][:, 0, 0, cell].cpu(); w = float(F.wait[o, 0]); self.assertAlmostEqual(float((s[0]-w)/(s[1]-w)), 1.01, places=4); self.assertAlmostEqual(float(s[1]-w), float(travel[o, 0, cell]), places=2)

    def test_lookup_reads_the_right_moment(self):
        """A signal that equals its own sample number must come back as the asked position."""
        A = build_model(ModelConfig(**{**MODEL, **SMALL}, arrival_lookup=True)).arrivals; A.steps = torch.nn.AvgPool1d(1, 2); ramp = (torch.arange(500.)*4).expand(2, 1, 500); at = torch.rand(2, 2, 64*64)*1980; torch.testing.assert_close(A.read(ramp, at), at, atol=2e-2, rtol=0); self.assertEqual(float(A.read(ramp, at+4000).abs().max()), 0)

    def test_lookup_strides_are_centred(self):
        """The real layers must not shift the time axis: a click at sample 800 is strongest at step 100, not beside it."""
        torch.manual_seed(0); net = build_model(ModelConfig(**{**MODEL, **SMALL}, arrival_lookup=True)); x = torch.zeros(1, 2, T, requires_grad=True); y = net.arrivals.steps(net.encoder.temporal[0](x)); self.assertEqual(y.shape[-1], 250); g, = torch.autograd.grad(y[0, :, 100].sum(), x); i = g.abs().sum((0, 1)).nonzero()[:, 0]; near = i[(i-800).abs() < 200]; self.assertLessEqual(abs(int(near.min())+int(near.max())-1600), 16)

    def test_every_design_can_learn(self):
        from rehearsal.improve import DESIGNS
        for name, D in DESIGNS.items():
            small = dict(accuracy_width=8, accuracy_embedding=16, heads=2) if name == 'accuracy' else SMALL; net = build_model(ModelConfig(**{**MODEL, **D['model'], **small})).cuda(); F = Feed(link(), **D['feed']); o = torch.randint(0, 280, (2, 6), device='cuda'); mask = torch.ones(2, 6, dtype=torch.bool, device='cuda'); obs = dict(signals=torch.randn(2, 6, 2, T, device='cuda'), context=F.link.ctx[1, o], observed=mask, thickness_mm=torch.full((2,), 3.175, device='cuda'))
            obs.update(F.observe(obs['signals'], torch.rand(2, 6, device='cuda'), o, mask, torch.ones(2, dtype=torch.bool, device='cuda')))
            maps = torch.zeros(2, 3, 128, 128, device='cuda'); maps[:, :, 40:50, 60:70] = 1; L, _ = loss_of(net, obs, maps); L.backward(); self.assertTrue(torch.isfinite(L)); used = [n for n, p in net.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]; self.assertTrue(any('encoder' in n for n in used)); self.assertEqual(any(n.startswith('physics_levels') for n in used), name == 'maps'); self.assertEqual(any(n.startswith('arrivals.steps') for n in used) and any(n.startswith('arrivals.place') for n in used), name == 'arrivals')

    def test_lining_up_removes_a_pure_speed_change(self):
        """Limit 3%: what the recording noise alone leaves after subtracting."""
        way = [(6e-5, 1.), (1.4e-4, .6), (2.6e-4, .8), (3.3e-4, .4)]
        for f, k in zip((1e5, 2e5, 3e5), (0, 2, 4)):
            q = torch.tensor([k], device='cuda')
            for ratio in ratios(q, 'cuda')[:, 0].tolist():                       # S0 only, then A0 only
                for e in (0., .001, -.005, .01):
                    base, raw = (torch.tensor(packets(f, way, v, ratio), device='cuda', dtype=torch.float32)[None] for v in (0., e)); est = estimate(raw, base, q); self.assertAlmostEqual(float(est), e, delta=4e-4); self.assertLess(float((raw-line_up(raw, base, q, est)).norm()/base.norm()), .03 if e else .003, f'{f} {ratio} {e}')

    def test_lining_up_keeps_a_new_echo(self):
        f = 2e5; q = torch.tensor([2], device='cuda'); r = float(ratios(q, 'cuda')[1, 0]); way = [(6e-5, 1.), (1.4e-4, .6), (2.6e-4, .8)]; echo = [(1.9e-4, .2)]; P = lambda w, e: torch.tensor(packets(f, w, e, r), device='cuda', dtype=torch.float32)[None]
        for e in (0., .005): raw = P(way+echo, e); want = P(echo, e); left = raw-line_up(raw, P(way, 0.), q, torch.tensor([e], device='cuda')); self.assertLess(float((left-want).norm()/want.norm()), .15 if e else 1e-3)

    def test_every_scan_gets_its_own_speed_change(self):
        way = [(6e-5, 1.), (1.4e-4, .6), (2.6e-4, .8), (3.3e-4, .4)]; f = torch.tensor([0, 2, 4]*2, device='cuda'); true = (.004, -.007); R = ratios(f, 'cuda')[1]; make = lambda e: torch.tensor(np.stack([packets(KHZ[int(k)]*1e3, way, e[i//3], float(R[i])) for i, k in enumerate(f)]), device='cuda', dtype=torch.float32); raw, base = make(true), make((0., 0.))
        for c in (None, torch.tensor([.0035, -.0075], device='cuda')): np.testing.assert_allclose(estimate(raw, base, f, 2, c).cpu().numpy(), true, atol=1.5e-4)


if __name__ == '__main__': unittest.main()
