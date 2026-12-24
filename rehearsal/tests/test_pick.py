"""The adaptive AI on real maps: no leaks, unavailable options never matter, untrained selector = rule."""
import copy
import unittest

import numpy as np
import torch

from adaptive_ai import selector as S
from adaptive_ai.rule import Geometry, choose, rule_score
from adaptive_ai.methods import unsure
from adaptive_ai.train import loss_fn
from rehearsal.common import CFG, OPT
from rehearsal.connect import Linked, RealScans, encode_plates, start_map
from rehearsal.recon import OPTIONS, recording_order
from rehearsal.tests.test_connect import D, SCALE, plates, small


class Pick(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.P = plates(); cls.link = Linked([small(0)], SCALE, start_map([D, [], D])); cls.link.change_level = torch.ones(5); cls.enc, cls.en = encode_plates(cls.link, cls.P, range(3)); cls.geo = Geometry(copy.deepcopy(CFG), OPT, 'cpu', np.linspace(.5, 1.5, 140)); torch.manual_seed(0); net = S.Net(cls.geo); torch.nn.init.normal_(net.scorer[-1].weight, std=.5); cls.net = net.eval()
        cls.scale = S.Scale([[0., .1, .05, .1], [3., .05, .02, .05]]); cls.limits = dict(low=[-1e9]*19, high=[1e9]*19)

    def policy(self, net=None): return S.Selector(self.geo, [net or self.net], self.scale, self.limits)

    def test_limited_senders_never_get_other_choices(self):
        s = RealScans(self.link, self.enc, self.en, [0, 1], available=[OPTIONS['P1'], OPTIONS['P1P2']]); pol = self.policy(); pol.reset([0, 1], [0, 0])
        for _ in range(12): s.acquire(pol(s.view()))
        self.assertTrue(all(OPT.tx[o] == 0 for o in s.history[0])); self.assertTrue(all(OPT.tx[o] <= 1 for o in s.history[1]))

    def test_unavailable_options_do_not_change_scores_or_scaling(self):
        """The scores inside P1's options depend only on P1's options: making the rule love or hate other options changes nothing."""
        s = RealScans(self.link, self.enc, self.en, [0], available=[OPTIONS['P1']]); s.acquire([3]); v = s.view(); pol = self.policy(); a = pol.scores(v)[1][0, OPTIONS['P1']]; g2 = copy.copy(self.geo); g2.tie = self.geo.tie; old = S.rule_score
        def other(geo, u, acq): r = old(geo, u, acq).clone(); r[:, ~torch.tensor(OPTIONS['P1'])] += 50.; return r
        S.rule_score = other
        try: b = pol.scores(v)[1][0, OPTIONS['P1']]
        finally: S.rule_score = old
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_untested_options_do_not_change_the_training_loss(self):
        ok = torch.zeros(2, 280, dtype=torch.bool); ok[:, :40] = True; p, t = torch.randn(2, 280), torch.randn(2, 280); q, u = p.clone(), t.clone(); q[:, 40:] = 9.; u[:, 40:] = -9.; self.assertAlmostEqual(float(loss_fn(p, t, ok)[0]), float(loss_fn(q, u, ok)[0]), places=6)

    def test_choices_do_not_change_when_hidden_data_or_truth_change(self):
        hide = torch.ones(3*280, dtype=torch.bool); pol = self.policy(); s = RealScans(self.link, self.enc, self.en, [0]); pol.reset([0], [0]); s.acquire([12]); first = pol(s.view()); hide[12] = False
        e2 = [[t.clone() for t in m] for m in self.enc]; [t.__setitem__(hide, 7.) for m in e2 for t in m]; en = self.en.clone().flatten(); en[hide] = 7.; w = RealScans(self.link, e2, en.reshape(3, 280), [0]); w.acquire([12]); self.assertEqual(first, pol(w.view()))

    def test_untrained_selector_is_the_rule(self):
        net = S.Net(self.geo).eval(); pol = self.policy(net); s = RealScans(self.link, self.enc, self.en, [0, 2]); pol.reset([0, 1], [0, 0])
        for _ in range(4): v = s.view(); r = choose(rule_score(self.geo, unsure(v.maps), v.acquired), v.remaining, self.geo.tie).tolist(); self.assertEqual(pol(v), r); s.acquire(r)

    def test_no_padding_to_reach_a_count(self):
        self.assertEqual(len(set(recording_order('x', 'P1'))), 35); self.assertEqual(len(set(recording_order('x', 'P1P2'))), 70)


if __name__ == '__main__': unittest.main()
