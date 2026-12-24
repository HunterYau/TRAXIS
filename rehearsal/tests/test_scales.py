"""Per-frequency scales: loader, trainer option, and the GPU copy used for artificial plates all agree."""
import tempfile
import unittest
from pathlib import Path
import json

import numpy as np
import torch

from reconstruction_ai.audit import sha
from reconstruction_ai.data import Dataset, collate, scale_channels, scale_factors
from reconstruction_ai.train import TrainConfig
from rehearsal.common import OPT, scale_table, scaled

F = (1e5, 1.5e5, 2e5, 2.5e5, 3e5)


def bundle(folder, baseline=True):
    rng = np.random.default_rng(0); samples = []
    def put(name, a): p = folder/f'{name}.npy'; np.save(p, a); return dict(path=p.name, sha256=sha(p))
    for i, split in enumerate(('train', 'test')):
        rec = []
        for j, f in enumerate(F):
            raw = rng.normal(0, (j+1)*(1+99*i), 128); rec.append(dict(tx=0, rx=1, frequency_hz=f, valid=True, waveform=put(f'w{i}{j}', raw)))
            if baseline: rec[-1]['baseline'] = put(f'b{i}{j}', raw-rng.normal(0, .1, 128))
        samples.append(dict(id=f's{i}', group_id=f's{i}', geometry_id=f's{i}', split=split, source='x', license='x', material='x', observable='voltage_v', domain='d', damage_kind='material_loss', validation_status='plumbing_only', plate_m=[.5, .5, .003175], sensors_xy_m=[[.04, .04], [.25, .04]], dt_s=2e-7, t0_s=0., n_time=128, records=rec, labels={}))
    (folder/'manifest.json').write_text(json.dumps(dict(schema_version=2, samples=samples))); return Dataset(folder/'manifest.json')


class Scales(unittest.TestCase):
    def test_fitted_on_training_plates_only_and_separate(self):
        with tempfile.TemporaryDirectory() as t:
            d = bundle(Path(t)); s, = d.fit_scales('per_frequency'); full = [r['signal_rms'] for r in s['per_frequency']]
            np.testing.assert_allclose(full, [1, 2, 3, 4, 5], rtol=.3); self.assertTrue(all(.07 < r['change_rms'] < .13 for r in s['per_frequency'])); self.assertEqual(s['rms'], d.fit_scales()[0]['rms'])

    def test_loader_applies_them_and_default_is_unchanged(self):
        with tempfile.TemporaryDirectory() as t:
            d = bundle(Path(t)); q = d.samples[0]; one, = d.fit_scales(); per, = d.fit_scales('per_frequency'); a, b = d.observe(q, range(5), one), d.observe(q, range(5), per); r = np.array([(x['signal_rms'], x['change_rms']) for x in per['per_frequency']])
            np.testing.assert_allclose(b['signals'][0].numpy()*r[..., None], a['signals'][0].numpy()*one['rms'], rtol=1e-5); self.assertIn('normalization_rms', a); self.assertNotIn('normalization_rms', b); collate([b, b])

    def test_unknown_frequency_and_mode_are_refused(self):
        s = dict(rms=1., per_frequency=[dict(frequency_hz=1e5, signal_rms=1., change_rms=1.)])
        with self.assertRaises(ValueError): scale_factors(s, 2e5)
        with self.assertRaises(ValueError): TrainConfig(signal_scales='per_recording')
        self.assertEqual(TrainConfig().signal_scales, 'single')

    def test_missing_healthy_recording_is_flagged(self):
        with tempfile.TemporaryDirectory() as t:
            d = bundle(Path(t), False); o = d.observe(d.samples[0], range(5), dict(domain='d', observable='voltage_v', rms=1.)); self.assertEqual(float(o['context'][0, :, 10].sum()), 0); self.assertEqual(float(o['signals'][0, :, 1].abs().sum()), 0)

    def test_gpu_copy_equals_loader(self):
        s = dict(rms=1., per_frequency=[dict(frequency_hz=f, signal_rms=.1*(i+1), change_rms=.01*(i+2)) for i, f in enumerate(F)]); rng = np.random.default_rng(1); raw, base = rng.normal(size=(2, 280, 64)); g = torch.tensor(OPT.freq)
        for b in (base, None):
            want = np.stack([scale_channels(raw[i], None if b is None else b[i], F[OPT.freq[i]], s) for i in range(280)]); np.testing.assert_allclose(scaled(torch.tensor(raw), None if b is None else torch.tensor(b), g, scale_table(s)).numpy(), want, rtol=1e-12)


if __name__ == '__main__': unittest.main()
