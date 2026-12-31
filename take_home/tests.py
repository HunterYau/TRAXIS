"""Tests of the reading program with simulated scans that get mistakes on purpose.   python -m take_home.tests PLATES-REAL TEMP_FOLDER"""
import json
from pathlib import Path
import shutil
import sys

import numpy as np

from plate_recordings.core import burst
from reconstruction_ai.large.core import DT, FREQ, KHZ, OPT, T
from . import example, scans
from .ai import AIs, NAMES


def main():
    A = AIs('cpu'); plates, tmp = sys.argv[1], Path(sys.argv[2]); raw, base, have, holes = example.volts(plates, 'real:P02', 4, A.link.settings, 'cpu'); every = list(range(280)); shutil.rmtree(tmp, ignore_errors=True); done = []

    def made(name, new=raw, healthy=base, files='all', which=every, prep=None, **facts):
        f = tmp/name; example.write(f/'healthy', healthy, every, files); example.write(f/'new', new, which, files); example.facts(f, **{'filter_needed': False, **facts}); prep and prep(f); return scans.load(f, A)

    def ok(what, v): done.append(bool(v)); print('ok  ' if v else 'WRONG', what, flush=True)

    plain = made('plain'); import torch; true = A.check(torch.tensor(raw), torch.tensor(base), torch.arange(280)).numpy() > 0; ok(f"a clean scan gives no notes, and the same recordings are refused as with the true volts ({true.sum()}) {plain['notes']}", not plain['notes'] and (plain['reason'] > 0).tolist() == true.tolist() and plain['there_new'].all())
    one = made('one_file_each', which=every[:30], files='one'); ok('one file per recording gives the same as one file per sender', np.allclose(one['new'][:30], plain['new'][:30], rtol=1e-5, atol=1e-9) and one['there_new'].sum() == 30)
    s = np.ones(8); s[4] = -1; flip = (s[OPT.tx]*s[OPT.rx])[:, None].astype(np.float32); q = made('p5_turned', new=raw*flip); ok(f"P5 turned round in the new scan is named: {q['notes']}", len(q['notes']) == 1 and '"turned_round_new": ["P5"]' in q['notes'][0])
    q = made('p5_repaired', new=raw*flip, turned_round_new=['P5']); ok('and repaired with the line in scan.json', not q['notes'] and np.allclose(q['new'], plain['new'], rtol=1e-5, atol=1e-9))
    s[2] = -1; flip = (s[OPT.tx]*s[OPT.rx])[:, None].astype(np.float32); q = made('p3_p5_turned', new=raw*flip); ok(f"P3 and P5: {q['notes']}", '["P3", "P5"]' in ''.join(q['notes'])); q = made('all_upside_down', healthy=-base); ok(f"healthy scan upside down: {q['notes']}", 'all recordings are upside down' in ''.join(q['notes']) and '"turned_round_healthy": ["all"]' in ''.join(q['notes']))
    k = 40; late = np.concatenate([np.zeros((280, k), np.float32), raw[:, :-k]], 1); q = made('late', new=late); ok(f"8 us late: {q['notes']}", any('TIME ZERO (new' in n for n in q['notes']))
    y = raw.copy(); o, p, r = NAMES['P1>P4@200'], NAMES['P3>P8@100'], NAMES['P2>P6@150']; y[o] = np.clip(y[o], -.3*np.abs(y[o]).max(), .3*np.abs(y[o]).max()); y[p] *= 1e-3; y[r, 700:] = y[r, 700]; q = made('bad', new=y); ok(f"clipped, flat and stopped recordings are found: {[(OPT.name(i), int(q['reason'][i])) for i in np.flatnonzero(q['reason'])]}", set(np.flatnonzero(q['reason'])) == {o, p, r}|set(np.flatnonzero(true)) and [int(q['reason'][i]) for i in (o, p, r)] == [4, 2, 3])
    q = made('stronger', new=raw*3); ok(f"new scan three times as strong: {q['notes']}", any('new_volts_times": 0.3' in n for n in q['notes']))
    w = base.copy(); z = (OPT.tx == 6) | (OPT.rx == 6); w[z] *= .3; q = made('weak', healthy=w); ok(f"weak P7: {q['notes']}", any('LOOK AT P7' in n for n in q['notes']))

    def spoil(f): (f/'new/P1_P9_200.csv').write_text('time_us,volt\n0,1\n1,2\n2,3\n'); (f/'new/P1_P2_120.csv').write_text('time_us,volt\n0,1\n1,2\n2,3\n'); (f/'new/P1_100.csv').write_text('hello\n1\n2\n3\n'); (f/'new/P2_100.csv').write_text('time_us,P1\n0,1\n1,2\n2,3\n')
    q = made('wrong_files', prep=spoil); text = '\n'.join(q['notes']); ok('four unreadable files are named, the rest is used:\n      '+text.replace('\n', '\n      '), len([n for n in q['notes'] if n.startswith('NOT READ')]) == 4 and q['there_new'].sum() == 266)
    f = tmp/'units'; example.write(f, raw[:1]*1e3, [0], 'one'); t = (f/'P1_P2_100.csv'); a = t.read_text().replace('time_us,volt', 'time_us;millivolt'); a = '\n'.join(l if 'time' in l else l.replace(',', ';').replace('.', ',') for l in a.split('\n')); t.write_text('# scope\n'+a); y, bad, _ = scans.read(f, {**scans.FACTS, 'filter_needed': False}); ok(f'millivolts, ; and decimal comma {bad}', np.allclose(y[0], raw[0], rtol=1e-5, atol=1e-9))
    # signals as an oscilloscope gives them: other steps, time before the burst, zero line, no filter. What must come out: the same bursts through the simulator's own filter
    from .ai import ai_folder
    z = np.load(ai_folder()/'filter.npz'); hz = z['frequency_hz']; rng = np.random.default_rng(0); L = [(rng.uniform(40e-6, 380e-6), rng.uniform(-1, 1)) for _ in range(12)]; x = np.arange(T)*DT
    for rate, start, khz in ((1e7, -30e-6, 200), (5e6, 0., 100), (3.3e6, -10e-6, 300), (6.25e7, -5e-6, 300)):
        fine = np.arange(20000)*1e-9*(5/(khz*1e3)/20000/1e-9); B = np.exp(-2j*np.pi*np.outer(hz, fine)) @ burst(fine, khz*1e3)*(fine[1]-fine[0]); H = B*z['filter']*sum(a*np.exp(-2j*np.pi*hz*d) for d, a in L); want = 2*(hz[1]-hz[0])*np.real(np.exp(2j*np.pi*np.outer(x, hz)) @ H)
        t = np.arange(int((405e-6-start)*rate))/rate+start; got = scans.to_steps(t, sum(a*burst(t-d, khz*1e3) for d, a in L)+.02*(start < -5e-6), scans.FACTS, 'test'); e = np.linalg.norm(got-want)/np.linalg.norm(want); ok(f'{rate/1e6:g} million points per second from {start*1e6:g} us, {khz} kHz: error {e:.2%}', e < .02)
    print(f'{sum(done)} of {len(done)} tests passed'); shutil.rmtree(tmp); raise SystemExit(0 if all(done) else 1)


if __name__ == '__main__': main()
