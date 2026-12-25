"""I1: sample plates made again in format 2 from their stored walls and fits; bursts rebuilt from the saved responses against the signals stored before.  python -m examples.dsm_response_test <plate> ..."""
import json
import sys

import numpy as np

from examples import dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_first500 as f5, dsm_response as rs, dsm_symmetry as sy


def one(n, B):
    old = np.load(f5.BIG/f'reference/{n}.npz'); D = json.loads(str(old['meta']))['defects']; out = f5.BIG/'test/format2'; r = dp.make(B, n, D, out)
    if not r['accepted']: raise SystemExit(f'{n}: {r["problems"]}')
    p = out/f'{n}.npz'; z = np.load(p); h = B.shared; same = {k: bool(np.array_equal(z[k], old[k])) for k in ('y', 't', 'transmitter', 'receiver', 'burst_hz')}; e = rs.check(z, h, old['y'])
    o = {(c, r_): i for i, (c, r_) in enumerate(rs.PAIRS)}; f = h['frequency_hz']; own = z['response_drive'][[c for c, _ in rs.PAIRS]]; parts = rs.error(rs.rebuild(h['band_window']*(z['response_direct']-own*h['response']), h['burst_filter'], f, h['t'], h['scale']), old['y'].astype(float))
    c = out/f'{n}_mirror.npz'; sy.copy_file(p, c, 5); zc = dict(np.load(c)); copy = rs.check(zc, h); drive = all(np.array_equal(zc['response_drive'][int(sy.sensor(5, a)[1])-1], z['response_drive'][i]) for i, a in enumerate(rs.ALL)); c.unlink()
    res = dict(plate=n, defects=D, unchanged_fields=same, rebuilt=e, rebuilt_from_the_two_parts=parts, rotated_copy=copy, rotated_drive_ok=drive, bytes=p.stat().st_size, bytes_before=(f5.BIG/f'reference/{n}.npz').stat().st_size, cpu_s=r['cpu_s'], peak_gb=r['peak_ram_gb'], passed=bool(all(same.values()) and max(e.values()) <= rs.LIMIT)); dj.dump(f'I1_{n}.json', res); print(json.dumps(res), flush=True)


if __name__ == '__main__':
    B = dp.Bench(f5.BIG/'walls', f5.BIG/'fits', shared=f5.BIG/'shared'); [one(n, B) for n in sys.argv[1:]]
