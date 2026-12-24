"""Can a 128 x 128 map reach the targets at all? Draws the TRUE defects on the map, reads them back, and measures the error. No AI involved.
  python -B -m rehearsal.resolution"""
import numpy as np

from adaptive_ai.world import coverage

from .common import RESULTS, clean, save_json


def main(n=4000):
    rng = np.random.default_rng(0); out = {}
    for size in (128, 256):
        cell = 500/size
        for a, b in ((10, 12), (12, 16), (16, 20), (20, 30), (30, 40)):
            e = []
            for _ in range(n//5):
                x, y, d = *rng.uniform(100, 400, 2), rng.uniform(a, b); m = coverage(np.array([[x, y, d, 1.]]), size)[0].numpy() >= .5; yy, xx = np.nonzero(m); area = m.sum()*cell**2; e.append((np.hypot((xx.mean()+.5)*cell-x, (yy.mean()+.5)*cell-y), abs(2*np.sqrt(area/np.pi)-d)/d*100))
            e = np.array(e); out.setdefault(f'{size} x {size}', {})[f'{a}-{b} mm'] = dict(centre_error_mm_typical=np.median(e[:, 0]), centre_within_3mm_percent=100*np.mean(e[:, 0] <= 3), diameter_error_percent_typical=np.median(e[:, 1]), diameter_within_10_percent=100*np.mean(e[:, 1] <= 10))
    save_json(RESULTS/'resolution_limit.json', clean(out)); [print(k, q, {i: round(j, 1) for i, j in w.items()}) for k, v in clean(out).items() for q, w in v.items()]


if __name__ == '__main__': main()
