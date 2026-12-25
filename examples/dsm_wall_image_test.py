"""H4: plates whose walls are mirrored or rotated from the stored wall of their class, against the plates of the label test (walls built at their own positions)."""
import json
import sys

import numpy as np

from examples import dsm_dataset_json as dj, dsm_dataset_plate as dp, dsm_label_test as lt

CASES = ('B', 'B_swapped', 'Z', 'Z_op4', 'S2', 'S2_mirrored', 'S1S3_swapped', 'S1S3_op5'); LIMIT = 1e-3


def one(n):
    B = dp.Bench(); r = dp.make(B, n, lt.plates()[n], lt.OUT/'refused', save=False, rim_pzt=39.5); Y, _ = lt.load(n); K = dp.KEEP; W = (np.arange(len(next(iter(Y.values()))))+1)*K*B.healthy.dt <= dp.T_END; q = np.linalg.norm
    e = [float(q((r['signals'][(dp.ALL.index(a), x, f)][K-1::K]-y)[W])/q(y[W])) for (a, x, f), y in Y.items()]; out = dict(plate=n, walls=r['walls'], worst=max(e), median=float(np.median(e)), signals=len(e), passed=bool(len(e) == 392 and max(e) <= LIMIT)); dj.dump(f'H4_wall_image_{n}.json', out); print(json.dumps(out), flush=True)


if __name__ == '__main__': [one(n) for n in (sys.argv[1:] or CASES)]
