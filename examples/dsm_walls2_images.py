"""Amendment 2, check K0: WallPaths2 (rules E1 / E3, order-switch splitting) against exact image solutions with
R = identity (as examples.dsm_walls_tests.images; E1 and E3 must not change anything there).
  python -m examples.dsm_walls2_images  -> docs/research-results/dsm/stage5/walls2/images_v2.json"""
import json
import math
import time

import numpy as np
from scipy.special import hankel2, jv

from examples.dsm_walls_tests import LX, LY, RECS, ident
from traxis import dsm_walls as dw, dsm_walls2 as dw2

if __name__ == '__main__':
    t0 = time.time(); k = np.array([150., 400., 260.]); NO = 34
    rng = np.random.default_rng(0); rr = .02*np.sqrt(rng.random(60)); th = 2*np.pi*rng.random(60); px, py = rr*np.cos(th), rr*np.sin(th)
    def basis(fam, i, n, x, y, kind):
        r = np.hypot(x, y); t = np.arctan2(y, x); Z = hankel2(n, k[i]*r) if kind == 'H' else jv(n, k[i]*r)
        return Z*dw._trig(fam, i, n, t)
    res = []
    for src, rec in ((RECS[1], RECS[1]), (RECS[0], RECS[1])):
        wp = dw2.WallPaths2(src, rec, LX, LY, 1.0, NO, guards=False); wp.kall = list(k); E = wp.E; worst = {}
        def mirror(e, x, y):
            psi, X = E[e]; nx, ny = math.cos(psi), math.sin(psi); d = x*nx+y*ny-X; return x-2*d*nx, y-2*d*ny
        for path in wp.paths:
            D, xw, yw, gap = path
            for i in range(3):
                for (n, fam) in ((0, 0), (3, 0), (12, 0)):
                    b = np.zeros((1, NO+1, 2, 3), complex); b[0, n, fam, i] = 1.
                    a = wp.apply(b, k, ident, [NO]*3, paths=[path])[0]
                    f = sum(a[m, fm, i]*basis(fm, i, m, px, py, 'J') for m in range(NO+1) for fm in (0, 1))
                    qx, qy = px+rec[0]-src[0], py+rec[1]-src[1]
                    for e in reversed(xw+yw): qx, qy = mirror(e, qx, qy)
                    ref = basis(fam, i, n, qx, qy, 'H'); key = 'corner' if (xw and yw) else 'one-axis'
                    worst[key] = max(worst.get(key, 0.), float(np.linalg.norm(f-ref)/np.linalg.norm(ref)))
        res.append(dict(src=src, rec=rec, paths=len(wp.paths), worst=worst, stats=dict(wp.stats))); print(res[-1], flush=True)
    out = dict(test='K0: WallPaths2 vs exact image solutions, R = identity, k = (150, 400, 260) rad/m, |image - rec| <= 1 m, '
                    'orders 0c, 3c, 12c, 60 points within 20 mm', results=res, worst=max(max(r['worst'].values()) for r in res), t_s=time.time()-t0)
    json.dump(out, open('docs/research-results/dsm/stage5/walls2/images_v2.json', 'w'), indent=1); print('worst', out['worst'])
