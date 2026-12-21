# Codex suggestion 1: K3 (nalpha 4 / nmin 256 vs 2 / 128) per corner path, B->B, 240 kHz, all inputs; worst low-order entries
import json, sys, time, numpy as np
from examples import dsm_walls3_tables as w3
from examples.dsm_assemble import load_table
bi = int(sys.argv[1]); T, _ = load_table(); out = []; t0 = time.time()
_, _, wp0 = w3.build_bin('free', 'B', 'B', bi, T=T, save=False, paths=lambda p: False, corner_parts=('conv',))
from traxis import dsm_walls3 as dw3
allp = dw3.WallPaths3(*[None]*0, **{}) if False else None
ref = {}; tot = {}
for name, kw in (('ref', {}), ('fine', dict(nalpha_per=4., nmin=256))):
    _, (Mc, Mr), _ = w3.build_bin('free', 'B', 'B', bi, T=T, save=False, paths=lambda p: bool(p[1] and p[2]), corner_parts=('conv',), **kw)
    tot[name] = (Mc, Mr)
sc = np.abs(tot['ref'][0][:5, :, :, :5]).max()
print('total conv low-order rel diff', np.abs((tot['fine'][0]-tot['ref'][0])[:5, :, :, :5]).max()/sc, flush=True)
import itertools
from examples.dsm_wall_tables import CFG, n_table
wp = dw3.WallPaths3(CFG['free']['pos']['B'], CFG['free']['pos']['B'], *CFG['free']['L'], 1.52, n_table(T[bi]))
cor = [p for p in wp.paths if p[1] and p[2]]
for p in cor:
    key = (tuple(p[1]), tuple(p[2]))
    r = {}
    for name, kw in (('ref', {}), ('fine', dict(nalpha_per=4., nmin=256))):
        _, (Mc, Mr), _ = w3.build_bin('free', 'B', 'B', bi, T=T, save=False, paths=lambda q, key=key: (tuple(q[1]), tuple(q[2])) == key, corner_parts=('conv',), **kw)
        r[name] = Mc
    d = (r['fine']-r['ref'])[:5, :, :, :5]
    lab = 'S0 A0 SH0'.split(); by = {f'{lab[a]}<-{lab[b]}': float(np.abs(d[:, :, a, :, :, b]).max()/sc) for a in range(3) for b in range(3)}
    out.append(dict(xw=p[1], yw=p[2], D=float(p[0]), worst=float(np.abs(d).max()/sc), by_block={k: v for k, v in by.items() if v > 1e-6}))
    print(out[-1], flush=True)
out.sort(key=lambda o: -o['worst'])
json.dump(dict(bin=bi, scale=float(sc), paths=out, t_s=time.time()-t0), open(f'outputs/dsm/walls3/k3_per_path_{bi:03d}.json', 'w'), indent=1, default=str)
