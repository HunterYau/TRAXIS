"""Rehearsal of the later steps (table checks, plates, glue parts, comparison) with MADE-UP tables in outputs/rounded_rehearsal. Nothing of it is a result; the folder is removed at the end.

  python -m examples.dsm_rounded_rehearsal
"""
import json
import os
import shutil

import numpy as np

from examples import dsm_rounded as ro, dsm_rounded_plates as rp

TEST = ro.ROOT/'outputs/rounded_rehearsal'; RAW = rp.H/'TRAXIS-extra/outputs/dataset-step2/fdtables/D20_d2_g1800'


def fake_orders(turn):
    """Raw orders of the sharp 20 x 2.0 as if they were rounded 20 x 0.75 ones; turn: A0 with the wrong sign, which the check must find."""
    s = ro.Rounded(20, .75); old = np.load(RAW/'conv_top.npz')['c']; new, _ = ro.top_factors(s); f = lambda c: np.where(np.isfinite(c), c, 1.); g = f(old)/f(new)
    if turn: g[400, 1] *= -1
    for n in range(21):
        z = dict(np.load(RAW/f'n{n}.npz'))
        for k in ('T1', 'T2'): z[k] = z[k]*g[:, :, None]/g[:, None, :]
        np.savez(s.dir/f'n{n}.npz', **z); s.state['orders'][str(n)] = dict(max_residual=1e-11, fallbacks=0, wall_s=1.)
    ro.dump(s.dir/'state.json', s.state)


def main():
    os.chdir(ro.ROOT); shutil.rmtree(TEST, ignore_errors=True); real = ro.sharp; ro.WORK = TEST; ro.ORDERS, ro.TABLES, ro.RES, rp.OUT = TEST/'orders', TEST/'tables', TEST/'res', TEST/'plates_out'; ok = {}
    ro.sharp = lambda D, d: (lambda T, n, p: (T*1.01, n, p))(*real(20, 2.))
    fake_orders(True); ok['a wrong A0 sign at one frequency is found'] = not ro.finish(20, .75) and not rp.ready(20, .75)
    fake_orders(False); ok['a right table passes and loads'] = ro.finish(20, .75) and rp.ready(20, .75); ro.sharp = real
    def table(D, d): T, n, _ = real(D, d); p = ro.TABLES/f'{ro.name(D, d)}.npz'; np.savez(p, T=T*(1+.02*np.exp(1j)), nT=n, meta=json.dumps(dict(kind='rounded', corner_radius_mm=ro.RHO_MM, diameter_mm=D, depth_mm=d, mesh=ro.LEVEL[(D, d)]))); ro.dump(p.with_suffix('.json'), dict(sha256=ro.sha(p), passed=True))
    files = lambda: {p.name[:3]: p.stat().st_mtime_ns for p in (rp.OUT/'plates').glob('*.npz')}
    table(20, .75); ok['with 20 x 0.75 only P03 is made'] = rp.make() and list(files()) == ['P03'] and rp.compare(); first = files()
    table(30, 1.5); ok['without 40 x 2.0 only P02, P03, P06 are made'] = rp.make() and sorted(p.name[:3] for p in (rp.OUT/'plates').glob('*.npz')) == ['P02', 'P03', 'P06'] and files()['P03'] == first['P03'] and rp.compare(); second = files()
    table(40, 2.); ok['all five plates, proof and comparison'] = rp.make() and json.loads((rp.OUT/'PROOF.json').read_text())['complete'] and all(files()[k] == v for k, v in second.items()) and rp.compare()
    shutil.rmtree(TEST); print('REHEARSAL', json.dumps(ok)); return all(ok.values())


if __name__ == '__main__': raise SystemExit(0 if main() else 1)
