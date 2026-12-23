"""Part D4: foam support as a surface dashpot c [kg/(m^2 s)] on the bottom face, analytic (modal energy) estimate.
NEW module. For a plane wave of type i, a dashpot on one face dissipates P = c omega^2 |u_z(face)|^2 / 2 per area; the
stored energy per area is E = rho omega^2 int |u|^2 dz / 2, so the amplitude decays in time at gamma = c |u_z(face)|^2 /
(2 rho int |u|^2 dz) and in space at gamma / c_g. Profiles: dsm_method.Waves (same cells as the shortcut).
  full coverage: decay over the 400 us window, and over the longest counted path;
  2 x 2 cm pad: loss per crossing (20 mm) and the reflection of the pad (impedance step, |R| ~ c / (4 rho h omega)).
"""
import json
import math

import numpy as np

from traxis import dsm_method as dmm

C_FOAM = [3e3, 1e4, 3e4]; FC = [100e3, 150e3, 200e3, 250e3, 300e3]; PAD = .020; T_WIN = 400e-6; PATH = .9


def rates(f, dt=4.6118600513066685e-09):
    from traxis.tensor_hex import line_rule
    pc = dmm.plate_cells(); wv = dmm.Waves(pc, f, dt); p = pc.order; g, w, *_ = line_rule(p); g, w = np.asarray(g), np.asarray(w)
    zs, ws = [], []
    for l in range(len(pc.ze)-1):
        a, b = pc.ze[l], pc.ze[l+1]; zs.append(a+(g+1)/2*(b-a)); ws.append(w*(b-a)/2)
    # shared interface nodes: rows of the profile are the unique nodes, ascending z
    z = np.concatenate([zs[0]]+[q[1:] for q in zs[1:]]); W = np.zeros(len(z)); o = 0
    for l, q in enumerate(ws):
        n = len(q); W[o:o+n] += q; o += n-1
    h = 1e-3*f; kp, km = dmm.Waves(pc, f+h, dt).k, dmm.Waves(pc, f-h, dt).k; cg = 2*np.pi*2*h/(kp-km)
    out = {}
    for i, lab in enumerate(('S0', 'A0', 'SH0')):
        pr = wv.prof[i]
        if len(pr) != len(z): raise RuntimeError('profile rows')
        norm = float(np.sum(W*np.sum(np.abs(pr)**2, 1)))
        uz_bot = abs(pr[0, 2]) if wv.kind[i] == 'lamb' else 0.
        out[lab] = dict(k=float(wv.k[i]), cg=float(cg[i]), gamma_per_c=uz_bot**2/(2*pc.rho*norm), uz_frac=uz_bot**2*pc.ze[-1]/norm)
    return out


def main():
    rho_h = dmm.plate_cells().rho*.003175; res = dict(model=__doc__, rho_h=rho_h, c=C_FOAM, fc=FC, rows=[])
    for fc in FC:
        r = rates(fc)
        for lab, q in r.items():
            for c in C_FOAM:
                g = c*q['gamma_per_c']; ax = g/q['cg']
                res['rows'].append(dict(fc_kHz=fc/1e3, wave=lab, c=c, gamma_per_s=g, alpha_per_m=ax, cg=q['cg'],
                                        full_window_loss=1-math.exp(-g*T_WIN), full_path_loss=1-math.exp(-ax*PATH),
                                        pad_crossing_loss=1-math.exp(-ax*PAD), pad_reflection_bound=c*q['uz_frac']/(4*rho_h*2*math.pi*fc),
                                        kirchhoff_gamma=c/(2*rho_h)))
    for row in res['rows']:
        if row['c'] in (3e3, 3e4):
            print(f"{row['fc_kHz']:5.0f} kHz {row['wave']:3s} c {row['c']:.0e}: gamma {row['gamma_per_s']:8.1f} /s (Kirchhoff {row['kirchhoff_gamma']:.0f}), "
                  f"full: {100*row['full_window_loss']:5.2f} % in 400 us, {100*row['full_path_loss']:5.2f} % per 0.9 m; pad: {100*row['pad_crossing_loss']:.3f} % "
                  f"per crossing, |R| <= {row['pad_reflection_bound']:.1e}", flush=True)
    from pathlib import Path
    p = Path('docs/research-results/q5-effects-sm412/foam_D4.json'); p.write_text(json.dumps(res, indent=1)); return res


if __name__ == '__main__':
    main()
