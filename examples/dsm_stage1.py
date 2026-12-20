"""DSM Stage 1 (docs/dsm-stage1-protocol.md): safe two-defect gap from evanescent Lamb/SH waves, and short timing/memory
runs of candidate test plates.
python -m examples.dsm_stage1 gap | probe <L_mm> <variant> [--steps 300] | layout"""
import json, math, sys, time
from pathlib import Path
import numpy as np

RES = Path('docs/research-results/dsm/stage1'); OUT = Path('outputs/dsm/stage1')
EPS = 1e-3


def jdump(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(o, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))


def gap():
    """Smallest decay rate kappa(f) = min |Im k| of the non-propagating Bloch waves (Lamb and SH) of a fine healthy cell:
    h = 0.5 mm, order 5, z edges [0, 1, 2, 2.5875, 3.175] mm (refined through the thickness; the recess floor 2 mm is a node
    plane as in the 40x2 table cell), plate material of the 3D model."""
    from traxis import axisym_waves as aw
    from traxis.material_config import plate_material
    m, _ = plate_material(); E, nu, rho = m.young_pa, m.poisson, m.density_kg_m3
    lam, mu = E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu)); T = 3.175e-3
    rows = {}
    for tag, h, ze in (('fine', .5e-3, [0, 1e-3, 2e-3, 2.5875e-3, T]), ('coarse', 1e-3, [0, 2e-3, T])):
        cells = {k: aw.cell(5, h, ze, lam, mu, rho, k) for k in ('lamb', 'sh')}
        f = np.r_[np.arange(20e3, 470e3+1, 5e3)]; out = []
        for fi in f:
            ms = aw.ModeSet(cells, h, float(fi), 1e-12)
            ev = [(abs(k.imag), k, ms.kind[i]) for i, k in enumerate(ms.k) if not ms.prop[i]]
            ev.sort(key=lambda x: x[0]); kap, k, kind = ev[0]
            props = {ms.labels[i]: float(ms.k[i].real) for i in range(len(ms.k)) if ms.prop[i]}
            out.append(dict(f_hz=float(fi), kappa=float(kap), k=[k.real, k.imag], kind=kind, r_nf_m=math.log(1/EPS)/kap,
                            next=[[float(x[0]), x[2]] for x in ev[1:4]], propagating=props))
        rows[tag] = out
    fine = rows['fine']; f = np.array([r['f_hz'] for r in fine]); rnf = np.array([r['r_nf_m'] for r in fine])
    # check: A0 near-field companion k = i k_A0 at low f (thin-plate theory) and SH1 cut-off decay
    cT = math.sqrt(mu/rho); D = E*T**3/(12*(1-nu**2))
    kb = lambda fi: (rho*T*(2*math.pi*fi)**2/D)**.25
    chk = dict(kirchhoff_flexural_k_20k=kb(20e3), cell_kappa_20k=fine[0]['kappa'],
               sh1_cutoff_hz=cT/(2*T), sh1_kappa_470k_theory=math.sqrt((math.pi/T)**2-(2*math.pi*470e3/cT)**2))
    design = float(rnf[f >= 40e3].max()); fdes = float(f[f >= 40e3][np.argmax(rnf[f >= 40e3])])
    g = 2*design; g_safe = 5e-3*math.ceil(g/5e-3-1e-9)+10e-3
    dev = max(abs(a['kappa']-b['kappa'])/a['kappa'] for a, b in zip(rows['fine'], rows['coarse']))
    res = dict(eps=EPS, rule='r_nf = ln(1/eps)/kappa; g = 2 r_nf (both near-field zones disjoint); g_safe = ceil5mm(g) + 10 mm',
               design_r_nf_m=design, design_f_hz=fdes, r_nf_20k_m=float(rnf[0]), g_m=g, g_safe_m=g_safe,
               fine_vs_coarse_kappa_max_rel=dev, theory_checks=chk, rows=rows)
    jdump(RES/'gap.json', res)
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1))
    for r in fine[::6]: print(f"{r['f_hz']/1e3:6.0f} kHz kappa {r['kappa']:8.1f} 1/m ({r['kind']}) r_nf {r['r_nf_m']*1e3:6.1f} mm  k={r['k'][0]:.1f}{r['k'][1]:+.1f}i")


if __name__ == '__main__':
    {'gap': gap}[sys.argv[1]]()
