"""Stage 0 plan for the literature validation: mesh sizes, step counts and PROJECTED run times. Report only.

python -m examples.validation_literature_plan   -> docs/research-results/validation-literature/plan.json

Resolution standard (qualified, docs/q5-step5-layout.md, q5-phase3-plane-strain-strip.md): Q5 GLL, h = 2.5 mm, two
Q5 layers through 3.175 mm, judged to 300 kHz. A0 there has lambda = 7.61 mm, i.e. 3.04 elements per A0 wavelength
(the shortest wave in the band). Rule used here: h <= lambda_A0(f_max) / 3.04 in the case's plate, two Q5 layers
through the thickness (the mesher's fixed layout), absorbing frame 40 mm wide (qualified 50-300 kHz).

Cost model (PROJECTED, +-30 %), CD on the dataset stack (SolverConfig(time_scheme='cd'), = a+b+c+d+i+g, plate FP32):
    ms/step = 0.36e-6 * DOFs + 0.55 + 0.55 * PZT bodies
fitted to: Step 5 layout CD FP32 2.60 ms/step at 2.63 M DOFs with 2 bodies (docs/q5-reciprocity-open.md) and the full
plate (16.8 M DOFs, 2 bodies) ME4 2x 6.68 ms per dt0 x 1.15 (CD/ME4 ratio measured on the layout).
DOFs ~ 3 x 11 x (5 nx + 1)(5 ny + 1) on the half model (symmetry y = 0) plus patch refinement (not counted, +5-15 %).
CD step: z-limited, dt ~ 6.816 ns x (layer thickness / 1.5875 mm) (host CD step of the qualified mesh), and never
above 4.61 ns when a 0.2 mm NCE51 body is present (Step 5 dt0).
"""
import json
import math
from pathlib import Path

from traxis.config import Material
from traxis.lamb_profiles import wavenumber_rad_m

OUT = Path('docs/research-results/validation-literature')
STD = 7.61e-3/2.5e-3                      # elements per A0 wavelength, qualified mesh


def lam(f, T, mode, m):
    return 2*math.pi/wavenumber_rad_m(f, T, mode, m)


def cg(f, T, mode, m, df=.5e3):
    k1, k2 = wavenumber_rad_m(f-df, T, mode, m), wavenumber_rad_m(f+df, T, mode, m)
    return 2*math.pi*2*df/(k2-k1)


def model(name, *, T, m, fmax, Lx, Ly, h, bodies, record_s, layer=None, body_dt=4.61e-9):
    nx, ny = Lx/h, Ly/h
    if abs(nx-round(nx)) > 1e-9 or abs(ny-round(ny)) > 1e-9: raise ValueError(f'{name}: domain not a multiple of h')
    dofs = 3*11*(5*round(nx)+1)*(5*round(ny)+1)
    lam_a0 = lam(fmax, T, 'A0', m); per = lam_a0/h
    dt = 6.816e-9*(layer or T/2)/1.5875e-3
    if bodies: dt = min(dt, body_dt)
    steps = math.ceil(record_s/dt); ms = .36e-6*dofs+.55+.55*bodies
    return dict(name=name, plate_mm=T*1e3, f_max_khz=fmax/1e3, h_mm=h*1e3, A0_lambda_mm=round(lam_a0*1e3, 3),
                elements_per_A0_lambda=round(per, 2), meets_standard=per >= STD-1e-9, domain_mm=[Lx*1e3, Ly*1e3],
                dofs_M=round(dofs/1e6, 2), pzt_bodies=bodies, dt_ns=round(dt*1e9, 3), record_us=record_s*1e6, steps=steps,
                ms_per_step=round(ms, 2), minutes=round(steps*ms/6e4, 1), device_GB=round(3.8*dofs/16.8e6+.3*bodies, 1))


def main():
    al2024 = Material(73.1e9, .33, 2780.); dil = Material(70.75e9, .33, 2700.); wan = Material(71e9, .33, 2700.)
    vel = {}
    for tag, T, m, fs in (('santoni 1.07', 1.07e-3, al2024, (50e3, 100e3, 200e3, 450e3, 700e3)),
                          ('diligent 3', 3e-3, dil, (150e3, 190e3, 220e3, 270e3, 340e3)),
                          ('wandowski 1', 1e-3, wan, (50e3, 100e3, 150e3, 250e3))):
        vel[tag] = {f'{f/1e3:g}': dict(S0_cg=round(cg(f, T, 'S0', m)), A0_cg=round(cg(f, T, 'A0', m))) for f in fs}
    # Santoni Fig. 6: 2 square PWAS 250 mm apart (half model, symmetry y = 0), two bands.
    # Record: A0 at the band's lowest frequency over 250 mm + 3-cycle burst + 30 us margin.
    s_lf_rec = .25/vel['santoni 1.07']['50']['A0_cg']+3/50e3+30e-6
    s_hf_rec = .25/vel['santoni 1.07']['200']['A0_cg']+3/200e3+30e-6
    runs = [
        model('santoni-LF 50-250 kHz', T=1.07e-3, m=al2024, fmax=250e3, Lx=.36, Ly=.048, h=1.5e-3, bodies=2, record_s=s_lf_rec),
        model('santoni-HF 200-700 kHz', T=1.07e-3, m=al2024, fmax=700e3, Lx=.35, Ly=.05, h=1.0e-3, bodies=2, record_s=s_hf_rec),
    ]
    # Diligent Fig. 5.11 experiment geometry: source 125-140 mm in front of the hole, receiver 300 mm (250 mm) behind
    # the source; leading-edge reflection path <= 140 + 440 mm; record to the far-edge reflection + 5 cycles + margin.
    cgs = min(v['S0_cg'] for v in vel['diligent 3'].values())
    d_rec = (.14+.44+.10)/cgs+5/150e3+20e-6
    for D in (30, 40, 50):
        for state in ('defect', 'healthy'):
            runs.append(model(f'diligent D{D} {state}', T=3e-3, m=dil, fmax=340e3, Lx=.6, Ly=.1, h=2.0e-3, bodies=1, record_s=d_rec))
    # Wandowski: actuator centred, receivers 250 mm either side (first arrivals; absorbing frame), two bands.
    w_lf_rec = .25/vel['wandowski 1']['50']['A0_cg']+5/50e3+30e-6
    w_hf_rec = .25/vel['wandowski 1']['150']['A0_cg']+5/150e3+30e-6
    runs += [model('wandowski-LF 50-100 kHz', T=1e-3, m=wan, fmax=100e3, Lx=.63, Ly=.06, h=3.0e-3, bodies=2, record_s=w_lf_rec),
             model('wandowski-HF 150-250 kHz', T=1e-3, m=wan, fmax=250e3, Lx=.63, Ly=.06, h=1.875e-3, bodies=2, record_s=w_hf_rec)]
    # Full 1 x 1 m plate (free edges, as the earlier comparison), half model; h = 1.25 mm is the coarsest h <= 1.89 mm
    # that divides 1000 and 500 mm (5x5 GLL cells): finer than the standard needs, so this projection is an upper bound.
    full = model('wandowski full plate (half model, NOT RUN)', T=1e-3, m=wan, fmax=250e3, Lx=1.0, Ly=.5, h=1.25e-3, bodies=2, record_s=350e-6)
    res = dict(standard_elements_per_A0_lambda=round(STD, 3), group_velocities_m_s=vel, runs=runs, not_run=[full],
               total_minutes=round(sum(r['minutes'] for r in runs), 1))
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'plan.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(vel, indent=0))
    for r in runs+[full]:
        print(f"{r['name']:42s} h {r['h_mm']:.3f} el/lamA0 {r['elements_per_A0_lambda']:.2f} {r['dofs_M']:6.2f} M  dt {r['dt_ns']:.2f} ns  "
              f"{r['record_us']:.0f} us {r['steps']:7d} steps  {r['ms_per_step']:.2f} ms  {r['minutes']:5.1f} min  dev {r['device_GB']} GB")
    print('total', res['total_minutes'], 'min')


if __name__ == '__main__':
    main()
