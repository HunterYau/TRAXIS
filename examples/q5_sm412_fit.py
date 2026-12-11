"""Build configs/pzt/sm412-fitted.json (version 2, user specification 2026-12-10): NCE51's full 3-D strain-charge set
with only the IN-PLANE elastic compliances changed:
  - s11E = s22E and s12E scaled by one factor (in-plane Poisson ratio kept), s66E = 2 (s11E - s12E), chosen so the
    planar frequency constant (thin free disk, eta1(nu)/pi sqrt(1/(rho s11 (1 - nu^2)))) is 2080 Hz m;
  - thickness-direction terms s33E, s13E = s23E, s44E = s55E, and d33, d15, eps11T kept from NCE51;
  - d31 = d32 = -190 pC/N, eps33T = 1850; density 7800 kg/m^3 (SM412 product data).
Reported: k31, kp (SM412 target ~0.63), k33 (should stay <~ 0.75), k15, cE, bulk modulus, positive definiteness.
Not adopted (records in the Step 5 report): v1a in-plane Y11 = 76 GPa keeping s13/s33 (near-incompressible);
v1b uniform compliance scaling to Y11 = 76 GPa (k33 0.85).
python -m examples.q5_sm412_fit
"""
import json
import math
from pathlib import Path

import numpy as np

EPS0 = 8.8541878128e-12
SRC = Path('configs/pzt/nce51-noliac-ver1404.json'); SM = Path('configs/pzt/steminc-smd07t02s412.json')
OUT = Path('configs/pzt/sm412-fitted.json')
NP_TARGET, D31, EPS33 = 2080., -190e-12, 1850.


def disk_eta1(nu):
    """Radial-mode root eta1 of x J0(x) = (1 - nu) J1(x) (thin free disk)."""
    from scipy.optimize import brentq
    from scipy.special import j0, j1
    return brentq(lambda x: x*j0(x)-(1-nu)*j1(x), 1.5, 2.5)


def checks(s, d, epsr, rho):
    eps = np.diag(epsr)*EPS0; M = np.block([[s, d.T], [d, eps]])
    sym = np.allclose(M, M.T); lam = np.linalg.eigvalsh((M+M.T)/2)
    # positive definiteness in physical units: scale to make the blocks commensurate
    S = np.diag(np.r_[np.full(6, 1/math.sqrt(s[0, 0])), np.full(3, 1/math.sqrt(eps[2, 2]))]); lam_s = np.linalg.eigvalsh(S@M@S)
    nu = -s[0, 1]/s[0, 0]; k31 = abs(d[2, 0])/math.sqrt(s[0, 0]*eps[2, 2]); kp = math.sqrt(2*d[2, 0]**2/((s[0, 0]+s[0, 1])*eps[2, 2]))
    k33 = d[2, 2]/math.sqrt(s[2, 2]*eps[2, 2]); k15 = d[0, 4]/math.sqrt(s[4, 4]*eps[0, 0])
    eta = disk_eta1(nu); Np = eta/math.pi*math.sqrt(1/(rho*s[0, 0]*(1-nu**2)))
    c = np.linalg.inv(s); bulk = 1/s[:3, :3].sum()
    return dict(c11E_pa=float(c[0, 0]), c33E_pa=float(c[2, 2]), c13E_pa=float(c[0, 2]), bulk_modulus_pa=float(bulk), symmetric=bool(sym), positive_definite=bool(lam_s.min() > 0), min_scaled_eigenvalue=float(lam_s.min()),
                poisson_12=nu, k31=k31, kp=kp, k33=k33, k15=k15, all_k_below_1=bool(max(k31, kp, k33, k15) < 1),
                planar_frequency_constant_hz_m=Np, radial_resonance_7mm_thin_disk_hz=Np/.007,
                young_11_pa=1/s[0, 0], young_33_pa=1/s[2, 2])


def main():
    n = json.loads(SRC.read_text(encoding='utf-8')); sm = json.loads(SM.read_text(encoding='utf-8'))
    s0 = np.array(n['compliance_E_m2_n']); d0 = np.array(n['d_c_n']); e0 = np.array(n['relative_permittivity_T'], float)
    rho = float(sm['density_kg_m3']); nu = -s0[0, 1]/s0[0, 0]
    np_nce = checks(s0, d0, e0, rho)['planar_frequency_constant_hz_m']         # NCE51 compliances at the SM412 density
    k = (np_nce/NP_TARGET)**2                                                   # Np ~ 1/sqrt(s11) at fixed nu
    s = s0.copy(); s[0, 0] = s[1, 1] = s0[0, 0]*k; s[0, 1] = s[1, 0] = s0[0, 1]*k; s[5, 5] = 2*(s[0, 0]-s[0, 1]); s11, s12 = s[0, 0], s[0, 1]
    d = d0.copy(); d[2, 0] = d[2, 1] = D31; e = e0.copy(); e[2] = EPS33
    c0 = checks(s0, d0, e0, n['density_kg_m3']); c1 = checks(s, d, e, rho)
    prof = dict(schema=1, id='SM412-fitted-from-NCE51-v2-inplane', basis='strain-charge-3d',
                source=dict(publisher='derived (this repository)', script='examples/q5_sm412_fit.py',
                            base_profile=str(SRC).replace('\\', '/'), target_profile=str(SM).replace('\\', '/'),
                            conditions='Fitted reference set; NOT a measured identification of SM412'),
                voigt_order=n['voigt_order'], shear_convention=n['shear_convention'], poling_axis=3,
                compliance_E_m2_n=s.tolist(), d_c_n=d.tolist(), relative_permittivity_T=e.tolist(), density_kg_m3=rho,
                fitted=dict(inplane_compliance_scale=dict(value=k, rule='s11E=s22E, s12E scaled by k (NCE51 in-plane Poisson kept), s66E = 2(s11E-s12E); k gives planar frequency constant 2080 Hz m (thin-disk formula, SM412 density)'),
                            d31_d32=dict(value=D31, rule='SM412 d31'),
                            eps33T_rel=dict(value=EPS33, rule='SM412 eps33T'),
                            density_kg_m3=dict(value=rho, rule='SM412 product density')),
                kept_from_nce51=['s33E', 's13E = s23E', 's44E = s55E', 'd33', 'd15 = d24', 'eps11T = eps22T'],
                checks=dict(nce51=c0, sm412_fitted=c1, targets=dict(planar_frequency_constant_hz_m=2080, kp=sm['planar_coupling_kp'],
                                                                     young_33_pa=sm['reported_reference_only']['young_33_pa'])),
                notes=['Fitted: in-plane compliances (to Np = 2080 Hz m), d31, eps33T, density; every other coefficient is NCE51.',
                       'SM412 also reports Y11 = 76 GPa, Y33 = 56 GPa, d33 = 450 pC/N and kp = 0.63; these were NOT fitted (see checks for the resulting values).',
                       'Not tuned to the 300 kHz radial resonance: the free-disk check is run afterwards as a prediction.'])
    c1['inplane_scale_k'] = k; c1['planar_constant_target_hz_m'] = NP_TARGET
    if not (c1['positive_definite'] and c1['all_k_below_1'] and c1['symmetric']): raise ValueError(f'inconsistent fitted set: {c1}')
    OUT.write_text(json.dumps(prof, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(nce51=c0, sm412_fitted=c1), indent=1))


if __name__ == '__main__':
    main()
