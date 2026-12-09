"""Quasi-static PZT refinement check (component only, CPU, < 2 GB): open-circuit receiver voltage
of the tied body when the host surface carries (i) equibiaxial in-plane strain and (ii) pure bending,
plus the electrode capacitance. Same tie, material and electrical port as the slab study."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
from traxis.config import Plate
from traxis.gpu_tensor import make_layout
from traxis.piezoelectric import PiezoMaterial, read_profile
from traxis.pzt_body import attach_disk
from traxis.pzt_receiver import DiskGeometry
from traxis.pzt_slab import attach_spectral_disk

ROOT = Path(__file__).resolve().parents[1]
PM = PiezoMaterial.from_profile(read_profile(ROOT/'configs/pzt/nce51-noliac-ver1404.json'))
G = DiskGeometry((.01, .01), .0035, .0002, 'top', 1)
MODELS = {
    'P1 24/2/2 (slab coarse)': lambda L: attach_disk(L, PM, G, sectors=24, rings=2, layers=2, max_workspace_mib=3600),
    'P1 48/4/4 (slab fine)': lambda L: attach_disk(L, PM, G, sectors=48, rings=4, layers=4, max_workspace_mib=3600),
    'P1 48/6/6': lambda L: attach_disk(L, PM, G, sectors=48, rings=6, layers=6, max_workspace_mib=7500,
                                       max_component_nodes=4096, max_component_elements=16384),
    'Q3 side2': lambda L: attach_spectral_disk(L, PM, G, order=3, side_cells=2),
    'Q5 side1 (slab ref)': lambda L: attach_spectral_disk(L, PM, G, order=5, side_cells=1),
    'Q5 side2': lambda L: attach_spectral_disk(L, PM, G, order=5, side_cells=2),
}


def voltage(L, att, field):
    ns = L.screen['scalar_dofs']; host = np.asarray(L.points()); hm = att.indices < 3*ns
    hid = att.indices[hm]; uh = field(host[hid % ns])[np.arange(len(hid)), hid//ns]
    K = att.stiffness; f = ~hm
    uf = np.linalg.solve(K[np.ix_(f, f)], -K[np.ix_(f, hm)]@uh)
    u = np.zeros(len(att.indices)); u[hm] = uh; u[f] = uf
    return float(att.coupling@u/att.total_capacitance_f)


def reception():
    L = make_layout(Plate(.02, .02, .003175), (8, 8, 2), 5); eps, kap, zt = 1e-6, 1e-3, .003175/2
    fields = {'equibiaxial strain 1e-6': lambda x: np.c_[eps*(x[:, 0]-.01), eps*(x[:, 1]-.01), 0*x[:, 0]],
              'bending kappa 1e-3 /m': lambda x: np.c_[-zt*kap*(x[:, 0]-.01), -zt*kap*(x[:, 1]-.01),
                                                       .5*kap*((x[:, 0]-.01)**2+(x[:, 1]-.01)**2)]}
    rows = []
    for name, make in MODELS.items():
        att = make(L)   # open circuit by default
        r = dict(model=name, body_dofs=len(att.indices), capacitance_pf=att.capacitance_f*1e12,
                 **{k: voltage(L, att, f) for k, f in fields.items()}); rows.append(r); print(r, flush=True)
        del att
    out = ROOT/'docs/research-results/q5-pzt-refinement'; out.mkdir(parents=True, exist_ok=True)
    (out/'static_check.json').write_text(json.dumps(rows, indent=1))


def blocked_moment(L, att):
    """Host clamped, 1 V on the actuator (voltage port, force -g V): body equilibrium, then the
    radial moment sum F_r r of the interface force on the host (the in-plane 'pin force' measure)
    and the net normal-force moment sum F_z r^2 (bending drive)."""
    ns = L.screen['scalar_dofs']; host = np.asarray(L.points()); hm = att.indices < 3*ns; f = ~hm
    K = att.stiffness; g = att.coupling
    uf = np.linalg.solve(K[np.ix_(f, f)], -g[f]); F = -(K[np.ix_(hm, f)]@uf+g[hm])   # force on host
    hid = att.indices[hm]; x = host[hid % ns]-[.01, .01, 0]; c = hid//ns
    r_comp = np.where(c == 0, x[:, 0], np.where(c == 1, x[:, 1], 0.))
    return float(np.sum(F*r_comp)), float(np.sum(F*np.where(c == 2, x[:, 0]**2+x[:, 1]**2, 0.)))


def actuation():
    L = make_layout(Plate(.02, .02, .003175), (8, 8, 2), 5); rows = []
    for name, make in MODELS.items():
        att = make(L)
        # voltage port: rebuild without the open-circuit rank-one term
        K = att.stiffness-np.outer(att.coupling, att.coupling)/att.total_capacitance_f
        att = att.__class__(**{**att.__dict__, 'stiffness': K})
        m, mz = blocked_moment(L, att); rows.append(dict(model=name, radial_force_moment_N_m=m, normal_force_r2_N_m2=mz))
        print(rows[-1], flush=True); del att
    out = ROOT/'docs/research-results/q5-pzt-refinement'
    (out/'static_actuation.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    reception(); actuation()
