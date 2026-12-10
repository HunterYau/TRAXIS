"""Material selection from config files (new module). Defaults reproduce the current values exactly:
plate = traxis.config.Material() (E 68.9 GPa, nu 0.33, rho 2700), PZT = NCE51 (Noliac Ver1404 profile).

    plate_material(path=None) -> (Material, log)
    pzt_material(name_or_path=None) -> (PiezoMaterial, log)
    scale_coupling(material, factor) -> PiezoMaterial with d scaled (randomizer coupling +/-10 %)
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLATE_DEFAULT = ROOT/'configs/materials/aluminum-plate.json'
PZT_SELECTION = ROOT/'configs/materials/pzt-selection.json'


def _path(p):
    p = Path(p); return p if p.is_absolute() else ROOT/p


def plate_material(path=None):
    from traxis.config import Material
    path = _path(path or PLATE_DEFAULT); d = json.loads(path.read_text(encoding='utf-8'))
    if d.get('schema') != 1: raise ValueError('plate material file needs schema 1')
    m = Material(young_pa=float(d['young_pa']), poisson=float(d['poisson']), density_kg_m3=float(d['density_kg_m3']))
    return m, dict(file=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), id=d['id'],
                   young_pa=m.young_pa, poisson=m.poisson, density_kg_m3=m.density_kg_m3, source=d['source'])


def pzt_material(name_or_path=None):
    """name from configs/materials/pzt-selection.json ('nce51' default, 'sm412'), or a profile path."""
    from traxis.piezoelectric import PiezoMaterial, read_profile
    sel = json.loads(PZT_SELECTION.read_text(encoding='utf-8')); key = name_or_path or sel['default']
    path = _path(sel['profiles'][key]) if key in sel['profiles'] else _path(key)
    data = read_profile(path)
    if data.get('basis') != 'strain-charge-3d':
        raise ValueError(f"{data['id']}: basis '{data.get('basis')}' has no full 3-D tensor; the 3-D PZT body needs "
                         "'strain-charge-3d' coefficients (SM412: supply the full tensor first)")
    m = PiezoMaterial.from_profile(data)
    return m, dict(selection=key, file=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), id=data['id'],
                   density_kg_m3=m.density_kg_m3)


def scale_coupling(material, factor):
    """Same elastic compliance and permittivity, piezoelectric d scaled by `factor` (coupling ~ d)."""
    from traxis.piezoelectric import PiezoMaterial
    if not np.isfinite(factor) or factor <= 0: raise ValueError('coupling factor must be positive')
    return PiezoMaterial(material.id+f'|d x {factor:.6g}', np.array(material.compliance_E_m2_n), np.array(material.d_c_n)*factor,
                         np.array(material.permittivity_T_f_m), material.density_kg_m3, dict(material.provenance, coupling_scale=factor))
