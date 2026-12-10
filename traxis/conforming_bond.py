"""Zero-thickness spring bond between a conforming Q5 x Qr PZT body and the host plate (new module).

Ports the idea of traxis.pzt_bond (coincident elastic thin interface) to the conforming C2 body, where every
bonded-face body node sits on a host top-face node. Per bonded node i (GLL face area a_i, coverage factor c_i):
    shear springs   k_x = k_y = c_i a_i G / t      (G = shear modulus)
    normal spring   k_z       = c_i a_i M / t      (M = constrained modulus, 1-D strain through the layer)
    bond mass       c_i a_i rho t, lumped half to the body node and half to the host node
    optional damper C = (eta / omega_ref) K_bond   (loss factor eta matched at omega_ref; off by default)
The perfect bond (shared DOFs) stays the default everywhere: this module is used only when a bond is passed.
Coverage / voids: per-node factor c_i in {0, 1} (an unbonded node carries no spring and no adhesive mass).

Properties: measured fields (bond_thickness_m, mechanical_loss_factor) are used when not null, otherwise the
nominal_* fields; which ones were used is logged in `used`.
"""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from traxis.tensor_hex import line_rule

ROOT = Path(__file__).resolve().parents[1]
SALOL = ROOT/'configs/pzt/salol-bond.json'


def load_bond(path=None, *, thickness_m=None, loss_factor=None, coverage=None, void_kind='edge', void_seed=0,
              damper=False, reference_frequency_hz=None, log=print):
    """Bond properties from a config file; keyword values override (randomizer / sensitivity sweeps)."""
    path = Path(path or SALOL); d = json.loads(path.read_text(encoding='utf-8')); used = {}

    def pick(measured, nominal, override, name):
        if override is not None: used[name] = dict(source='override', value=float(override)); return float(override)
        if d.get(measured) is not None: used[name] = dict(source=measured, value=float(d[measured])); return float(d[measured])
        used[name] = dict(source=nominal, value=float(d[nominal]), note='nominal (assumed), measured value is null'); return float(d[nominal])
    t = pick('bond_thickness_m', 'nominal_bond_thickness_m', thickness_m, 'thickness_m')
    eta = pick('mechanical_loss_factor', 'nominal_mechanical_loss_factor', loss_factor, 'loss_factor')
    cov = pick('coverage_fraction', 'nominal_coverage_fraction', coverage, 'coverage_fraction')
    if not (t > 0 and eta >= 0 and 0 < cov <= 1): raise ValueError('invalid bond thickness / loss factor / coverage')
    if damper and not (reference_frequency_hz and reference_frequency_hz > 0): raise ValueError('damper needs reference_frequency_hz')
    b = SimpleNamespace(file=str(path), material=d['material'], density_kg_m3=float(d['density_kg_m3']),
                        shear_modulus_pa=float(d['shear_modulus_pa']), constrained_modulus_pa=float(d['constrained_modulus_pa']),
                        thickness_m=t, loss_factor=eta, coverage=cov, void_kind=void_kind, void_seed=int(void_seed),
                        damper=bool(damper), reference_frequency_hz=reference_frequency_hz, used=used)
    if log: log(f'bond {b.material}: ' + ', '.join(f"{k}={v['value']:.4g} ({v['source']})" for k, v in used.items())
                + f", damper={'on' if damper else 'off'}")
    return b


def face_areas(bm):
    """GLL area weight of every bonded-face (z = 0) body node; body = rim_patch.conforming_disk output."""
    p = bm.order; q = p+1; nz = bm.z_order+1; _, w, D, *_ = line_rule(p)
    areas = np.zeros(len(bm.points_m))
    for hexa in bm.hexahedra:
        ids = hexa[np.arange(q*q)*nz]; xy = bm.points_m[ids, :2].reshape(q, q, 2)
        dU = np.einsum('il,ljc->ijc', D, xy); dV = np.einsum('jl,ilc->ijc', D, xy)
        det = dU[..., 0]*dV[..., 1]-dU[..., 1]*dV[..., 0]
        if np.any(det <= 0): raise ValueError('inverted bonded face')
        np.add.at(areas, ids, (np.outer(w, w)*det).ravel())
    return areas


def coverage_factors(xy, areas, radius, fraction, kind='edge', seed=0):
    """Per-node factor (1 bonded, 0 void) for a requested bonded-area fraction.
    kind 'edge': unbonded rim annulus (bonded r <= R sqrt(f)); 'patch': one circular void of area (1-f) pi R^2 at a
    seeded random position inside the disk; 'nodes': seeded random nodes. Returns (factor, achieved area fraction)."""
    xy = np.asarray(xy, float); total = areas.sum(); f = np.ones(len(xy))
    if fraction >= 1: return f, 1.
    rng = np.random.default_rng(seed); r = np.hypot(xy[:, 0], xy[:, 1])
    if kind == 'edge': f[r > radius*math.sqrt(fraction)] = 0.
    elif kind == 'patch':
        rv = radius*math.sqrt(1-fraction); rho = (radius-rv)*math.sqrt(rng.random()); th = 2*math.pi*rng.random()
        f[np.hypot(xy[:, 0]-rho*math.cos(th), xy[:, 1]-rho*math.sin(th)) < rv] = 0.
    elif kind == 'nodes':
        order = rng.permutation(len(xy)); cum = np.cumsum(areas[order]); f[order[cum > fraction*total]] = 0.
    else: raise ValueError('kind must be edge, patch or nodes')
    return f, float((f*areas).sum()/total)
