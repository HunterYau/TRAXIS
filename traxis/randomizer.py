"""Seeded, reproducible randomizer for PZT, bond and recess tolerances (new module; code and unit tests only).

Sample k of seed s uses numpy.random.default_rng([s, k]): the same (seed, index) always gives the same sample,
independent of how many other samples are drawn or in which order.

Ranges: configs/randomizer.json (PZT position, radius, coupling, recess tolerances, distributions) and the bond file
it names (salol: bond_thickness_range_m, mechanical_loss_factor_range, coverage_fraction_range).
Helpers turn a sample into model inputs:
    pzt_patch(sample, base_patch)            rim patch dict with the sampled radius and disk offset
    pzt_geometry(sample, center, thickness)  DiskGeometry at the sampled position / radius
    bond(sample, **kw)                       conforming_bond.load_bond with the sampled thickness / loss / coverage
    recess(sample, base)                     recess dict + interface_z = sampled depth (floor on the layer boundary)
    time_step(sample, slab, requested_dt)    the sample's own coupled stable step x safety (traxis.time_step); stored
                                             in the sample as dt_s / time_step
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/randomizer.json'


class Randomizer:
    def __init__(self, seed, config=None):
        if int(seed) != seed or seed < 0: raise ValueError('seed must be a non-negative integer')
        self.seed = int(seed); path = Path(config or CONFIG); self.config = json.loads(path.read_text(encoding='utf-8'))
        bpath = Path(self.config['bond_config']); bpath = bpath if bpath.is_absolute() else ROOT/bpath
        self.bond_config = json.loads(bpath.read_text(encoding='utf-8')); self.bond_path = bpath

    def _draw(self, rng, lo, hi, dist):
        if dist == 'uniform': return float(lo+(hi-lo)*rng.random())
        if dist == 'log-uniform': return float(math.exp(math.log(lo)+(math.log(hi)-math.log(lo))*rng.random()))
        raise ValueError(f'unknown distribution {dist}')

    def sample(self, index):
        c, b = self.config, self.bond_config; rng = np.random.default_rng([self.seed, int(index)])
        dx, dy = (rng.uniform(-1, 1, 2)*c['pzt_position_offset_m']).tolist()
        s = dict(seed=self.seed, index=int(index),
                 pzt_offset_m=(dx, dy),
                 pzt_radius_scale=float(1+c['pzt_radius_relative']*rng.uniform(-1, 1)),
                 pzt_coupling_scale=float(1+c['pzt_coupling_relative']*rng.uniform(-1, 1)),
                 bond_thickness_m=self._draw(rng, *b['bond_thickness_range_m'], c['bond_thickness_distribution']),
                 bond_loss_factor=self._draw(rng, *b['mechanical_loss_factor_range'], c['bond_loss_factor_distribution']),
                 bond_coverage=self._draw(rng, *b['coverage_fraction_range'], c['bond_coverage_distribution']),
                 bond_void_seed=int(rng.integers(0, 2**31-1)),
                 recess_depth_m=float(c['recess_nominal_depth_m']+c['recess_depth_tolerance_m']*rng.uniform(-1, 1)),
                 recess_diameter_m=float(c['recess_nominal_diameter_m']+c['recess_diameter_tolerance_m']*rng.uniform(-1, 1)))
        return s

    def samples(self, n, start=0):
        return [self.sample(k) for k in range(start, start+n)]


def adaptive_n_out(patch, min_first_ring_m=.45e-3):
    """Outer ring count for a (possibly offset / resized) rim patch: keep the base n_out while the first graded outer
    ring is at least min_first_ring_m wide (C2 nominal: 0.6 mm; default limit 75 %), otherwise one outer ring spanning
    the whole rim-to-square gap. Gap = P - R - max |offset| (smallest along the axes)."""
    off = np.abs(np.asarray(patch.get('disk_offset') or (0., 0.), float)); gap = patch['P']-patch['R']-off.max()
    if gap <= 0: raise ValueError('PZT rim reaches the patch square')
    n, g = patch['n_out'], patch.get('grade', 1.)
    first = gap*(1. if n == 1 else (1/np.sum(g**np.arange(n))))
    return n if first >= min_first_ring_m else 1


def pzt_patch(sample, base_patch, adapt=True):
    """Rim patch for a sampled PZT: radius scaled, rim centred on the sampled position (grid-aligned square kept),
    outer ring count from adaptive_n_out (adapt=True)."""
    p = dict(base_patch); p['R'] = base_patch['R']*sample['pzt_radius_scale']; p['disk_offset'] = tuple(sample['pzt_offset_m'])
    if adapt: p['n_out'] = adaptive_n_out(p)
    return p


def pzt_geometry(sample, center_xy_m, thickness_m=.0002, nominal_radius_m=.0035, surface='top', poling_sign=1):
    from traxis.pzt_receiver import DiskGeometry
    c = np.asarray(center_xy_m, float)+np.asarray(sample['pzt_offset_m'])
    return DiskGeometry(tuple(c), nominal_radius_m*sample['pzt_radius_scale'], thickness_m, surface, poling_sign)


def bond(sample, randomizer=None, **kw):
    from traxis.conforming_bond import load_bond
    path = randomizer.bond_path if randomizer else None; kind = randomizer.config['bond_void_kind'] if randomizer else 'patch'
    return load_bond(path, thickness_m=sample['bond_thickness_m'], loss_factor=sample['bond_loss_factor'],
                     coverage=sample['bond_coverage'], void_kind=kind, void_seed=sample['bond_void_seed'], **kw)


def recess(sample, base):
    """Recess dict for traxis.recess_slab.build_mesh plus the flat layer interface at the sampled depth."""
    r = dict(base); r['depth'] = sample['recess_depth_m']; r['R'] = sample['recess_diameter_m']/2
    if not r['R'] < r['P']: raise ValueError('sampled recess radius reaches the patch boundary')
    return r, r['depth']


def time_step(sample, slab, requested_dt=None, randomizer=None, policy='adjust', **kw):
    """Coupled stable step of this sample's assembled operator (bond included) times the configured safety factor;
    a requested dt above it is lowered ('adjust') or rejected ('raise'). Stores dt_s and the report in the sample."""
    from traxis.time_step import coupled_step
    safety = kw.pop('safety', None)
    if safety is None and randomizer is not None: safety = randomizer.config.get('time_step_safety_factor')
    dt, rep = coupled_step(slab, requested_dt, safety=safety, policy=policy, **kw)
    sample['dt_s'] = dt; sample['time_step'] = rep
    return dt
