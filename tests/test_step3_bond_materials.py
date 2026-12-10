"""Step 3: bond config, spring-bond operator, material configs, randomizer, recess depth / interface."""
import json
import unittest
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]


class SalolConfig(unittest.TestCase):
    def test_exact_content_and_consistency(self):
        d = json.loads((ROOT/'configs/pzt/salol-bond.json').read_text())
        self.assertEqual(len(d), 23); self.assertIsNone(d['bond_thickness_m']); self.assertIsNone(d['mechanical_loss_factor'])
        self.assertEqual(d['nominal_bond_thickness_m'], 3e-5); self.assertEqual(d['constrained_modulus_pa'], 8.909331e9)
        E, nu = d['young_modulus_pa'], d['poisson_ratio']
        self.assertLess(abs(E/(2*(1+nu))/d['shear_modulus_pa']-1), 1e-6)
        self.assertLess(abs(E*(1-nu)/((1+nu)*(1-2*nu))/d['constrained_modulus_pa']-1), 1e-6)

    def test_nominal_fallback_and_override_logged(self):
        from traxis.conforming_bond import load_bond
        b = load_bond(log=None)
        self.assertEqual((b.thickness_m, b.loss_factor, b.coverage), (3e-5, .02, 1.))
        self.assertEqual(b.used['thickness_m']['source'], 'nominal_bond_thickness_m')
        self.assertFalse(b.damper)
        b = load_bond(thickness_m=1e-5, log=None); self.assertEqual(b.used['thickness_m']['source'], 'override')
        with self.assertRaises(ValueError): load_bond(damper=True, log=None)


class Materials(unittest.TestCase):
    def test_defaults_reproduce_current_values(self):
        from examples.q5_pzt_refinement import material
        from traxis.config import Material
        from traxis.material_config import plate_material, pzt_material, scale_coupling
        self.assertEqual(plate_material()[0], Material())
        p, q = pzt_material()[0], material()
        for k in ('compliance_E_m2_n', 'd_c_n', 'permittivity_T_f_m'): self.assertTrue(np.array_equal(getattr(p, k), getattr(q, k)))
        self.assertEqual(p.density_kg_m3, q.density_kg_m3)
        with self.assertRaises(ValueError): pzt_material('sm412')          # planar-only profile, no 3-D tensor yet
        s = scale_coupling(p, 1.1); self.assertTrue(np.allclose(s.d_c_n, 1.1*p.d_c_n, rtol=0, atol=0))
        scale_coupling(p, .9)                                              # clamped permittivity stays positive


class Randomizer(unittest.TestCase):
    def test_reproducible_ranges_and_independence(self):
        from traxis.randomizer import Randomizer as R
        a, b = R(11).samples(200), R(11).samples(200)
        self.assertEqual(a, b); self.assertEqual(R(11).sample(57), a[57]); self.assertNotEqual(R(12).sample(0), a[0])
        cfg = json.loads((ROOT/'configs/randomizer.json').read_text()); bc = json.loads((ROOT/'configs/pzt/salol-bond.json').read_text())
        for s in a:
            self.assertTrue(all(abs(v) <= cfg['pzt_position_offset_m'] for v in s['pzt_offset_m']))
            self.assertTrue(.9 <= s['pzt_radius_scale'] <= 1.1 and .9 <= s['pzt_coupling_scale'] <= 1.1)
            self.assertTrue(bc['bond_thickness_range_m'][0] <= s['bond_thickness_m'] <= bc['bond_thickness_range_m'][1])
            self.assertTrue(bc['mechanical_loss_factor_range'][0] <= s['bond_loss_factor'] <= bc['mechanical_loss_factor_range'][1])
            self.assertTrue(bc['coverage_fraction_range'][0] <= s['bond_coverage'] <= bc['coverage_fraction_range'][1])
            self.assertLessEqual(abs(s['recess_depth_m']-cfg['recess_nominal_depth_m']), cfg['recess_depth_tolerance_m'])
            self.assertLessEqual(abs(s['recess_diameter_m']-cfg['recess_nominal_diameter_m']), cfg['recess_diameter_tolerance_m'])
        t = np.log([s['bond_thickness_m'] for s in a]); self.assertLess(abs(t.mean()-np.log([1e-5, 6e-5]).mean()), .15)  # log-uniform

    def test_recess_interface_follows_sampled_depth(self):
        from traxis.randomizer import Randomizer as R, recess
        from traxis.recess_slab import build_mesh
        base = dict(c=(.025, 0.), R=.006, depth=.0015, P=.0075, n_in=2, n_out=2)
        cfg = json.loads((ROOT/'configs/randomizer.json').read_text())
        for k in range(3):
            s = R(5).sample(k); s['recess_diameter_m'] = .012+(s['recess_diameter_m']-cfg['recess_nominal_diameter_m'])
            rec, z = recess(s, base); self.assertEqual(z, s['recess_depth_m'])
            m = build_mesh(.05, .025, .0025, .003175, 5, recess=rec, interface_z=z)
            zmin, zmax = m.X[..., 2].min(axis=1), m.X[..., 2].max(axis=1)
            self.assertTrue(np.all((zmax <= z+1e-15) | (zmin >= z-1e-15)))        # no element straddles the floor
            r = np.hypot(m.points[:, 0]-.025, m.points[:, 1]); floor = (r < rec['R']-1e-9) & (abs(m.points[:, 2]-z) < 1e-15)
            self.assertGreater(floor.sum(), 0)
            Xr = m.X[m.recess_elements]; self.assertLess(abs(Xr[..., 2].max()-z), 1e-15)  # recess volume ends at the floor


class SpringBond(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from traxis.pzt_receiver import DiskGeometry
        from traxis.rim_patch import build_mesh, conforming_disk
        from examples.q5_pzt_refinement import material
        cls.patch = dict(c=(.01, .01), R=.0035, P=.005, n_in=2, n_out=2, grade=1.5)
        cls.mesh = build_mesh(.02, .0025, .003175, [cls.patch])
        cls.geom = DiskGeometry((.01, .01), .0035, .0002, 'top', 1); cls.pm = material()
        cls.bm = conforming_disk(cls.mesh, cls.patch, cls.geom, 'full', 3)

    def _body(self, bond):
        from traxis.sparse_pzt import build_body
        n = 3*len(self.mesh.points)
        return build_body(self.mesh, self.patch, self.geom, 'full', self.pm, z_order=3, electrical='open',
                          fixed=np.zeros(n, bool), first_dof=n, bond=bond)

    def test_face_area_and_spring_values(self):
        from traxis.conforming_bond import face_areas, load_bond
        a = face_areas(self.bm); self.assertLess(abs(a.sum()/(np.pi*.0035**2)-1), 1e-6)
        b = load_bond(log=None); body = self._body(b); r = body.report['bond']
        self.assertLess(abs(r['bonded_face_area_m2']/(np.pi*.0035**2)-1), 1e-6)
        self.assertLess(abs(r['adhesive_mass_kg']/(1230*3e-5*np.pi*.0035**2)-1), 1e-6)
        nb = body.nfree; ne = len(body.gmap)-nb; Kb = body.K[nb:, nb:].diagonal()
        self.assertLess(abs(Kb.sum()/(np.pi*.0035**2*(2*b.shear_modulus_pa+b.constrained_modulus_pa)/3e-5)-1), 1e-6)
        self.assertEqual(body.C, None); self.assertTrue(np.all(body.tied[nb:])); self.assertFalse(np.any(body.tied[:nb]))

    def test_rigid_translation_and_perfect_default(self):
        from traxis.conforming_bond import load_bond
        body = self._body(load_bond(log=None)); nb = body.nfree; n = len(body.gmap); nbody = len(self.bm.points_m); ns = len(self.mesh.points)
        comp = np.r_[np.arange(nb)//nbody, body.gmap[nb:]//ns]            # full body: all 3 x nodes kept, component-major
        for c in range(3):
            x = (comp == c).astype(float); f = body.K@x
            self.assertLess(abs(f).max()/abs(body.K).max(), 1e-9)        # rigid translation: no elastic or bond force
        perfect = self._body(None); self.assertIsNone(perfect.C); self.assertEqual(perfect.report['bond'], 'perfect')
        self.assertTrue(np.any(perfect.tied)); self.assertEqual(len(perfect.gmap), 3*nbody)

    def test_coverage_damper_and_thin_limit(self):
        from traxis.conforming_bond import coverage_factors, face_areas, load_bond
        a = face_areas(self.bm); lower = np.flatnonzero(abs(self.bm.points_m[:, 2]) < 1e-12)
        for kind in ('edge', 'patch', 'nodes'):
            f, got = coverage_factors(self.bm.points_m[lower, :2], a[lower], .0035, .8, kind, seed=3)
            self.assertLess(abs(got-.8), .08); self.assertTrue(set(np.unique(f)) <= {0., 1.})
            self.assertTrue(np.array_equal(f, coverage_factors(self.bm.points_m[lower, :2], a[lower], .0035, .8, kind, seed=3)[0]))
        b = load_bond(coverage=.8, void_kind='edge', damper=True, reference_frequency_hz=2e5, log=None); body = self._body(b)
        self.assertIsNotNone(body.C); nb = body.nfree
        self.assertLess(abs(body.C[nb:, nb:].diagonal().sum()/(body.K[nb:, nb:].diagonal().sum()*.02/(2*np.pi*2e5))-1), 1e-12)
        self.assertLess(abs(body.report['bond']['coverage_achieved']-.8), .08)
        # thin-bond limit: static response of body + springs -> perfect bond as t -> 0 (small reduced problem)
        errs = []
        for t in (1e-5, 1e-7, 1e-9):
            errs.append(_static_gap(self, load_bond(thickness_m=t, log=None)))
        self.assertTrue(errs[0] > errs[1] > errs[2]); self.assertLess(errs[2], 1e-3*errs[0])


class BondedSlabGPU(unittest.TestCase):
    def test_cpu_gpu_energy_and_damper(self):
        from traxis.config import Material
        from traxis.conforming_bond import load_bond
        from traxis.rim_patch import host_system
        from traxis.sparse_pzt import SparseCoupledSlab, build_body
        c = SpringBond; SpringBond.setUpClass() if not hasattr(SpringBond, 'mesh') else None
        base, _, _ = host_system(c.mesh, Material(), power_iterations=30); n = 3*len(c.mesh.points); fixed = np.zeros(n, bool)
        res = {}
        for tag, bond in (('perfect', None), ('bond', load_bond(log=None)),
                          ('damped', load_bond(loss_factor=.1, damper=True, reference_frequency_hz=2e5, log=None))):
            b = build_body(c.mesh, c.patch, c.geom, 'full', c.pm, z_order=3, electrical='voltage', fixed=fixed, first_dof=n, bond=bond)
            for backend in ('gpu', 'cpu'):
                its = None if backend == 'gpu' else (gs.group.it_d, gs.group.it_m)
                slab = SparseCoupledSlab(base, fixed, [b], np.zeros(n), body_backend=backend, iterations=its)
                if backend == 'gpu': dt = .9*slab.stable_dt(300); gs = slab
                sig = np.zeros(300 if backend == 'gpu' else 100); sig[0] = 1.
                r = slab.run(dt, sig, len(sig), receivers=(0,), energy_every=10, damping=True)
                res[tag, backend] = r
            g, cpu = res[tag, 'gpu'], res[tag, 'cpu']
            self.assertLess(abs(g.volt[:100]-cpu.volt).max()/abs(g.volt[:100]).max(), 1e-10)
            e = g.energy[1:]
            if tag == 'damped': self.assertTrue(np.all(np.diff(e) <= 1e-12*e.max()))     # dashpot only removes energy
            else: self.assertLess((e.max()-e.min())/e.mean(), 1e-9)                       # conservative (no absorbing frame)
        self.assertGreater(abs(res['bond', 'gpu'].volt-res['perfect', 'gpu'].volt).max(), 0)


class PatchOffset(unittest.TestCase):
    def test_offset_rim_adaptive_rings_and_symmetry_guard(self):
        from traxis.pzt_receiver import DiskGeometry
        from traxis.randomizer import adaptive_n_out, pzt_patch
        from traxis.rim_patch import build_mesh, conforming_disk
        from traxis.sparse_pzt import build_body
        from examples.q5_pzt_refinement import material
        base = dict(c=(.01, .01), R=.0035, P=.005, n_in=2, n_out=2, grade=1.5)
        self.assertEqual(adaptive_n_out(base), 2)
        self.assertEqual(adaptive_n_out(dict(base, R=.00385, disk_offset=(.0005, 0.))), 1)
        self.assertEqual(adaptive_n_out(dict(base, R=.00315, disk_offset=(.0005, .0005))), 2)
        s = dict(pzt_offset_m=(.0005, -.0003), pzt_radius_scale=1.1); p = pzt_patch(s, base); self.assertEqual(p['n_out'], 1)
        m = build_mesh(.02, .0025, .003175, [p]); cen = np.array([.0105, .0097])
        r = np.hypot(*(m.points[:, :2]-cen).T); self.assertGreater((abs(r-p['R']) < 1e-9).sum(), 4*4*5)   # rim nodes on the shifted circle
        g = DiskGeometry(tuple(cen), p['R'], .0002, 'top', 1); n = 3*len(m.points)
        b = build_body(m, p, g, 'full', material(), z_order=3, electrical='open', fixed=np.zeros(n, bool), first_dof=n)
        self.assertGreater(b.tied.sum(), 0)
        with self.assertRaises(ValueError): conforming_disk(m, p, g, 'quarter', 3)       # offset breaks quarter symmetry
        with self.assertRaises(ValueError): conforming_disk(m, dict(p, disk_offset=(0., .0003)), g, 'half', 3)
        conforming_disk(m, dict(p, disk_offset=(.0003, 0.)), g, 'half', 3)               # x offset keeps the y = 0 plane


def _static_gap(case, bond):
    """Body under an in-plane top load with the host face held fixed (springs to ground): max face slip relative to
    the top displacement. Tends to 0 as the bond stiffens (perfect-bond limit)."""
    from scipy.sparse.linalg import spsolve
    body = case._body(bond); nb = body.nfree; nbody = len(case.bm.points_m)
    K = body.K[:nb, :nb].tocsc(); f = np.zeros(nb)
    top = np.flatnonzero(np.isclose(case.bm.points_m[:, 2], .0002)); f[top] = 1.          # x load (component 0 block)
    u = spsolve(K, f)
    face = np.flatnonzero(np.isclose(case.bm.points_m[:, 2], 0.))
    return float(abs(u[face]).max()/abs(u[top]).max())


if __name__ == '__main__':
    unittest.main()
