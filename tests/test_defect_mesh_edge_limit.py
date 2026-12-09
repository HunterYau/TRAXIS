import json
import unittest
from pathlib import Path

from traxis.defect_launch_geometry import make_mesh, topology_counts, element_edge_lengths

CONFIG = Path(__file__).resolve().parents[1]/'configs/research/defect-h100-two-mesh.json'


class MeshEdgeLimitTests(unittest.TestCase):
    """The requested maximum element edge is a hard limit, including patch strips and interiors."""

    def test_coarse_and_fine_respect_requested_edge(self):
        config = json.loads(CONFIG.read_text())
        for resolution in config['meshes']:
            with self.subTest(mesh=resolution['id']):
                host, body = make_mesh(config, resolution)
                limit = config['geometry']['bulk_parent_spacing_m']/(2*resolution['subdivisions'])
                measured = element_edge_lengths(host).max()
                self.assertLessEqual(measured, limit*(1+1e-9))
                self.assertLessEqual(element_edge_lengths(body).max(), limit)
                counts = topology_counts(config, resolution)
                self.assertEqual(counts['host_elements'], len(host.hexahedra))
                self.assertEqual(counts['host_nodes'], len(host.points_m))

    def test_unattainable_limit_is_rejected(self):
        config = json.loads(CONFIG.read_text())
        resolution = dict(config['meshes'][0], max_element_edge_m=1e-3)
        with self.assertRaises(ValueError):
            make_mesh(config, resolution)


if __name__ == '__main__':
    unittest.main()
