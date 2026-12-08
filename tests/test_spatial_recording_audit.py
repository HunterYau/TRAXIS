import unittest,tempfile
from pathlib import Path
import numpy as np
from examples.defect_spatial_recording_audit import mesh_stats


class RecordingGeometryTests(unittest.TestCase):
    def test_rotated_valid_cell_has_positive_physical_widths(self):
        xyz=np.stack(np.meshgrid(np.linspace(0,-.003,3),np.linspace(0,-.004,3),np.linspace(0,.001,3),indexing='ij'),axis=-1).reshape(-1,3)
        root=Path('outputs/spatial-accuracy');root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as d:
            p=Path(d)/'mesh.npz';np.savez(p,host_points_m=xyz,host_cells=np.arange(27)[None])
            r=mesh_stats(p,dict(geometry=dict(defect_depth_m=0.,defect_center_xy_m=[0.,0.],defect_diameter_m=.1)))
            np.testing.assert_allclose(r['minimum_width_mm'],[3.,4.,1.])
            np.testing.assert_allclose(r['max_axis_aligned_element_width_mm'],[3.,4.,1.])

if __name__=='__main__':unittest.main()
