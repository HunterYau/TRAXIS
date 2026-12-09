# Phase 1: hard maximum element edge in `make_mesh`

**Bug.** In `traxis/defect_launch_geometry.make_mesh`, every axis interval that crosses a 35 mm patch square (PZTs and
recess) used one parent interval. That gave strips across the whole plate with edges of 35/(2n) mm. The curved PZT patch
atlas was also unchecked. The requested size is `bulk_parent_spacing_m / (2n)`.

**Fix.**
- `make_mesh` takes the requested edge as a hard limit: an optional `max_element_edge_m` in the resolution, otherwise
  bulk spacing/(2n).
- It raises the common atlas subdivision to the smallest n′ ≥ n at which every patch interior and every patch-width strip
  meets the limit.
  - A conforming atlas needs exactly one parent per patch square, so a common n′ is the only conforming fix.
- Bulk parents are then sized at 2n′ × limit.
- After construction, the measured largest edge is re-checked. If it exceeds the limit, a `ValueError` is raised.
- An unattainable request (n′ > 12, or a thickness layer larger than the limit) is also rejected with a `ValueError`.
- `topology_counts` uses the same n′ and still matches the built mesh exactly.
- Edge length is measured as the corner–midnode–corner polyline of each of the 12 Q2 hexahedron edges.

**Result** (config `configs/research/defect-h100-two-mesh.json`, the archived study):

| mesh | limit | old largest edge (where) | new largest edge | n → n′ | host elements old → new | mech. DOFs old → new |
|---|---|---|---|---|---|---|
| coarse | 4.000 mm | 5.312 mm (PZT patch annulus); 4.375 mm strips; 8,688 elements over | 3.875 mm | 4 → 6 | 42,688 → 44,208 | 1,309,857 → 1,380,417 |
| fine | 2.667 mm | 3.541 mm (PZT patch annulus); 2.917 mm strips; 29,184 elements over | 2.656 mm | 6 → 8 | 143,856 → 157,440 | 4,114,125 → 4,546,989 |

**Legacy meshes.** Setting `mesh_version: "v1"` in a resolution rebuilds the archived dd828e8 meshes, bit-identical in
points and connectivity for host and PZT body (42,688 / 143,856 host elements). The default is `"v2"`. The version is
recorded as `host.mesh_version` and in `topology_counts`.

**Before any run.** The v2 meshes are new meshes. Their stable time steps are unknown: the smallest elements inside the
patches are smaller now. Fresh stability limits must be computed before any time stepping.

**This fix does not justify rerunning the Q2 study.** The Q2 failure is set by the A0 wavelength resolution and by the
single floor element, not by these strips.

**Not changed.** The meshes are still Q2, and the recess floor still has one element through its thickness. This fix does
not address the Q2 A0 resolution problem.

**Tests.** The new `tests/test_defect_mesh_edge_limit.py` builds coarse and fine and asserts measured edge ≤ limit for
host and PZT body. It also checks that the counts match, that `v1` reproduces the archived counts, and that an
unattainable limit is rejected. The existing `tests/test_defect_launch_package.py` still passes. All 14 tests pass.
`h5py` (3.16.0) is now installed in the project venv and listed in `requirements.txt` / `requirements-lock.txt`.
