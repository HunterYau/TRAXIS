# Diagnostic only (Codex suggestion 2): the K1-K4 check driver with walls3-raycorner-2 (exact segment ends, all switches
# per bracket), into isolated folders; the committed v1 matrices and check JSONs are not touched.
import sys
from pathlib import Path
from examples import dsm_walls3_tables as w3, dsm_walls3_checks as ck
w3.OUT = Path('outputs/dsm/walls3_diag_v2'); ck.OUT = Path('outputs/dsm/walls3_diag_v2/checks')
ck.check(int(sys.argv[1]))
