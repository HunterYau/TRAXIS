# K0b with all 9 receiver x source order blocks (Codex review); isolated output folder (committed k0fix_*.json untouched)
import sys
from pathlib import Path
from examples import dsm_walls3_checks as ck
ck.OUT = Path('outputs/dsm/k0full'); ck.k0fix(int(sys.argv[1]))
