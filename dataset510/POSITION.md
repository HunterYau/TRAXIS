# Own position error and glue thickness for every PZT (for the AI session)

Every real plate has its own small PZT position errors and its own glue. This tool applies both to finished signals. **No plate file is changed.** Code: `examples/dsm_move_tool.py`; glue: `dataset510/GLUE.md`.

```powershell
# in this folder (branch research/glue-table), with the Python environment of the dataset; needs no other data; must end with PASS
& $py -m examples.dsm_move_tool example
```

## Use: healthy scan from plate A, damaged scan from plate B
Run from the main folder of this branch. `parts_file` comes from the glue step (`GLUE.md`).

```python
import numpy as np
from examples.dsm_glue_tool import Glue
from examples.dsm_move_tool import HealthyTool

healthy_file = r'<dataset folder>\shared\healthy_response.npz'
T, G = HealthyTool(healthy_file), Glue(healthy_file)          # load once
rng = np.random.default_rng(seed)

eA, eB = T.draw(rng), T.draw(rng)                             # each: moves_mm (x, y) and um for P1-P8
a = T.adjust(**eA);                              healthy_scan = T.signals(a)
b = T.damaged(G, plate_file, parts_file, **eB);  damaged_scan = T.signals(b) + T.signals(b, 'response')
# signals: (56 pairs, 7 bursts, times); pairs in T.h['transmitter'], T.h['receiver']; save a['move_mm'], a['glue_um'], b['move_mm'], b['glue_um']
```

- Draw **once per plate**, never per pair or per frequency: all 56 pairs of one scan share the same 8 positions and 8 thicknesses. Plates A and B get separate draws.
- `T.draw`: x and y each uniform in +-0.1 mm, glue uniform in 10-60 um. Other glue ranges: `T.draw(rng, um=(20., 40.))`.
- `moves_mm` = true centre minus planned centre. The AI must not get these values as input, only the planned positions.
- Fix the draws of the validation and test plates once (own seed) and save them. About 0.3 s per scan; healthy scans can be made in advance and reused.

## Accuracy and limits
- Healthy signals, receivers moved 0.1-0.3 mm, against a direct simulation: worst error 0.8 % (envelope) and 0.0013 periods; without correction 5.3 % and 0.020.
- Not checked by a direct simulation: moved senders (calculated by reciprocity) and moves together with other glue thicknesses.
- **The hole's own signal gets the glue but not the position errors.** For receivers moved 0.1 mm this leaves out about 4 % of the hole signal (one hole 40 x 2 mm, one sender).
- Moves above 0.3 mm are refused.
- For shallow holes (0.75 mm) the change from the position errors of two plates is at least as big as the hole signal in part of the 280 signals per plate: 27 % for 20 mm, 14 % for 30 mm, 10 % for 40 mm diameter. For 1.4-2.0 mm depth: under 4 %.
