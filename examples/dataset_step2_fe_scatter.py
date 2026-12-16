"""Dataset method step 2d, before any table run: Diligent's FE scatter between hole sizes at the same D/lambda
(digitised Fig. 5.11), which sets the FE tolerance max(5 %, scatter) (protocol docs/dataset-step2-protocol.md).

python -m examples.dataset_step2_fe_scatter   -> docs/research-results/dataset-step2/diligent_fe_scatter.json
"""
import json
from pathlib import Path

import numpy as np

SRC = Path('docs/research-results/validation-literature/digitised/diligent2003_fig5_11.json')
OUT = Path('docs/research-results/dataset-step2/diligent_fe_scatter.json')
DIGITISING_ERROR = .0017


def series():
    d = json.loads(SRC.read_text())['markers']
    return {int(k.split('_')[1][:-2]): np.array(sorted(v)) for k, v in d.items() if k.startswith('FE')}


def scatter_rows():
    S = series(); rows = []
    for D, s in S.items():
        for x, y in s:
            cov = {DD: float(np.interp(x, ss[:, 0], ss[:, 1])) for DD, ss in S.items() if ss[0, 0] <= x <= ss[-1, 0]}
            v = np.array(list(cov.values())); sc = float((v.max()-v.min())/(2*v.mean())) if len(v) > 1 else 0.
            tol = max(.05, sc)
            rows.append(dict(D_mm=D, D_over_lambda=float(x), R_FE=float(y), series_covering=sorted(cov), values_at_x=cov,
                             scatter_half_range=sc, tolerance=tol, digitising_floor=2*DIGITISING_ERROR/tol))
    return rows


if __name__ == '__main__':
    rows = scatter_rows(); sc = np.array([r['scatter_half_range'] for r in rows if len(r['series_covering']) > 1])
    out = dict(source=str(SRC), rule='scatter = (max - min) / (2 mean) over FE series covering the point D/lambda (linear '
               'interpolation between markers); tolerance = max(0.05, scatter); inconclusive if R_FE < 2 x 0.0017 / tolerance',
               points=len(rows), covered_by_2plus=int(len(sc)),
               quantiles_0_25_50_75_100=[float(q) for q in np.quantile(sc, [0, .25, .5, .75, 1])], rows=rows)
    OUT.parent.mkdir(parents=True, exist_ok=True); OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))
