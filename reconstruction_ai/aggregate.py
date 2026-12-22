"""Export group-aware evaluation tables and training-size learning curves."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .defect_summary import plot_summary,summarize,write_table
from .train import ai_output, save_json


def aggregate(runs, output):
    """Runs are (method label, evaluation directory); labels identify ablations.

    First average repeat scans/subsets within each independent specimen group,
    then across groups. Report group standard deviation, not a misleading
    confidence interval based on correlated waveforms. All row metrics survive
    in the original JSONL, including false positives and missed defects.
    """
    out=ai_output(output)
    out.mkdir(parents=True,exist_ok=False)
    table=[];defects=[];curves={}
    for method, directory in runs:
        directory=Path(directory)
        if (directory/"failure.json").exists():
            raise ValueError("evaluation is incomplete; inspect failure.json and retained case rows before aggregating")
        provenance=json.loads((directory/"provenance.json").read_text())
        groups={}
        rows=[json.loads(line) for line in (directory/"metrics.jsonl").read_text().splitlines()]
        label=f"{method}, {provenance['training_group_count']} training plates"
        while label in curves:label+=" (another run)"
        curves[label]=summarize(rows)
        defects+=[{"method":method,"evaluation":str(directory),"training_groups":provenance["training_group_count"],
                   "fixture_only":provenance["fixture_only"],**row} for row in curves[label]]
        for row in rows:
            metric=row["metrics"].get("material_loss_whole_known",{}).get("mae_mm")
            if metric is not None:
                groups.setdefault((row["count"],row["group_id"]),[]).append(metric)
        counts=sorted({k[0] for k in groups})
        for count in counts:
            means=[np.mean(v) for (n,_),v in groups.items() if n==count]
            table.append({"method":method,"evaluation":str(directory),"measurement_count":count,
                          "training_groups":provenance["training_group_count"],"test_groups":len(means),
                          "group_mean_mae_mm":float(np.mean(means)),"group_std_mae_mm":float(np.std(means)),
                          "fixture_only":provenance["fixture_only"]})
    save_json(out/"group-summary.json",table)
    write_table(out/"group-summary.csv",table)
    save_json(out/"defect-summary.json",defects);write_table(out/"defect-summary.csv",defects)
    fixture="Random fixture; no physical accuracy claim" if any(x["fixture_only"] for x in defects) else None
    # Fold large studies into several readable files instead of reusing colors.
    drawn=[(k,v) for k,v in curves.items() if v]
    for start in range(0,len(drawn),8):
        plot_summary(out/("defect-summary.png" if start==0 else f"defect-summary-{start//8+1}.png"),dict(drawn[start:start+8]),fixture)
    os.environ["MPLCONFIGDIR"]=str(Path(__file__).parent/"runs/matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True)
    if any(x["fixture_only"] for x in table): fig.suptitle("Random fixture; no physical accuracy claim",fontsize=10)
    for method in sorted({x["method"] for x in table}):
        for count in sorted({x["measurement_count"] for x in table if x["method"]==method}):
            rows=[x for x in table if x["method"]==method and x["measurement_count"]==count]
            rows.sort(key=lambda x:x["training_groups"])
            ax.plot([x["training_groups"] for x in rows],[x["group_mean_mae_mm"] for x in rows],marker="o",label=f"{method}, M={count}")
    ax.set(xlabel="Independent training groups",ylabel="Held-out loss-map MAE (mm)")
    if table: ax.legend(fontsize=8)
    fig.savefig(out/"training-size-curve.png",dpi=120); plt.close(fig)
    return table


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="append",required=True,help="method=AI evaluation directory; repeat for each run")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps({"summary_rows":len(aggregate([x.split("=",1) for x in a.run],a.output))}))
