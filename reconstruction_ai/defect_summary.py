"""Defect-level results by measurement count. Misses and false alarms always
stay beside the errors, because errors exist only for defects that were found."""
import csv
import os
from pathlib import Path

import numpy as np

# (column, how repeats inside one plate combine, how plates combine)
COLUMNS=(("depth_abs_error_mm","mean","mean"),("depth_bias_mm","mean","mean"),("underestimated_fraction","mean","mean"),
         ("worst_underestimate_defect_mean_mm","max","max"),("worst_underestimate_pixel_mm","max","max"),
         ("dice","mean","mean"),("diameter_abs_error_mm","mean","mean"),("diameter_bias_mm","mean","mean"),
         ("location_error_mm","mean","mean"),("misses_per_scan","mean","mean"),("miss_fraction","mean","mean"),
         ("false_alarms_per_scan","mean","mean"),("merged_predictions_per_scan","mean","mean"))


def scan_values(metrics):
    d=metrics.get("defects")
    if d is None:return None
    true=d["true_defects"]
    return {"depth_abs_error_mm":d["depth_abs_error_mm"],"depth_bias_mm":d["depth_bias_mm"],
            "underestimated_fraction":d["underestimated_defects"]/d["depth_scored_defects"] if d["depth_scored_defects"] else None,
            "worst_underestimate_defect_mean_mm":d["worst_underestimate_defect_mean_mm"],
            "worst_underestimate_pixel_mm":d["worst_underestimate_pixel_mm"],
            # An empty map scores Dice 1 on a healthy plate; that is not shape accuracy.
            "dice":metrics["overlap_known"]["dice"] if true else None,
            "diameter_abs_error_mm":d["diameter_abs_error_mm"],"diameter_bias_mm":d["diameter_bias_mm"],"location_error_mm":d["location_error_mm"],
            "misses_per_scan":float(d["misses"]) if true else None,"miss_fraction":d["misses"]/true if true else None,
            "false_alarms_per_scan":float(d["false_alarms"]),"merged_predictions_per_scan":float(len(d["merged_predictions"]))}


def summarize(rows):
    """Average repeats within each independent plate, then across plates."""
    counts={}
    for row in rows:
        values=scan_values(row["metrics"])
        if values is not None:counts.setdefault(row["count"],{}).setdefault(row["group_id"],[]).append((values,row["metrics"]["defects"]))
    table=[]
    for count,groups in sorted(counts.items()):
        scans=[d for items in groups.values() for _,d in items]
        out={"measurement_count":count,"plates":len(groups),"scans":len(scans),"true_defects_in_scans":sum(d["true_defects"] for d in scans),
             "matched_defects_in_scans":sum(len(d["matched"]) for d in scans),
             "misses_in_scans":sum(d["misses"] for d in scans),"false_alarms_in_scans":sum(d["false_alarms"] for d in scans)}
        for name,within,across in COLUMNS:
            plates=[]
            for items in groups.values():
                known=[v[name] for v,_ in items if v[name] is not None]
                if known:plates.append(float(getattr(np,within)(known)))
            out[name]=float(getattr(np,across)(plates)) if plates else None
            if across=="mean":out[name+"_plate_std"]=float(np.std(plates)) if plates else None
        table.append(out)
    return table


def write_table(path,table):
    """CSV beside the JSON; empty cells mean "not measurable", never zero."""
    with Path(path).open("x",newline="",encoding="utf-8") as f:
        if table:
            writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)


def plot_summary(path,tables,note=None):
    """tables: {method label: summarize(rows)}. One panel per result, one axis each."""
    os.environ["MPLCONFIGDIR"]=str(Path(__file__).parent/"runs/matplotlib-cache")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    colors=("#257de0","#f47230","#00b894","#f2a600","#ee7fac","#008a17","#6a4ce2","#ec4647");markers="osD^vPX*"
    if len(tables)>len(colors):raise ValueError("at most eight methods per plot; split the comparison instead")
    panels=(("depth_abs_error_mm","Defect depth error (mm)"),("depth_bias_mm","Depth bias, predicted - true (mm)"),
            ("dice","Dice, plates with defects"),("diameter_abs_error_mm","Diameter error (mm)"),
            ("location_error_mm","Location error (mm)"),("misses_per_scan","Missed defects per scan"),
            ("false_alarms_per_scan","False alarms per scan"),("worst_underestimate_pixel_mm","Worst pixel too shallow (mm)"))
    fig,axes=plt.subplots(2,4,figsize=(14,6.4),constrained_layout=True)
    for ax,(key,title) in zip(axes.flat,panels):
        drawn=False
        for i,(method,table) in enumerate(sorted(tables.items())):
            points=[(r["measurement_count"],r[key]) for r in table if r[key] is not None]
            if points:
                drawn=True;ax.plot(*zip(*points),color=colors[i],marker=markers[i],markersize=6,linewidth=2,label=method)
        ax.set_title(title,fontsize=10,color="#191919",loc="left");ax.set_xlabel("Measurements",color="#666666")
        ax.tick_params(colors="#666666",length=0);ax.grid(axis="y",color="#e7e7e7",linewidth=.8);ax.set_axisbelow(True)
        for side in ("top","right","left"):ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2");ax.xaxis.set_major_locator(MaxNLocator(5,integer=True))
        if not drawn:ax.set_yticks([]);ax.text(.5,.5,"not measurable\n(no matched defects)",transform=ax.transAxes,ha="center",va="center",color="#666666")
        elif key=="dice":ax.set_ylim(0,1.05)
        elif key=="depth_bias_mm":
            limit=max(.1,1.15*max(abs(v) for line in ax.lines for v in line.get_ydata()));ax.set_ylim(-limit,limit);ax.axhline(0,color="#c2c2c2",linewidth=1)
        else:ax.set_ylim(0,max(.1,1.15*max(v for line in ax.lines for v in line.get_ydata())))
    if len(tables)>1:fig.legend(*axes[1,2].get_legend_handles_labels(),loc="outside upper right",ncols=min(4,len(tables)),frameon=False)
    if note:fig.suptitle(note,fontsize=11,x=.01,ha="left")
    fig.savefig(path,dpi=120);plt.close(fig)
