"""Read-only Figure 5.11 audit. Writes new reports, never calls a simulation driver.

Run from the dataset worktree with --thesis pointing at the original Imperial PDF.
Dependencies: numpy, scipy, matplotlib and pdfplumber.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pdfplumber
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, linear_sum_assignment
from scipy.special import h2vp, hankel2, jvp

from traxis.config import Material
from traxis.dispersion import mode_velocity, wavenumber_rad_m


BASE = Path("docs/research-results")
DIGITIZED = BASE / "validation-literature/digitised/diligent2003_fig5_11.json"
ORIGINAL = BASE / "dataset-step2/diligent_fd_trimmed_v6.json"
STAGE1 = BASE / "validation-literature/diligent/results.json"
CACHE = Path("outputs/dataset-step2/fdtables")
DEST = BASE / "diligent-figure-audit"
MAT = Material(young_pa=70.75e9, poisson=.33, density_kg_m3=2700)
GEOMETRY = {30: (.140, .250), 40: (.130, .300), 50: (.125, .300)}
DIAMETERS = (30, 36, 50, 57, 60, 66, 72)
STATED_EXP_KHZ = np.array([150, 190, 220, 270, 340])


@lru_cache(maxsize=None)
def independent_k(frequency, thickness):
    """Symmetric Rayleigh–Lamb equation on the sub-longitudinal S0 branch.

    Here alpha is the real magnitude of the imaginary longitudinal thickness
    wavenumber; beta is the real shear thickness wavenumber. Dividing by cosh
    leaves a pole-free crossing between the two bulk speeds.
    """
    cl, ct = MAT.bulk_speeds_m_s
    omega = 2 * math.pi * frequency
    half = thickness / 2

    def residual(speed):
        k = omega / speed
        alpha = math.sqrt(k*k - (omega/cl)**2)
        beta = math.sqrt((omega/ct)**2 - k*k)
        return ((beta*beta - k*k)**2 * math.sin(beta*half)
                - 4*k*k*alpha*beta*math.tanh(alpha*half)*math.cos(beta*half))

    speed = brentq(residual, ct*(1+1e-8), cl*(1-1e-8), xtol=1e-9)
    return omega/speed


def diameter_ratio(frequency, diameter, thickness):
    return diameter/1000 * independent_k(float(frequency), thickness)/(2*math.pi)


def frequency_for(x, diameter, thickness):
    return brentq(lambda f: diameter_ratio(f, diameter, thickness)-x, 500, 290_000 if thickness == .005 else 480_000)


def reconstructed_x(x):
    return .5 + 5*x/6


def pdf_geometry(pdf, saved):
    """Recover line traces independently of the existing marker classifier."""
    with pdfplumber.open(pdf, pages=[118]) as document:
        page = document.pages[0]
        frame = next(line for line in page.lines if 190 < line["width"] < 195 and 560 < line["top"] < 567)
        left, right, bottom = frame["x0"], frame["x1"], frame["top"]
        top = next(line["top"] for line in page.lines if line["x0"] == left and 150 < line["height"] < 170)
        words = page.extract_words()
        axis_labels = [w for w in words if w["text"] in {"0", "3", "0.22"}
                       and top-10 < w["top"] < bottom+17 and left-25 < w["x0"] < right+5]
        markers = []
        traces = []
        for curve in page.curves:
            if not (left < curve["x0"] < curve["x1"] < right and top < curve["top"] < bottom
                    and curve["bottom"] < bottom+2 and curve["fill"]):
                continue
            path = curve["path"]
            if sum(item[0] == "c" for item in path) == 4 and curve["non_stroking_color"] == (0, 0, 0, 0):
                cx = (curve["x0"]+curve["x1"])/2
                cy = (curve["top"]+curve["bottom"])/2
                if cy > top+25:  # omit the experimental legend circle
                    markers.append((cx, cy))
            elif [item[0] for item in path] == ["m", "l", "l", "l", "l", "l", "l"]:
                vertices = np.array([item[1] for item in path[:-1]])
                a = vertices[vertices[:, 0] < curve["x0"]+.85].mean(axis=0)
                b = vertices[vertices[:, 0] > curve["x1"]-.85].mean(axis=0)
                if not traces or np.linalg.norm(traces[-1][-1]-a) > 1:
                    traces.append([a, b])
                else:
                    traces[-1][-1] = (traces[-1][-1]+a)/2
                    traces[-1].append(b)
        if len(traces) != len(DIAMETERS):
            raise ValueError(f"Expected seven connected FE traces, obtained {len(traces)}")

    def transform(points):
        arr = np.array(points, dtype=float)
        arr[:, 0] = 3*(arr[:, 0]-left)/(right-left)
        arr[:, 1] = .22*(bottom-arr[:, 1])/(bottom-top)
        return arr

    checks = {}
    converted = {}
    for diameter, trace in zip(DIAMETERS, traces):
        series = transform(trace)
        previous = np.array(next(rows for name, rows in saved.items() if name.startswith(f"FE_{diameter}mm")))
        nearest = np.argmin(np.linalg.norm(previous[:, None, :]-series[None, :, :], axis=2), axis=1)
        delta = previous - series[nearest]
        checks[diameter] = dict(old_count=len(previous), path_vertices=len(series),
                                max_dx=float(abs(delta[:, 0]).max()), max_dR=float(abs(delta[:, 1]).max()))
        converted[diameter] = series.tolist()
    circles = transform(markers)
    circles = circles[circles[:, 0].argsort()]
    delta = circles - np.array(saved["exp_open_circle"])
    return dict(frame_pdf_points=[left, top, right, bottom], labels=axis_labels, traces=converted,
                marker_checks=checks, open_circles=circles.tolist(),
                open_circle_max_dx=float(abs(delta[:, 0]).max()),
                open_circle_max_dR=float(abs(delta[:, 1]).max()))


class ScatteringCache:
    def __init__(self, diameter, thickness):
        tag = f"T{int(thickness*1000+.5)}_D{diameter}_d{thickness*500:g}_diligent"
        folder = CACHE / tag
        self.folder = folder
        self.state = json.loads((folder/"state.json").read_text())
        self.orders = np.array(sorted(map(int, self.state["orders"])))
        self.orders_factor = np.where(self.orders == 0, 1, 2)
        self.freqs = np.asarray(self.state["freqs_hz"])
        self.sorted = self.freqs.argsort()
        self.t = {key: [] for key in ("T1", "T2")}
        for order in self.orders:
            with np.load(folder/f"n{order}.npz") as data:
                np.testing.assert_array_equal(self.freqs, data["freqs"])
                for key in self.t:
                    self.t[key].append(data[key][:, 0, 0])
        self.t = {key: np.stack(value) for key, value in self.t.items()}
        self.thickness = thickness
        self.radius = diameter / 2000

    def ratio(self, f, source, receiver, method="linear", annulus="T1", omit=None, drop_last=0):
        if not self.freqs.min() <= f <= self.freqs.max():
            return None
        idx = int(np.argmin(abs(self.freqs-f)))
        weights = self.t[annulus]
        if abs(self.freqs[idx]-f) <= .001 and idx != omit:
            t = weights[:, idx]
        else:
            sort = self.sorted[self.sorted != omit] if omit is not None else self.sorted
            x = self.freqs[sort]
            u = weights[:, sort]
            if method == "pchip":
                t = PchipInterpolator(x, u.real, axis=1)(f) + 1j*PchipInterpolator(x, u.imag, axis=1)(f)
            else:
                t = np.array([np.interp(f, x, a.real)+1j*np.interp(f, x, a.imag) for a in u])
        k = independent_k(float(f), self.thickness)
        terms = self.orders_factor * t * hankel2(self.orders, k*(self.radius+source)) * h2vp(
            self.orders, k*(self.radius+receiver))
        if drop_last:
            terms = terms[:-drop_last]
        return float(abs(np.sum(terms))/abs(hankel2(1, k*abs(source-receiver))))

    def provenance(self):
        return dict(path=self.folder.as_posix(), bins=len(self.freqs), range_hz=[min(self.freqs), max(self.freqs)],
                    orders=self.orders.tolist(), rule_order=self.state["N"], dt_s=self.state["dt_s"],
                    dofs=self.state["dofs_full"], shape_wall_s=self.state.get("shape_wall_s"),
                    solve_cpu_s=sum(x["solve_cpu_s"] for x in self.state["orders"].values()),
                    max_solve_residual=max(x["max_residual"] for x in self.state["orders"].values()))


def verdict(prediction, reference, tolerance, floor):
    if prediction is None:
        return "not covered"
    if reference < floor:
        return "inconclusive"
    return "PASS" if abs(prediction/reference-1) <= tolerance else "FAIL"


def metrics(rows):
    errors = np.array([row["prediction"]-row["reference"] for row in rows
                       if row["status"] in ("PASS", "FAIL")])
    reference = np.array([row["reference"] for row in rows if row["status"] in ("PASS", "FAIL")])
    return dict(counts=dict(Counter(row["status"] for row in rows)),
                rmse=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
                mae=float(np.mean(abs(errors))) if len(errors) else None,
                median_abs_relative_pct=float(100*np.median(abs(errors/reference))) if len(errors) else None,
                signed_relative_range_pct=(100*np.array([min(errors/reference), max(errors/reference)])).tolist()
                if len(errors) else None)


def fe_rows(original, cache, mapping, source=1.020, receiver=.425, method="linear", annulus="T1", drop_last=0):
    rows = []
    for entry in original:
        x = mapping(entry["D_over_lam"])
        f = frequency_for(x, 72, .005)
        pred = cache.ratio(f, source, receiver, method=method, annulus=annulus, drop_last=drop_last)
        ref = entry["R_FE"]
        tol = entry["tolerance"]
        rows.append(dict(x=x, original_x=entry["D_over_lam"], frequency_hz=f, reference=ref, prediction=pred,
                         status=verdict(pred, ref, tol, .0034/tol), tolerance=tol,
                         abs_relative_error=None if pred is None else abs(pred/ref-1),
                         exact=bool(np.min(abs(cache.freqs-f)) <= .001)))
    return rows


def exp_ratio(cache, f, diameter, normalization):
    source, separation = GEOMETRY[diameter]
    raw = cache.ratio(f, source, source+separation)
    if normalization == "historical":
        factor = math.sqrt((1.020-.425)/1.020*source/separation)
    elif normalization == "text_one_leg":
        factor = math.sqrt(source/.900)
    elif normalization == "hankel_two_leg":
        # Replace both incident spreading legs, referenced to the actual hole
        # center and the distances stated in the Figure 5.11 discussion.
        k = independent_k(float(f), .003)
        h = lambda r: abs(hankel2(1, k*r))
        factor = (h(cache.radius+.900)/h(.900-.425))/(h(cache.radius+source)/h(separation))
    else:
        raise ValueError(normalization)
    return raw*factor


def exp_rows(original, caches, mapping, normalization):
    rows = []
    for entry in original:
        x = mapping(entry["D_over_lam"])
        ref = entry["R_exp"]
        candidates = []
        for diameter in GEOMETRY:
            if not diameter_ratio(120_000, diameter, .003) <= x <= diameter_ratio(340_000, diameter, .003):
                continue
            f = frequency_for(x, diameter, .003)
            pred = exp_ratio(caches[diameter], f, diameter, normalization)
            candidates.append(dict(diameter_mm=diameter, frequency_hz=f, prediction=pred,
                                   abs_relative_error=abs(pred/ref-1)))
        best = min(candidates, key=lambda row: row["abs_relative_error"], default={})
        pred = best.get("prediction")
        rows.append(dict(x=x, original_x=entry["D_over_lam"], reference=ref, prediction=pred,
                         status=verdict(pred, ref, .15, .023), candidates=candidates,
                         best_diameter_mm=best.get("diameter_mm")))
    return rows


def frequency_evidence(markers, traces):
    info = {}
    for diameter in DIAMETERS:
        raw = next(v for name, v in markers.items() if name.startswith(f"FE_{diameter}mm"))
        all_printed = [frequency_for(x, diameter, .005)/1000 for x, _ in raw]
        all_reconstructed = [frequency_for(reconstructed_x(x), diameter, .005)/1000 for x, _ in raw]
        path_reconstructed = [frequency_for(reconstructed_x(x), diameter, .005)/1000 for x, _ in traces[diameter]]
        info[diameter] = dict(printed_khz=all_printed, reconstructed_khz=all_reconstructed,
                              reconstructed_trace_khz=path_reconstructed)
    # A zero-diameter extrapolation from the six visible leading vertices
    # identifies the offset only, independently of the reflection values.
    leads = [(d, traces[d][0][0]) for d in DIAMETERS if d != 66]
    coeff = np.polyfit(*zip(*leads), 1)
    legacy_exp = [x for x, _ in markers["exp_open_circle"]]
    labels = [(d, int(f)) for d in GEOMETRY for f in STATED_EXP_KHZ]
    grid = np.array([diameter_ratio(f*1000, d, .003) for d, f in labels])
    matches = {}
    for name, transform in (("printed", lambda x: x), ("reconstructed", reconstructed_x)):
        position = np.array([transform(x) for x in legacy_exp])
        distance = abs(position[:, None]-grid)
        p, q = linear_sum_assignment(distance)
        matches[name] = [dict(marker=int(a+1), diameter_mm=labels[b][0], nominal_khz=labels[b][1],
                              abs_D_over_lambda_offset=float(distance[a,b])) for a,b in zip(p,q)]
    return dict(fe=info, leading_vertex_regression=dict(slope_per_mm=coeff[0], intercept=coeff[1]),
                exp_nominal_position_match=matches)


def interpolation_check(cache, source, receiver):
    # Leave out the old scored frequencies, which were solved in addition to
    # the uniform grid. This estimates interpolation near the actual benchmark.
    deltas = []
    for i,f in enumerate(cache.freqs):
        if not 98_000 <= f < 200_000 or abs(f*900e-6 - round(f*900e-6)) < 1e-7:
            continue
        exact = cache.ratio(f, source, receiver)
        deltas.append([f, exact, cache.ratio(f, source, receiver, omit=i), cache.ratio(f, source, receiver, method="pchip", omit=i)])
    d = np.array(deltas)
    return dict(rows=d.tolist(), worst_abs_linear=float(abs(d[:,2]-d[:,1]).max()),
                worst_abs_pchip=float(abs(d[:,3]-d[:,1]).max()))


def stage1_remap(markers):
    """Interpolate archived Cartesian curves under their original domain veto."""
    saved = json.loads(STAGE1.read_text())
    out = {}
    for scale, mapping in (("printed", lambda x: x), ("reconstructed", reconstructed_x)):
        rows = []
        for name, points in markers.items():
            if not name.startswith("FE"):
                continue
            diameter = int(name.split("_")[1][:-2])
            curve = saved["fe_curves"][str(diameter)]["rows"]
            raw_points = saved["domain_error_fe"][str(diameter)]
            domain_f, domain_error = zip(*sorted((float(f), e) for f,e in raw_points.items()))
            for old_x, ref in points:
                f = frequency_for(mapping(old_x), diameter, .005)
                pred = None
                contamination = None
                if not 50_000 <= f <= 200_000:
                    status = "not judged (band)"
                else:
                    pred = float(np.interp(f, [r["f"] for r in curve], [r["R"] for r in curve]))
                    contamination = float(np.interp(f/1000, domain_f, domain_error))
                    status = verdict(pred,ref,.05,.068)
                    if status != "inconclusive" and contamination > .025:
                        status = "inconclusive (domain)"
                    elif status == "inconclusive":
                        status = "inconclusive (digitising)"
                rows.append(dict(diameter_mm=diameter,frequency_hz=f,reference=ref,prediction=pred,
                                 status=status,domain_relative_error=contamination))
        out[scale] = dict(summary=metrics(rows),rows=rows)
        exp_rows = []
        for old_x,ref in markers["exp_open_circle"]:
            x = mapping(old_x)
            candidates = []
            for d in GEOMETRY:
                endpoints = [diameter_ratio(f,d,.003) for f in (120_000,340_000)]
                if not endpoints[0] <= x <= endpoints[1]:
                    continue
                f = frequency_for(x,d,.003)
                c = saved["exp_curves"][str(d)]["rows"]
                pred = float(np.interp(f,[r["f"] for r in c],[r["R_norm"] for r in c]))
                fd, domain = zip(*sorted((float(k),v) for k,v in saved["domain_error_exp"][str(d)].items()))
                candidates.append(dict(diameter_mm=d,frequency_hz=f,prediction=pred,
                                       domain_relative_error=float(np.interp(f/1000,fd,domain))))
            clean = [r for r in candidates if r["domain_relative_error"] <= .075]
            pred = min((r["prediction"] for r in clean),key=lambda a:abs(a-ref),default=None)
            status = verdict(pred,ref,.15,.023)
            if ref < .023:
                status = "inconclusive (digitising)"
            elif candidates and not clean:
                status = "inconclusive (domain)"
            exp_rows.append(dict(x=x,reference=ref,prediction=pred,candidates=candidates,status=status))
        out[scale]["experiment"] = dict(summary=metrics(exp_rows),rows=exp_rows)
    return out


def raw_trace_check(archive, fe, exp):
    """Reprocess Stage 1 traces: same five-cycle burst, vary reflection gate by one cycle."""
    from examples.validation_literature_diligent import burst_response, s0_channel, spectral
    from scipy.signal import hilbert

    @lru_cache(maxsize=None)
    def read(name):
        info = json.loads((archive/f"{name}.json").read_text())
        with np.load(archive/f"{name}.npz") as data:
            return data["disp"], float(data["dt"]), info

    def process(inc, scat, dt, f, thickness, source_to_receiver, paths, diameter):
        cg = mode_velocity(f,thickness,"S0",MAT).group_m_s
        ti = source_to_receiver/cg
        tn = paths/cg
        final = tn+(2*diameter+(np.pi-2)*diameter/2)/cg + 6/f
        t, iv = burst_response(inc,dt,f)
        _, sv = burst_response(scat,dt,f)
        mask_i = (ti-1/f <= t) & (t <= ti+6/f)
        si = abs(spectral(t,iv*mask_i,f))
        envelopes = np.abs(hilbert(sv)),np.abs(hilbert(iv))
        ratios = {}
        for shift in (-1,0,1):
            mask_s = (tn-1/f <= t) & (t <= final+shift/f)
            ratios[str(shift)] = abs(spectral(t,sv*mask_s,f))/si
        mask_s = (tn-1/f <= t) & (t <= final)
        return dict(spectral=ratios,envelope=float(envelopes[0][mask_s].max()/envelopes[1][mask_i].max()),
                    window_complete=bool(final+1/f <= t[-1]), windows_overlap=bool(ti+6/f >= tn-1/f))

    dd, dt, meta = read("FE-D72")
    hd, dt_h, meta_h = read("FE-H")
    source = meta["spec"]["xs"]
    receiver = meta["info"]["probes_xyz"][0][0]
    edge = meta["spec"]["xe"]
    r_inc = receiver-source
    path = 2*edge-source-receiver
    offsets = [q[0]-meta_h["spec"]["xs"] for q in meta_h["info"]["probes_xyz"][::2]]
    j = int(np.argmin(abs(np.array(offsets)-r_inc)))
    fe_result = []
    for row in fe:
        f = row["frequency_hz"]
        y = s0_channel(dd,0)
        a = process(y,y,dt,f,.005,r_inc,path,.072)
        hy = s0_channel(hd,j)
        bg = process(hy,hy,dt_h,f,.005,offsets[j],path,.072)
        fe_result.append(dict(frequency_hz=f,reference=row["reference"],frequency_domain=row["prediction"],
                              raw_cartesian=a,healthy_gate_background=bg["spectral"]["0"]))
    exp_result = []
    for i,row in enumerate(exp,1):
        for choice in row["candidates"]:
            d = choice["diameter_mm"]
            f = choice["frequency_hz"]
            hd,dt,meta = read(f"EXP-D{d}-H")
            dd,dt_d,_ = read(f"EXP-D{d}-D")
            if dt != dt_d:
                raise ValueError("Healthy and defective experiment records have unequal dt")
            source = meta["spec"]["xs"]
            receiver = meta["info"]["probes_xyz"][0][0]
            edge = meta["spec"]["xe"]
            hi = s0_channel(hd,0)
            dr = s0_channel(dd,0)-hi
            a = process(hi,dr,dt,f,.003,source-receiver,2*edge-source-receiver,d*.001)
            top = process(s0_channel(hd,0,"top"),s0_channel(dd,0,"top")-s0_channel(hd,0,"top"),
                          dt,f,.003,source-receiver,2*edge-source-receiver,d*.001)
            de,separation = GEOMETRY[d]
            factor = math.sqrt((1.020-.425)/1.020*de/separation)
            exp_result.append(dict(marker=i,diameter_mm=d,frequency_hz=f,reference=row["reference"],
                                   fd_normalized=choice["prediction"],normalization=factor,
                                   raw_cartesian=a,top_cartesian=top))
    return dict(FE72=fe_result,experiment=exp_result,healthy_fe_receiver_offset_m=offsets[j])


def graf_check():
    """Check the source-origin translation and sign/order factors independently."""
    values = []
    for f in (100_000,150_000,200_000):
        k = independent_k(f,.005)
        n = np.arange(34)
        source = 1.056
        r = .051
        derivative = np.sum(np.where(n==0,1,2)*hankel2(n,k*source)*jvp(n,k*r))
        expected = hankel2(1,k*(source-r))
        values.append(float(abs(derivative/expected-1)))
    return values


def save_graphs(dest, frequency, fe, exp, caches, raw):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1,2,figsize=(11,4.5),layout="constrained",sharey=True)
    for i, (panel, key, title) in enumerate(zip(ax, ("printed_khz", "reconstructed_khz"),
                                             ("Printed 0 to 3 labels", "Inferred 0.5 to 3 scale"))):
        panel.axvspan(100,200,color="#dbe8e7",label="Thesis FE band (100–200 kHz)")
        for d in DIAMETERS:
            f = frequency["fe"][d][key]
            panel.scatter(f, [d]*len(f), s=19, color="#146075")
        if i == 1:
            for f in range(100, 201, 10):
                panel.axvline(f, color="#b0c8c8", lw=.6, zorder=0)
        panel.set(xlabel="Inferred frequency (kHz)", ylabel="FE recess diameter (mm)" if i==0 else "", title=title,
                  xlim=(0,210), yticks=DIAMETERS)
    fig.legend(*ax[0].get_legend_handles_labels(),loc="outside upper center",frameon=False,fontsize=9)
    fig.savefig(dest/"frequency-mapping.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained",sharey=True)
    fs = np.linspace(70_000,200_000,500)
    c = caches["FE72"]
    for ax, key, title in zip(axes, ("printed", "reconstructed"), ("Printed scale", "Inferred scale")):
        ax.plot(fs/1000,[c.ratio(f,1.020,.425) for f in fs],color="#146075",label="TRAXIS, complex cache interpolation")
        rows = fe[key]
        ax.scatter([r["frequency_hz"]/1000 for r in rows],[r["reference"] for r in rows],
                   facecolors="white",edgecolors="#be592c",label="Diligent FE, digitized")
        for r in rows:
            if r["prediction"] is not None:
                ax.vlines(r["frequency_hz"]/1000,min(r["reference"],r["prediction"]),max(r["reference"],r["prediction"]),
                          lw=.7,color="#9d9893",alpha=.8)
        ax.set(title=title,xlabel="Frequency (kHz)",xlim=(70,201),ylim=(0,None))
    axes[0].set_ylabel("S0 reflection amplitude ratio")
    axes[1].legend(loc="lower left",frameon=False,fontsize=8)
    fig.savefig(dest/"fe-d72-comparison.png",dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained",sharey=True)
    colors = {30:"#146075",40:"#538144",50:"#815b9e"}
    for ax, key, title in zip(axes, ("printed", "reconstructed"), ("Printed scale", "Inferred scale")):
        fs = np.linspace(120_000,340_000,500)
        for d, color in colors.items():
            ax.plot([diameter_ratio(f,d,.003) for f in fs],
                    [exp_ratio(caches[d],f,d,"historical") for f in fs],color=color,label=f"TRAXIS D{d} mm")
        ax.scatter([r["x"] for r in exp[key]],[r["reference"] for r in exp[key]],
                   facecolors="white",edgecolors="#be592c",label="Diligent EMAT, diameter unlabeled")
        ax.set(title=title,xlabel="Diameter / S0 phase wavelength",xlim=(.6,3.25),ylim=(0,.14))
    axes[0].set_ylabel("Normalized S0 reflection amplitude ratio")
    axes[1].legend(loc="upper right",frameon=False,fontsize=8)
    fig.savefig(dest/"experiment-comparison.png",dpi=200)
    plt.close(fig)

    if raw:
        rows = raw["FE72"]
        fk = np.array([r["frequency_hz"]/1000 for r in rows])
        fig, (a,b) = plt.subplots(2,1,figsize=(8,6.1),layout="constrained",sharex=True)
        a.scatter(fk,[r["reference"] for r in rows],facecolors="white",edgecolors="#be592c",
                  label="Diligent FE, inferred scale")
        a.plot(fk,[r["frequency_domain"] for r in rows],"o-",color="#146075",label="TRAXIS, circular frequency cache")
        a.plot(fk,[r["raw_cartesian"]["spectral"]["0"] for r in rows],"s--",color="#6e5193",
               label="TRAXIS, archived Cartesian gate")
        alternatives = np.array([list(r["raw_cartesian"]["spectral"].values()) for r in rows])
        a.fill_between(fk,alternatives.min(axis=1),alternatives.max(axis=1),color="#6e5193",alpha=.13,
                       label="Move reflection gate end by ±1 cycle")
        a.set_ylabel("S0 reflection amplitude ratio")
        a.legend(frameon=False,fontsize=8)
        b.semilogy(fk,[r["healthy_gate_background"] for r in rows],"o-",color="#536c42",label="Healthy stage 1 record")
        b.axhline(.005,color="#767676",ls=":",label="Follow-up background criterion")
        b.set(xlabel="Inferred frequency (kHz)",ylabel="Reflection-gate background / incident")
        b.legend(frameon=False,fontsize=8)
        fig.savefig(dest/"archived-gate-check.png",dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thesis", type=Path, required=True)
    parser.add_argument("--stage1-raw", type=Path, help="Optional directory containing archived Stage 1 NPZ/JSON pairs")
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    old = json.loads(ORIGINAL.read_text())
    markers = json.loads(DIGITIZED.read_text())["markers"]
    digitization = pdf_geometry(args.thesis, markers)
    frequency = frequency_evidence(markers, digitization["traces"])
    caches = {d: ScatteringCache(d,.003) for d in GEOMETRY}
    caches["FE72"] = ScatteringCache(72,.005)
    original_exp = old["exp"][0]["rows"]
    original_fe = old["fe"]
    fe = {"printed": fe_rows(original_fe,caches["FE72"],lambda x:x),
          "reconstructed": fe_rows(original_fe,caches["FE72"],reconstructed_x)}
    for label, kwargs in {
        "pchip":{"method":"pchip"}, "annulus_2":{"annulus":"T2"}, "without_last_3_orders":{"drop_last":3},
        "source_900mm":{"source":.900}, "source_960mm":{"source":.960},
        "receiver_350mm":{"receiver":.350},
    }.items():
        fe[label] = fe_rows(original_fe,caches["FE72"],reconstructed_x,**kwargs)
    exp = {"printed":exp_rows(original_exp,caches,lambda x:x,"historical"),
           "reconstructed":exp_rows(original_exp,caches,reconstructed_x,"historical")}
    for norm in ("hankel_two_leg","text_one_leg"):
        exp[norm] = exp_rows(original_exp,caches,reconstructed_x,norm)
    fe_delta = max(abs(a["R_sim"]-b["prediction"]) for a,b in zip(original_fe,fe["printed"]))
    exp_delta = max(abs(a["per_hole"][str(c["diameter_mm"])]["R_sim"]-c["prediction"])
                    for a,b in zip(original_exp,exp["printed"]) for c in b["candidates"])
    if max(fe_delta,exp_delta) > 1e-6:
        raise ArithmeticError("Historical replay did not reproduce the saved comparison")
    dispersion = []
    for t in (.003,.005):
        for f in (100_000,150_000,200_000,340_000 if t==.003 else 198_000):
            k = independent_k(f,t)
            ref = wavenumber_rad_m(f,t,"S0",MAT)
            vel = mode_velocity(f,t,"S0",MAT)
            dispersion.append(dict(thickness_mm=t*1000,frequency_khz=f/1000,wavelength_mm=2000*math.pi/k,
                                   phase_m_s=2*math.pi*f/k,group_m_s=vel.group_m_s,relative_to_existing=abs(k/ref-1)))
    summary = dict(fe={k:metrics(v) for k,v in fe.items()}, exp={k:metrics(v) for k,v in exp.items()},
                   historical_replay_max_abs=dict(fe=fe_delta,exp=exp_delta),
                   interpolation=interpolation_check(caches["FE72"],1.020,.425))
    with args.thesis.open("rb") as stream:
        thesis_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    stage1 = stage1_remap(markers)
    traces = raw_trace_check(args.stage1_raw,fe["reconstructed"],exp["reconstructed"]) if args.stage1_raw else None
    cache72 = caches["FE72"]
    frequency_sensitivity = []
    for row in fe["reconstructed"]:
        f = row["frequency_hz"]
        bounds = np.linspace(max(cache72.freqs.min(),f-1000),min(cache72.freqs.max(),f+1000),21)
        ratios = [cache72.ratio(x,1.020,.425) for x in bounds]
        frequency_sensitivity.append(dict(frequency_hz=f,r_min=min(ratios),r_max=max(ratios)))
    result = dict(summary=summary, thesis_sha256=thesis_hash,
                  digitization=digitization, frequency=frequency, dispersion=dispersion,
                  caches={k:c.provenance() for k,c in caches.items()}, fe=fe, experiment=exp,
                  stage1_remap=stage1, stage1_raw_check=traces, graf_derivative_relative=graf_check(),
                  fe_marker_sensitivity_plus_minus_1khz=frequency_sensitivity)
    (args.out/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    with (args.out/"comparisons.csv").open("w",newline="",encoding="utf-8") as stream:
        fields = ["study","variant","marker","original_x","x","diameter_mm","frequency_hz",
                  "reference","prediction","signed_relative_error_pct","tolerance","marker_status"]
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for study, variants in (("FE72",fe),("experiment",exp)):
            for variant, rows in variants.items():
                for i,row in enumerate(rows,1):
                    options = row.get("candidates") or [dict(diameter_mm=72 if study=="FE72" else None,
                                                               frequency_hz=row.get("frequency_hz"), prediction=row["prediction"])]
                    for opt in options:
                        prediction = opt["prediction"]
                        ref = row["reference"]
                        writer.writerow(dict(study=study,variant=variant,marker=i,original_x=row["original_x"],x=row["x"],
                                             diameter_mm=opt["diameter_mm"],frequency_hz=opt["frequency_hz"],
                                             reference=ref,prediction=prediction,tolerance=row.get("tolerance",.15),
                                             signed_relative_error_pct=None if prediction is None else 100*(prediction/ref-1),
                                             marker_status=row["status"]))
    save_graphs(args.out,frequency,fe,exp,caches,traces)
    print(json.dumps({k:v for k,v in summary.items() if k!="interpolation"},indent=2))


if __name__ == "__main__":
    main()
