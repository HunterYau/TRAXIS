"""Frequency-only reconstruction and read-only replay of archived Diligent results.

Default inputs are the compact archive and previous audit committed with this study.
Use --thesis and --stage1 together to rebuild the compact archive from local originals.
No solver or simulation driver is invoked. All frequencies inside this script are in Hz.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pdfplumber
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import find_peaks
from scipy.special import hankel2, h2vp

from examples.audit_diligent_fig511 import (
    BASE, DEST, DIAMETERS, DIGITIZED, MAT, ScatteringCache, diameter_ratio,
    frequency_for, independent_k, metrics, plt, reconstructed_x, verdict,
)
from examples.validation_literature_diligent import burst, burst_response, s0_channel, spectral
from traxis.dispersion import mode_velocity

ARCHIVE = BASE / "diligent-frequency-grid"
PREVIOUS = DEST / "audit.json"
REFINED = BASE / "diligent-d72-refinement" / "refinement.json"
CENTER = 150_000.
PERIOD = 1 / CENTER
THICKNESS = .005
SOURCE, RECEIVER, RADIUS = 1.020, .425, .036
BACKBONE = np.arange(100, 201, 10) * 1000


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_csv(dest, rows):
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rms(x):
    return np.mean(np.square(x)) ** .5


def path_centres(segments):
    # Each PDF thick line is a six-corner polygon. Recover segment endpoints
    # from the bounds of the three vertices of each cap, ignoring vertical position.
    segments_x = []
    for shape in segments:
        edges = np.array([op[1][0] for op in shape["path"][:6]]).reshape(2, 3)
        ends = (edges.min(axis=1) + edges.max(axis=1)) / 2
        segments_x.append(ends)
    ends = np.asarray(segments_x)
    assert np.all(ends[:, 1] > ends[:, 0])
    assert np.max(np.abs(ends[:-1, 1] - ends[1:, 0])) < .15
    return np.r_[ends[0, 0], (ends[:-1, 1] + ends[1:, 0]) / 2, ends[-1, 1]]


def digitize_horizontal(thesis):
    # The path offsets are specific to the hashed Imperial PDF. Page 97
    # has two independent eight-diameter plots with explicitly listed frequencies.
    out = {}
    with pdfplumber.open(thesis, pages=[97, 118]) as pdf:
        older, target = pdf.pages
        for tag, page, start, left, right, lengths in (
            ("fig49a", older, 554, 140.497, 311.821, [5]*8),
            ("fig49b", older, 656, 344.465, 515.282, [5]*8),
            ("fig511", target, 0, 232.716, 425.089, [12, 12, 13, 14, 14, 15, 13]),
        ):
            offset = start
            for index, size in enumerate(lengths):
                paths = page.curves[offset:offset+size-1]
                assert all(len(c["path"]) == 7 for c in paths)
                out[f"{tag}_{index}"] = (path_centres(paths) - left)/(right - left)
                offset += size - 1
        # Six circles per PDF drawing group. The diameter labels for these
        # groups are a hypothesis, unlike the shape-coded FE series.
        for group, start in enumerate((190, 202, 214)):
            circles = target.curves[start:start+12:2]
            assert all(sum(op[0] == "c" for op in c["path"]) == 4 for c in circles)
            x = np.array([(c["x0"] + c["x1"])/2 for c in circles])
            out[f"emat_{group}"] = (x-232.716)/(425.089-232.716)
    return out


def extract_inputs(thesis, raw, prior, dest):
    assert sha(thesis) == prior["thesis_sha256"]
    subset = digitize_horizontal(thesis)
    table = ScatteringCache(72, THICKNESS)
    subset.update(freq=table.freqs, orders=table.orders, coeff=table.t["T1"])
    files = [table.folder/"state.json"] + [table.folder/f"n{n}.npz" for n in table.orders]
    for name in ("FE-D72", "FE-H"):
        metadata, record = raw/f"{name}.json", raw/f"{name}.npz"
        files.extend([metadata, record])
        spec = json.loads(metadata.read_text())
        offsets = np.array([point[0]-spec["spec"]["xs"] for point in spec["info"]["probes_xyz"][::2]])
        idx = int(np.argmin(abs(offsets-(SOURCE-RECEIVER))))
        with np.load(record) as data:
            subset[name] = s0_channel(data["disp"], idx)
            subset[name+"_dt"] = data["dt"]
            subset[name+"_distance"] = offsets[idx]
    subset["source_files"] = json.dumps({f.name: sha(f) for f in files}, sort_keys=True)
    subset["thesis_hash"] = prior["thesis_sha256"]
    np.savez_compressed(dest, **subset)


def position_checks(data):
    rows = []
    for label, thickness in (("fig49a", .0075), ("fig49b", .005)):
        for i, d in enumerate((60, 72, 84, 96, 114, 120, 132, 144)):
            for f, x in zip(range(90_000, 110_001, 5000), 3*data[f"{label}_{i}"]):
                inferred = brentq(lambda v: diameter_ratio(v, d, thickness)-x, 50_000, 130_000)
                rows.append(dict(figure=label, diameter_mm=d, thickness_mm=thickness*1000,
                                 stated_hz=f, plotted_x=x, inverted_hz=inferred,
                                 offset_pct=100*(inferred/f-1), implied_phase_m_s=f*d/1000/x))
    return rows


def reconstruct_grid(data, markers):
    # Find positions shared across all diameters without using reflection heights.
    # Test 10 versus 11 samples spanning the same endpoints in normalized coordinates.
    coordinates = [data[f"fig511_{i}"] for i in range(len(DIAMETERS))]
    normalized = [(x-x[0])/(x[-1]-x[0]) for x in coordinates]
    shared = {}
    for n in range(8, 15):
        distances = np.array([abs(x[:, None]-np.linspace(0, 1, n)).min(axis=0) for x in normalized])
        shared[n] = dict(rms_span=rms(distances), worst_span=distances.max())
    n_common = min(shared, key=lambda n: shared[n]["rms_span"])
    assert n_common == 11
    selection = [np.argmin(abs(x[:, None]-np.linspace(0, 1, n_common)), axis=0) for x in normalized]
    # Estimate the zero-diameter intercept for each shared position across holes.
    diam = np.array(DIAMETERS)
    common = np.stack([u[ix] for u, ix in zip(coordinates, selection)])
    slopes, intercepts = np.polyfit(diam, common, 1)
    zero = intercepts.mean()
    left = -3*zero/(1-zero)
    # Within each adjacent pair, inspect extra vertices for an integral subdivision.
    positions = [np.interp(x, x[ix], np.arange(n_common)) for x, ix in zip(coordinates, selection)]
    extra = np.concatenate([np.delete(pos, ix) for pos, ix in zip(positions, selection)])
    subdivisions = {}
    for divisor in range(1, 11):
        residual = extra - np.rint(divisor*extra)/divisor
        subdivisions[divisor] = dict(rms_interval=rms(residual), max_interval=max(abs(residual)))
    # Coarsest subdivision explaining every extra vertex within 3% of a 10 kHz interval.
    sub = min(n for n, stats in subdivisions.items() if stats["max_interval"] <= .03)
    assert sub == 5
    traces = []
    for d, x, pos in zip(DIAMETERS, coordinates, positions):
        visible = next(v for k, v in markers.items() if k.startswith(f"FE_{d}mm"))
        visible_x = np.asarray(visible)[:, 0]
        matches = np.argmin(abs(visible_x[:, None]-3*x), axis=1)
        assert len(set(matches)) == len(matches) and max(abs(3*x[matches]-visible_x)) < .004
        for i, (u, val) in enumerate(zip(x, pos)):
            bin_number = int(50+np.rint(sub*val))
            ratio = reconstructed_x(3*u)
            marker = float(visible_x[np.where(matches == i)[0][0]]) if i in matches else None
            traces.append(dict(diameter_mm=d, vertex=i+1, frame_fraction=u,
                               printed_marker_x=marker, inferred_x=ratio,
                               direct_hz=frequency_for(ratio, d, THICKNESS),
                               marker_hz=frequency_for(reconstructed_x(marker), d, THICKNESS)
                               if marker is not None else None,
                               inferred_bin=bin_number, nominal_hz=2000*bin_number,
                               shared=bin_number % sub == 0,
                               local_interval_index=val, fractional_residual=val-(bin_number-50)/sub))
    # Test the shape of the grid on unseen diameters under the inherited wavelength convention.
    n = np.array([r["inferred_bin"] for r in traces])
    f = np.array([r["direct_hz"] for r in traces])
    holes = np.array([r["diameter_mm"] for r in traces])
    step = (n@f)/(n@n)
    affine = np.polyfit(n, f, 1)
    errors = []
    for d in DIAMETERS:
        train = holes != d
        b = n[train]@f[train]/(n[train]@n[train])
        line = np.polyfit(n[train], f[train], 1)
        intercept = np.polyfit(diam[diam != d], common[diam != d], 1)[1].mean()
        errors.append(dict(excluded_mm=d, bin_hz=b, axis_start=-3*intercept/(1-intercept),
            step_rmse_hz=rms(f[~train]-n[~train]*b),
            affine_rmse_hz=rms(f[~train]-np.polyval(line,n[~train]))))
    marker_only = [r for r in traces if r["marker_hz"] is not None]
    marker_n = np.array([r["inferred_bin"] for r in marker_only])
    marker_f = np.array([r["marker_hz"] for r in marker_only])
    assert np.array_equal(np.rint(marker_f/step), marker_n)
    info = dict(common_count=shared, subdivisions=subdivisions, shared_samples=n_common,
                axis_start_if_right_3=left, intercept_by_position=intercepts.tolist(),
                common_slope_per_mm=slopes.tolist(), step_hz=step, effective_duration_us=1e6/step,
                marker_step_hz=marker_n@marker_f/(marker_n@marker_n),
                step_rms_hz=rms(f-n*step), nominal_rms_hz=rms(f-n*2000),
                affine_hz=affine.tolist(), affine_rms_hz=rms(f-np.polyval(affine,n)),
                leave_one_diameter_out=errors)
    return traces, info


def calibration(traces, checks):
    # Figure 4.9 gives explicit frequency labels, transferable by f*thickness.
    # Compare backbone bands only inside its coverage, with no extrapolation.
    points = {}
    for row in checks:
        equiv_nominal = row["stated_hz"] * row["thickness_mm"]/5
        equiv_read = row["inverted_hz"] * row["thickness_mm"]/5
        points.setdefault(equiv_nominal, []).append(equiv_read)
    label = np.array(sorted(points))
    read = np.array([np.mean(points[k]) for k in label])
    rows = []
    for f in BACKBONE:
        direct = np.array([r["direct_hz"] for r in traces if r["nominal_hz"] == f])
        calibrated = np.interp(direct.mean(), read, label) if read.min() <= direct.mean() <= read.max() else None
        rows.append(dict(nominal_hz=f, mean_direct_hz=direct.mean(), std_hz=direct.std(),
                         fig49_label_hz=calibrated,
                         fig49_minus_nominal_hz=calibrated-f if calibrated is not None else None))
    return rows


def grid_candidates(traces, info):
    selected = [r for r in traces if r["diameter_mm"] == 72]
    n = np.array([r["inferred_bin"] for r in selected])
    f = n * 2000.
    fixed = np.array([r["marker_hz"] for r in selected])
    # These labels are specified before any coefficient or benchmark magnitude is read.
    grids = {
        "printed": np.array([frequency_for(r["printed_marker_x"], 72, THICKNESS) for r in selected]),
        "inferred": fixed,
        "trace": np.array([r["direct_hz"] for r in selected]),
        "nominal": f,
        "bin_fit": n*info["step_hz"],
        "affine": np.polyval(info["affine_hz"], n),
    }
    # The example plot lasts 450 us. 512 us is one example of padding,
    # independent of signal amplitude. The uppermost bin may exceed cache support.
    for us in (450, 512):
        step = 1e6/us
        # Exact integer rounding of nominal Hz × duration in microseconds.
        bins = n*2000*us
        grids[f"nearest_{us}us"] = ((bins+500_000)//1_000_000)*step
        if us == 450:
            grids["lower_tie_450us"] = ((bins+499_999)//1_000_000)*step
    return grids


def clock_candidates(traces, nominal):
    """Sensitivity to the FE step rule, independent of the scattering data.

    Diligent & Lowe (2005), eq. 2, section II.B. An assumed bulk longitudinal
    speed sets the example step. Neither the output stride nor FFT length is known.
    """
    c_long = MAT.bulk_speeds_m_s[0]
    step = 0.8 * 0.0015 / c_long
    phase = []
    for f in BACKBONE:
        points = [r for r in traces if r["nominal_hz"] == f]
        speeds = np.array([f*r["diameter_mm"]*.001/r["inferred_x"] for r in points])
        exact = 2*np.pi*f/independent_k(float(f), THICKNESS)
        phase.append(dict(nominal_hz=f, diameter_count=len(points),
                          mean_implied_m_s=speeds.mean(), std_m_s=speeds.std(),
                          stated_material_m_s=exact, offset_pct=100*(speeds.mean()/exact-1)))
    choices = {}
    for size in (2048, 4096, 8192, 16384):
        # No amplitude fitting, decimation, or adjustment of the calculated step.
        spacing = 1/(step*size)
        bin_ids = np.rint(nominal/spacing).astype(int)
        choices[size] = dict(step_s=step, duration_us=1e6*step*size,
                             spacing_hz=spacing, fits_450us=step*size >= 450e-6,
                             distinct_D72=len(set(bin_ids)), bins=bin_ids)
    return phase, choices


def clock_scores(table, choices, nominal, reference):
    """Report every candidate. Never extrapolate the top bin beyond the cache."""
    rows = []
    for size, info in choices.items():
        items = {key:value for key,value in info.items() if key != "bins"}
        for j, (n, f0, old) in enumerate(zip(info["bins"], nominal, reference, strict=True)):
            f = n*info["spacing_hz"]
            covered = table.f.min() <= f <= table.f.max()
            val = table.ratio(f)[0] if covered else None
            ref, tol = old["reference"], old["tolerance"]
            rows.append(dict(fft_size=size, **items, point=j+1, nominal_hz=f0, bin_index=n,
                             frequency_hz=f, prediction=val, reference=ref, tolerance=tol,
                             signed_error_pct=100*(val/ref-1) if covered else None,
                             status=verdict(val, ref, tol, .0034/tol)))
    return rows


class Transfer:
    """Archived S0 coefficients with the original pointwise complex interpolation."""
    def __init__(self, data):
        order = np.argsort(data["freq"])
        self.f = data["freq"][order]
        self.t = data["coeff"][:, order]
        self.n = data["orders"][:, None]
        assert np.array_equal(self.n[:, 0], np.arange(18))
        assert np.all(np.diff(self.f) > 0)
        self.real = PchipInterpolator(self.f, self.t.real, axis=1)
        self.imag = PchipInterpolator(self.f, self.t.imag, axis=1)

    def fields(self, f, cubic=False, source=SOURCE, receiver=RECEIVER):
        f = np.atleast_1d(f)
        if f.min() < self.f[0] or f.max() > self.f[-1]:
            raise ValueError("Outside archived coefficient support")
        k = np.array([independent_k(float(x), THICKNESS) for x in f])
        if cubic:
            weights = self.real(f) + 1j*self.imag(f)
        else:
            weights = np.stack([np.interp(f, self.f, row) for row in self.t])
        # Mirror the original archive's millihertz key resolution, including
        # rounded entries from the printed-axis audit. Evaluate propagation at f.
        index = np.searchsorted(self.f, f)
        left = np.maximum(index-1, 0)
        nearest = np.where(abs(self.f[left]-f) < abs(self.f[index]-f), left, index)
        exact = abs(self.f[nearest]-f) <= .001
        weights[:, exact] = self.t[:, nearest[exact]]
        inc = hankel2(1, k*(source-receiver))
        terms = (np.where(self.n == 0, 1, 2)*weights*hankel2(self.n, k*(source+RADIUS))
                 * h2vp(self.n, k*(receiver+RADIUS)))
        return k, inc, terms

    def ratio(self, f, cubic=False):
        _, inc, terms = self.fields(f, cubic)
        return np.abs(terms.sum(axis=0)/inc)


def comparisons(table, grids, reference):
    summary, rows = {}, []
    for name, frequencies in grids.items():
        trial = []
        for i, (entry, f) in enumerate(zip(reference, frequencies)):
            ref = entry["reference"]
            tol = entry["tolerance"]
            inside = table.f[0] <= f <= table.f[-1]
            value = table.ratio(f)[0] if inside else None
            cubic = table.ratio(f, cubic=True)[0] if inside else None
            floor = .0034/tol
            status = verdict(value, ref, tol, floor)
            row = dict(grid=name, point=i+1, frequency_hz=f, reference=ref, tolerance=tol,
                       prediction=value, signed_error_pct=100*(value/ref-1) if inside else None,
                       pchip_prediction=cubic, status=status,
                       exact_cache_bin=bool(np.min(abs(table.f-f)) <= .001))
            if name == "inferred":
                assert abs(value-entry["prediction"]) < 1e-11 and status == entry["status"]
            trial.append(row)
        rows.extend(trial)
        summary[name] = metrics(trial)
        summary[name]["pchip"] = metrics([
            dict(r, prediction=r["pchip_prediction"],
                 status=verdict(r["pchip_prediction"], r["reference"], r["tolerance"], .0034/r["tolerance"]))
            for r in trial])
        if name in ("nominal", "inferred"):
            core = [r for r, f in zip(trial, grids["nominal"]) if f in BACKBONE]
            summary[name]["common_eleven"] = metrics(core)
            summary[name]["first_ten"] = metrics(core[:-1])
            summary[name]["last_ten"] = metrics(core[1:])
    return rows, summary


def extrema_and_bounds(table, grids, reference):
    f = np.arange(95_000., 200_001., 25.)
    fine = table.ratio(f)
    extrema = []
    for scheme in ("linear", "pchip"):
        cubic = scheme == "pchip"
        values = table.ratio(f, cubic)
        for sign, kind in ((1, "peak"), (-1, "minimum")):
            for j in find_peaks(sign*values, prominence=.002)[0]:
                best = minimize_scalar(lambda q: -sign*table.ratio(q, cubic)[0],
                                       bounds=(f[j-1], f[j+1]), method="bounded")
                extrema.append(dict(method=scheme, kind=kind, frequency_hz=best.x,
                                    ratio=-sign*best.fun))
    observed = np.array([r["reference"] for r in reference])
    for sign, kind in ((1, "peak"), (-1, "minimum")):
        for j in find_peaks(sign*observed)[0]:
            extrema.append(dict(method="published_sample", kind=kind, point=int(j+1),
                                frequency_hz=grids["nominal"][j], ratio=observed[j],
                                nominal_neighbours_hz=grids["nominal"][[j-1,j+1]].tolist(),
                                inferred_hz=grids["inferred"][j],
                                status=reference[j]["status"]))
    bounds = []
    for j, r in enumerate(reference):
        # Include all intermediate placements, not just the candidate endpoints.
        candidates = [g[j] for name, g in grids.items() if name != "printed"]
        lo, hi = max(min(candidates), table.f[0]), min(max(candidates), table.f[-1])
        scan = np.linspace(lo, hi, 301)
        ratios = table.ratio(scan)
        tol, ref = r["tolerance"], r["reference"]
        below = ref < .0034/tol
        states = set(verdict(a,ref,tol,.0034/tol) for a in ratios)
        bounds.append(dict(point=j+1, lo_hz=lo, hi_hz=hi, min_R=min(ratios), max_R=max(ratios),
                           accept_low=ref*(1-tol) if not below else None,
                           accept_high=ref*(1+tol) if not below else None, sampled_verdicts=sorted(states)))
    return extrema, bounds, f, fine


def windows(t, distance, path, *, period=PERIOD):
    """Windows specified by propagation distance and duration, independent of R."""
    cg = mode_velocity(CENTER, THICKNESS, "S0", MAT).group_m_s
    ti, tn = distance/cg, path/cg
    tf = tn + (2+(np.pi-2)/2)*2*RADIUS/cg
    # Use a common start reference with independently isolated packets.
    gates = {}
    for label, shift in (("short", -1), ("standard", 0), ("long", 1)):
        gates[label] = (ti-period, ti+6*period, tn-period, tf+(6+shift)*period)
    # Guard intervals at both ends of each isolated packet.
    gates["wide"] = (ti-4*period, ti+9*period, tn-4*period, tf+9*period)
    gates["extended"] = (ti-7*period, ti+12*period, tn-7*period, tf+12*period)
    gates["taper"] = gates["wide"]
    for start, end, start_r, end_r in gates.values():
        assert t[0] <= start < end < start_r < end_r <= t[-1]
    return gates


def mask(t, a, b, smooth):
    if not smooth:
        return (a <= t) & (t <= b)
    # Taper the extra padding only, leaving the standard window at unit gain.
    pos = np.clip(np.minimum(t-a, b-t)/(3*PERIOD), 0, 1)
    return np.sin(pos*np.pi/2)**2


def window_results(signals, freq):
    vals = {}
    for kind, (t, incident, reflected, distance, path) in signals.items():
        gates = windows(t, distance, path)
        for label, (a, b, c, d) in gates.items():
            iv = incident * mask(t, a, b, label == "taper")
            rv = reflected * mask(t, c, d, label == "taper")
            spec_i = np.array([spectral(t, iv, f) for f in freq])
            spec_r = np.array([spectral(t, rv, f) for f in freq])
            # Same transform, same dt. Normalizing each window by its own
            # number of samples would spuriously change the ratio.
            vals[kind, label] = dict(R=abs(spec_r/spec_i),
                                     separate_length_factor=np.count_nonzero(mask(t,a,b,False)) /
                                     np.count_nonzero(mask(t,c,d,False)),
                                     incident_fraction=abs(spec_i/spectral(t, iv, CENTER)),
                                     gates_us=[1e6*x for x in (a,b,c,d)])
    return vals


def band_limited(table, duration_us=2000, rate=2_000_000, edge_taper=False, cubic=False):
    # 150 kHz radial displacement at the 60 mm source radius. This outgoing
    # S0 model uses only archived support and the fixed nominal source/receiver legs.
    size = int(round(duration_us*1e-6*rate))
    t = np.arange(size)/rate
    f = np.arange(size//2+1)*(rate/size)
    ok = (f >= table.f.min()) & (f <= table.f.max())
    drive = np.fft.rfft(burst(t, CENTER))
    src = drive[ok]
    if edge_taper:
        edge = np.minimum(f[ok]-table.f.min(),table.f.max()-f[ok])
        src = src*np.sin(np.pi/2*np.clip(edge/5000, 0, 1))**2
    k, inc, terms = table.fields(f[ok], cubic)
    scale = src/hankel2(1, .060*k)
    incident = np.zeros_like(drive)
    reflected = np.zeros_like(drive)
    incident[ok] = scale * inc
    reflected[ok] = scale * terms.sum(axis=0)
    # The receiver is 595 mm from source center, 535 mm from source rim.
    signals = (t, np.fft.irfft(incident, n=size), np.fft.irfft(reflected, n=size),
               SOURCE-RECEIVER-.060, SOURCE+RECEIVER-.060)
    loss = np.sum(abs(drive[~ok])**2)/np.sum(abs(drive)**2)
    # Check full-record recovery wherever the incident spectrum is nonzero.
    query = np.r_[BACKBONE,102000.,196000.]
    if edge_taper:
        query = query[query < table.f.max()]
    idx = np.rint(query*size/rate).astype(int)
    np.testing.assert_allclose(f[idx],query,atol=1e-7)
    rebuilt = abs(np.fft.rfft(signals[2])[idx]/np.fft.rfft(signals[1])[idx])
    expected = table.ratio(query, cubic)
    mismatch = np.max(abs(rebuilt-expected))
    assert mismatch < 1e-12
    return signals, loss, mismatch


def fixed_burst(data, table, grids, reference):
    # The two original impulse archives have different sample spacings and probe offsets.
    # Use the true saved defect probe coordinate for the reflection gate on both records.
    signals = {}
    echo_path = 2*SOURCE-float(data["FE-D72_distance"])
    for key, label in (("FE-D72", "cartesian"), ("FE-H", "healthy")):
        t, y = burst_response(data[key], float(data[key+"_dt"]), CENTER)
        signals[label] = (t, y, y, float(data[key+"_distance"]), echo_path)
    signals["circular"], outside, mismatch = band_limited(table)
    for name, opts in (("longer_record", dict(duration_us=4000)),
                       ("faster_sampling", dict(rate=4_000_000)),
                       ("edge_taper", dict(edge_taper=True)),
                       ("cubic", dict(cubic=True))):
        signals[name] = band_limited(table, **opts)[0]
    # Check against the earlier moving-carrier analysis before holding fc fixed.
    moving = []
    t, y, _, distance, path = signals["cartesian"]
    for f in grids["inferred"]:
        t, u = burst_response(data["FE-D72"], float(data["FE-D72_dt"]), f)
        speed = mode_velocity(f, THICKNESS, "S0", MAT).group_m_s
        ti, tn = distance/speed, path/speed
        tf = tn + (2+(np.pi-2)/2)*2*RADIUS/speed
        moving.append(abs(spectral(t, u*mask(t, tn-1/f, tf+6/f, False), f) /
                          spectral(t, u*mask(t, ti-1/f, ti+6/f, False), f)))
    output = []
    stats = dict(outside_drive_energy_fraction=outside, fft_ratio_max_error=mismatch,
                 archived_moving_carrier=moving, screens={})
    for grid in ("inferred","nominal"):
        freq = grids[grid]
        vals = window_results(signals, freq)
        exact = table.ratio(freq)
        for (name, gate), result in vals.items():
            for i, (f, r, frac, target) in enumerate(zip(freq,result["R"],result["incident_fraction"],reference)):
                output.append(dict(grid=grid, point=i+1, frequency_hz=f, source=name, gate=gate,
                                   gated_ratio=r, incident_relative_to_150=frac,
                                   circular_ungated=exact[i], reference=target["reference"],
                                   signed_difference_pct=100*(r/target["reference"]-1)
                                   if name != "healthy" else None))
            if grid == "nominal" and name in ("cartesian", "circular", "healthy"):
                stats.setdefault("gates_us",{}).setdefault(name,{})[gate] = result["gates_us"]
        stats["screens"][grid] = {}
        for gate in ("short","standard","long","wide","extended","taper"):
            base = vals["circular",gate]["R"]
            checks = {k:float(np.max(abs(vals[k,gate]["R"]-base)))
                      for k in ("edge_taper","longer_record","faster_sampling","cubic")}
            checks["max_gate_change"] = float(max(abs(base-exact)))
            stats["screens"][grid][gate] = checks
    return output, stats, signals


def signal_checks(signals, grids, reference, stats):
    """Probe cancellation in the same received packet and vary only FFT padding."""
    t, incident, reflected, distance, path = signals["circular"]
    dt = t[1]-t[0]
    a, b, c, d = windows(t, distance, path)["wide"]
    iv = incident*mask(t, a, b, False)
    rv = reflected*mask(t, c, d, False)
    # Partition at the midpoint of the two geometric burst centers.
    # This is a division in time, not a modal decomposition.
    cg = mode_velocity(CENTER, THICKNESS, "S0", MAT).group_m_s
    floor_cg = mode_velocity(CENTER, THICKNESS/2, "S0", MAT).group_m_s
    split = path/cg + 2.5*PERIOD + 2*RADIUS/floor_cg
    pieces = []
    for f in np.unique(np.r_[grids["nominal"],grids["inferred"][10],189_100]):
        den = spectral(t, iv, f)
        full = spectral(t, rv, f)/den
        for offset in (-.5, 0, .5):
            early = t < split + offset*PERIOD
            left = spectral(t, rv*early, f)/den
            right = spectral(t, rv*~early, f)/den
            assert abs(left+right-full) < 1e-12
            pieces.append(dict(frequency_hz=f,split_us=1e6*(split+offset*PERIOD),
                               offset_cycles=offset,early=abs(left),late=abs(right),
                               angle_deg=abs(np.angle(right*left.conjugate(),deg=True)),
                               coherent=abs(full),fraction_remaining=abs(full)/(abs(left)+abs(right))))
    trials = {}
    for us in (450, 500, 512):
        count = round(us*1e-6/dt)
        assert d < count*dt
        chosen = ((np.rint(grids["nominal"]).astype(int)*us+500_000)//1_000_000)
        fi = np.fft.rfft(iv, n=count)[chosen]
        fr = np.fft.rfft(rv, n=count)[chosen]
        freq = chosen/(count*dt)
        ratio = abs(fr/fi)
        projected = [abs(spectral(t,rv,f)/spectral(t,iv,f)) for f in freq]
        np.testing.assert_allclose(ratio, projected, rtol=1e-11, atol=1e-13)
        trials[us] = dict(frequencies_hz=freq.tolist(), R=ratio.tolist(),
                          fft_vs_direct_max=float(max(abs(ratio-projected))))
    stats["wide_fft_padding"] = trials
    stats["split_roundtrip_us"] = 1e6*4*RADIUS/floor_cg
    stats["window_scores"] = {}
    for name in ("inferred","nominal"):
        vals = window_results({"circular": signals["circular"]},grids[name])
        for (_, gate), result in vals.items():
            rows = [dict(prediction=r,reference=b["reference"],
                         status=verdict(r,b["reference"],b["tolerance"],.0034/b["tolerance"]))
                    for r,b in zip(result["R"],reference)]
            stats["window_scores"][name+"_"+gate] = metrics(rows)
    return pieces


def processing_sensitivity(table, grids, reference, signals):
    rows = []
    for grid in ("nominal", "inferred"):
        f = grids[grid]
        vals = window_results({"circular": signals["circular"]}, f)["circular", "standard"]
        variants = {"standard_gate": vals["R"],
                    "wrong_carrier_denominator": vals["R"]*vals["incident_fraction"],
                    "wrong_individual_length_scaling": vals["R"]*vals["separate_length_factor"]}
        for source, receiver in ((1.020,.425),(.960,.425),(.900,.425),(1.020,.426)):
            _, inc, terms = table.fields(f, source=source, receiver=receiver)
            variants[f"ungated_{source*1000:.0f}_{receiver*1000:.0f}mm"] = abs(terms.sum(axis=0)/inc)
        for name, ratios in variants.items():
            error = [r-b["reference"] for r,b in zip(ratios,reference) if b["status"] in ("PASS","FAIL")]
            rows.append(dict(grid=grid, treatment=name, point_11_R=ratios[10],
                             rmse_on_judged=rms(error), gate_length_factor=vals["separate_length_factor"],
                             **{f"R_{j+1}":v for j,v in enumerate(ratios)}))
    return rows


def grid_check_experiment(data):
    # Independent horizontal corroboration only. All six symbols in each group
    # are open circles, with no diameter labels. Keep experimental verdicts intact.
    result = []
    for group,d in enumerate((30,40,50)):
        for i,u in enumerate(data[f"emat_{group}"]):
            x = .5+2.5*u
            f = frequency_for(x,d,.003)
            result.append(dict(pdf_group=group+1, assumed_diameter_mm=d, symbol=i+1,
                               frame_fraction=u, inferred_x=x, inverted_hz=f))
    return result


def chart_grid(out, traces, calibration_rows, checks):
    fig, (ax, lower) = plt.subplots(2, 1, figsize=(10,7), layout="constrained")
    for f in BACKBONE:
        ax.axvline(f/1e3, color="#ccd5df", zorder=0, lw=1)
    for core, color, label in ((True,"#076465","Shared position"),(False,"#bb5420","Additional position")):
        group = [r for r in traces if r["shared"] == core]
        ax.scatter([r["nominal_hz"]/1e3 for r in group], [DIAMETERS.index(r["diameter_mm"]) for r in group],
                   c=color, marker="o" if core else "D", s=38, label=label)
    hidden = [r for r in traces if r["printed_marker_x"] is None]
    ax.scatter([r["nominal_hz"]/1e3 for r in hidden],[DIAMETERS.index(r["diameter_mm"]) for r in hidden],
               s=110, facecolors="none", edgecolors="#252839",label="Trace vertex only")
    ax.set(yticks=range(7),yticklabels=DIAMETERS,ylabel="Hole diameter (mm)",
           xticks=BACKBONE/1e3, ylim=(-.45,7.65), xlabel="Proposed frequency label (kHz)",
           title="Figure 5.11   |   77 shared positions and 16 additional positions across seven curves")
    ax.legend(ncol=3, frameon=False, loc="upper left",fontsize=9)
    for label, color in (("fig49a","#c16235"), ("fig49b","#513b81")):
        pts = [r for r in checks if r["figure"] == label]
        lower.scatter([r["stated_hz"]*r["thickness_mm"]/5000 for r in pts],
                      [r["offset_pct"] for r in pts], color=color, alpha=.6, s=20,
                      label="Fig. 4.9"+label[-1]+"   stated labels")
    lower.errorbar([r["nominal_hz"]/1e3 for r in calibration_rows],
                   [100*(r["mean_direct_hz"]/r["nominal_hz"]-1) for r in calibration_rows],
                   yerr=[100*r["std_hz"]/r["nominal_hz"] for r in calibration_rows],
                   color="#076465", marker="o", capsize=4, label="Fig. 5.11   proposed labels ±1 SD across diameters")
    lower.set(ylabel="Inversion offset (%)",xlabel="Frequency label scaled to 5 mm by f × thickness (kHz)",
              title="How far the S0 wavelength inversion falls below the labels")
    lower.grid(alpha=.2)
    lower.legend(frameon=False,fontsize=8,loc="best")
    fig.savefig(out/"position-evidence.png",dpi=180)
    plt.close(fig)


def check_supplemental_points(traces, prior, table):
    # Assess the heights only AFTER completing every horizontal assignment.
    extras = []
    for d in DIAMETERS:
        series = [r for r in traces if r["diameter_mm"] == d]
        old_path = np.asarray(prior["digitization"]["traces"][str(d)])
        x = np.array([3*r["frame_fraction"] for r in series])
        assert len(x) == len(old_path) and max(abs(x-old_path[:,0])) < .004
        for j, row in enumerate(series):
            if row["shared"]:
                continue
            a,y,b = old_path[j-1:j+2,1]
            kind = "peak" if y > max(a,b) else "minimum" if y < min(a,b) else "between"
            extras.append(dict(diameter_mm=d, frequency_label_hz=row["nominal_hz"], kind=kind,
                               separately_digitized=row["marker_hz"] is not None,
                               left_R=a, vertex_R=y, right_R=b,
                               smaller_difference=min(abs(y-a),abs(y-b))))
    f = np.arange(100_000, 200_001, 2000)
    ratio = table.ratio(f)
    sampled = []
    for sign, kind in ((1, "peak"), (-1, "minimum")):
        for i in find_peaks(sign*ratio)[0]:
            sampled.append(dict(kind=kind, frequency_hz=int(f[i]), ratio=ratio[i]))
    return extras, sampled


def chart_windows(out, signals, samples, pieces, reference):
    fig, axes = plt.subplots(3, 1, figsize=(10,9), layout="constrained")
    t, iv, rv, distance, path = signals["circular"]
    split = next(r["split_us"] for r in pieces if r["offset_cycles"] == 0)
    wide = windows(t, distance, path)["wide"]
    a, b = wide[2]*1e6, wide[3]*1e6
    x = t*1e6
    y = rv/max(abs(iv))
    axes[0].plot(x, y, color="#798793", lw=.8)
    for cond,col,label in ((x<split, "#076465", "Early"),(x>=split,"#8d519e","Late")):
        use = cond & (a<=x) & (x<=b)
        axes[0].plot(x[use],y[use],color=col,label=label,lw=1.6)
    axes[0].axvline(split, color="0.4", ls=":")
    axes[0].set(xlim=(a-5,b+5),ylabel="Displacement / peak incident",
                title="Reflected S0 from the archived circular transfer   |   150 kHz Hann burst, 20–200 kHz support",
                xlabel="Time since burst start (µs)")
    axes[0].legend(frameon=False)
    # Fourier interpolation of the same fixed window, including all unplotted bins.
    nfft = 40000
    bins = np.fft.rfftfreq(nfft,t[1]-t[0])
    use = (bins >= 100000) & (bins <= 200000)
    den = np.fft.rfft(iv*mask(t,*wide[:2],False),nfft)[use]
    reflected = rv*mask(t,*wide[2:],False)
    for part,col,label in ((reflected*(x<split),"#076465","Early magnitude"),
                           (reflected*(x>=split),"#8d519e","Late magnitude"),
                           (reflected,"#253342","Magnitude after summation")):
        axes[1].plot(bins[use]/1e3,abs(np.fft.rfft(part,nfft)[use]/den),color=col,label=label)
    axes[1].set(ylabel="Reflection ratio",xlabel="Frequency (kHz)",ylim=(0,.15),
                title="Early and late portions of the same wide window")
    axes[1].legend(frameon=False, ncol=3, loc="upper left",fontsize=9)
    for i, (name, col, label) in enumerate((("circular","#076465","Circular"),("cartesian","#8d519e","Old Cartesian"),
                                          ("healthy","#8e8e8e","Healthy background"))):
        chosen = [r for r in samples if r["source"]==name and r["point"]==11]
        for j,grid in enumerate(("inferred","nominal")):
            ys = [r["gated_ratio"] for r in chosen if r["grid"]==grid]
            pos = j+(i-1)*.14
            axes[2].vlines(pos,min(ys),max(ys),color=col,lw=2)
            axes[2].scatter([pos]*len(ys),ys,facecolors="white",edgecolors=col,s=27,
                            label=label if j==0 else None,zorder=3)
    axes[2].axhline(reference[10]["reference"],color="#bd5329",ls="--",label="Published point")
    axes[2].set(xlim=(-.43,1.43),xticks=[0,1],xticklabels=["187.86 kHz","190 kHz"],
                ylabel="Gated amplitude ratio",ylim=(0,.106),title="Six gate choices at two candidate frequencies")
    axes[2].legend(frameon=False,ncol=4,loc="upper center",fontsize=9)
    for ax in axes:
        ax.grid(axis="y",alpha=.2)
    fig.savefig(out/"window-sensitivity.png",dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("outputs/diligent-frequency-grid-replay"))
    parser.add_argument("--thesis",type=Path)
    parser.add_argument("--stage1",type=Path)
    args = parser.parse_args()
    if bool(args.thesis) != bool(args.stage1):
        parser.error("Supply both the thesis and original Stage 1 archive, or use the bundled extract.")
    args.out.mkdir(exist_ok=True,parents=True)
    inputs = ARCHIVE/"inputs.npz"
    prior = json.loads(PREVIOUS.read_text())
    if args.thesis:
        inputs = args.out/"inputs.npz"
        extract_inputs(args.thesis,args.stage1,prior,inputs)
    with np.load(inputs,allow_pickle=False) as src:
        data = dict(src)
    assert str(data["thesis_hash"]) == prior["thesis_sha256"]
    markers = json.loads(DIGITIZED.read_text())["markers"]
    checks = position_checks(data)
    traces, info = reconstruct_grid(data,markers)
    cal = calibration(traces,checks)
    grids = grid_candidates(traces,info)
    phase, clocks = clock_candidates(traces, grids["nominal"])
    assert len(traces) == 93 and sum(r["marker_hz"] is not None for r in traces) == 82
    # Only now score the independently constructed assignments.
    table = Transfer(data)
    reference = prior["fe"]["reconstructed"]
    for old, row in zip(reference, [r for r in traces if r["diameter_mm"]==72], strict=True):
        assert abs(old["frequency_hz"] - row["marker_hz"]) < .001
    extras, sampled = check_supplemental_points(traces,prior,table)
    results, summaries = comparisons(table,grids,reference)
    clock_rows = clock_scores(table, clocks, grids["nominal"], reference)
    extrema, bounds, dense_f, curve = extrema_and_bounds(table,grids,reference)
    window_rows, stats, signals = fixed_burst(data,table,grids,reference)
    pieces = signal_checks(signals,grids,reference,stats)
    old_replay = [row["raw_cartesian"]["spectral"]["0"] for row in prior["stage1_raw_check"]["FE72"]]
    diff = max(abs(np.array(stats["archived_moving_carrier"])-old_replay))
    assert diff < 1e-10
    stats["moving_replay_error"] = diff
    refinement = json.loads(REFINED.read_text())
    # Git may translate the text to platform line endings on checkout.
    text = PREVIOUS.read_text(encoding="utf-8")
    assert refinement["benchmark_audit_sha256"] in {
        hashlib.sha256(text.replace("\n", eol).encode()).hexdigest() for eol in ("\n", "\r\n")
    }
    solved = refinement["runs"]["nominal"]["rows"]
    exact_error = max(abs(r["prediction"]-table.ratio(r["frequency_hz"])[0]) for r in solved)
    assert exact_error < .00024
    for label, rows in (("positions",traces), ("figure49",checks), ("cross-check",cal),
                        ("emats",grid_check_experiment(data)), ("extra-points",extras),
                        ("grid-results",results), ("windows",window_rows), ("cancellation",pieces),
                        ("processing",processing_sensitivity(table,grids,reference,signals)),
                        ("phase-labels",phase), ("fft-clocks",clock_rows)):
        write_csv(args.out/(label+".csv"),rows)
    info.update(grid_summaries=summaries, extrema=extrema, nominal_2khz_extrema=sampled,
                candidate_intervals=bounds, signal_processing=stats, exact_replay_max_delta=exact_error,
                thesis_sha256=prior["thesis_sha256"], source_sha256=json.loads(str(data["source_files"])))
    (args.out/"analysis.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf8")
    chart_grid(args.out,traces,cal,checks)
    chart_ratios(args.out,grids,reference,dense_f,curve,results)
    chart_windows(args.out,signals,window_rows,pieces,reference)
    for name, row in summaries.items():
        print(name,row["counts"],"RMSE",round(row["rmse"],7))


def chart_ratios(out, grids, ref, dense_f, curve, rows):
    fig,(top,bottom) = plt.subplots(2,1,figsize=(10,7.6),layout="constrained",height_ratios=(1.14,1))
    top.plot(dense_f/1e3,curve,lw=2.1,color="#00605d",label="TRAXIS   interpolated complex coefficients")
    y = [r["reference"] for r in ref]
    for key, color, shape, label in (("inferred","#735397","o","S0 inversion"),
                                     ("nominal","#bd5329","s","Regular grid + extra points")):
        x = grids[key]/1e3
        top.plot(x,y,color=color,ls="--",alpha=.6,lw=1)
        top.scatter(x[:-2],y[:-2],marker=shape,s=35,color=color,label="Diligent   "+label)
        top.scatter(x[-2:],y[-2:],marker=shape,s=40,facecolors="none",edgecolors=color)
    top.set(xlim=(95,201),ylim=(0,.162),ylabel="S0 reflection amplitude ratio",
            title="72 mm recess   |   Hollow markers fall below the judging floor")
    top.legend(frameon=False,fontsize=8,ncol=2,loc="upper left")
    top.set_xlabel("Frequency (kHz)    •    Dashed segments connect the same published ordinates")
    locs=np.arange(11)
    tol=np.array([r["tolerance"] for r in ref[:11]])*100
    bottom.bar(locs,2*tol,bottom=-tol,width=.84,color="#e3e8ee",label="Original acceptance interval")
    for key, shift, color, marker, label in (("inferred",-.11,"#735397","o","S0 inversion"),
                                              ("nominal",.11,"#bd5329","s","Regular grid + extra points")):
        error = [r["signed_error_pct"] for r in rows if r["grid"] == key][:11]
        bottom.scatter(locs+shift,error,color=color,marker=marker,s=42,label=label)
    bottom.axhline(0,color="#7c828b",lw=.7)
    bottom.set(xticks=locs,xticklabels=[str(int(f/1000)) for f in grids["nominal"][:11]],
               ylabel="TRAXIS error (%)",xlabel="Marker identified by proposed label (kHz)    •    11 judged points",
               ylim=(-90,91))
    bottom.legend(frameon=False,fontsize=8,ncol=3,loc="upper left")
    for ax in (top,bottom):
        ax.grid(axis="y",alpha=.23)
    fig.savefig(out/"grid-comparison.png",dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
