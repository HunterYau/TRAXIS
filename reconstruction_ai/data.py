"""Explicit, hash-anchored specimens; sparse inference opens selected records only.

Coordinates are metres from the lower left; maps are [y,x], row zero at y=0.
Time/units are never guessed, interpolated, or converted between observables.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .audit import sha
from .storage import VerifiedArrays

TASKS = ("center", "surrogate_center", "footprint", "depth_mm", "instance_id")
SPLITS = ("train", "validation", "uncertainty_calibration", "test", "physical_holdout", "pool")


def stable_seed(seed, *parts):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, *parts]).encode()).digest()[:8], "little")


class Dataset:
    """JSON index + one NPY per trace; no hidden record is read by observe()."""

    def __init__(self, manifest,cache_mib=0):
        self.arrays=VerifiedArrays(cache_mib)
        self.path = Path(manifest).resolve()
        self.spec = json.loads(self.path.read_text(encoding="utf-8"))
        if self.spec["schema_version"] != 2:
            raise ValueError("expected AI schema version 2")
        self.samples = self.spec["samples"]
        if not self.samples:
            raise ValueError("empty dataset")
        ids, groups, geometries, contents = set(), {}, {}, {}
        for s in self.samples:
            if s["id"] in ids or s["split"] not in SPLITS:
                raise ValueError("duplicate sample ID or invalid split")
            ids.add(s["id"])
            for field, seen in (("group_id", groups), ("geometry_id", geometries)):
                key = s[field]
                if not isinstance(key, str) or not key.strip():
                    raise ValueError(f"missing globally namespaced {field}")
                if key in seen and seen[key] != s["split"]:
                    raise ValueError(f"{field} crosses splits: {key}")
                seen[key] = s["split"]
            for key in ("source", "license", "material", "observable", "domain", "damage_kind", "validation_status"):
                if not isinstance(s[key], str) or not s[key].strip():
                    raise ValueError(f"record explicit {key}")
            if s["validation_status"] not in ("plumbing_only", "numerically_verified", "physically_validated"):
                raise ValueError("unknown data validation status")
            if s["observable"] not in ("voltage_v", "displacement_m", "velocity_m_s", "strain", "arbitrary"):
                raise ValueError("unknown observable")
            if s["damage_kind"] != "material_loss" and any(k in s.get("labels", {}) for k in ("depth_mm", "footprint", "instance_id")):
                raise ValueError("surrogate/crack geometry is not material-loss supervision")
            if s["damage_kind"] != "material_loss" and "center" in s.get("labels", {}):
                raise ValueError("use the separate surrogate_center task")
            plate = np.asarray(s["plate_m"], float)
            sensors = np.asarray(s["sensors_xy_m"], float)
            if plate.shape != (3,) or not np.isfinite(plate).all() or (plate <= 0).any():
                raise ValueError("positive finite plate width,height,thickness required")
            if sensors.ndim != 2 or sensors.shape[1] != 2 or len(sensors) < 2 or not np.isfinite(sensors).all():
                raise ValueError("invalid sensor coordinates")
            if (sensors < 0).any() or (sensors > plate[:2]).any() or len(np.unique(sensors, axis=0)) != len(sensors):
                raise ValueError("sensor coordinates outside plate or duplicates")
            if s["dt_s"] <= 0 or not np.isfinite([s["dt_s"], s["t0_s"]]).all() or type(s["n_time"]) is not int or s["n_time"] < 64:
                raise ValueError("explicit uniform sampling grid, at least 64 points")
            actions = set()
            for r in s["records"]:
                if type(r["valid"]) is not bool:
                    raise ValueError("measurement availability must be Boolean")
                tx, rx, freq = r["tx"], r["rx"], r["frequency_hz"]
                a = (tx, rx, freq)
                if (type(tx) is not int or type(rx) is not int or not 0 <= tx < len(sensors)
                        or not 0 <= rx < len(sensors) or tx == rx or a in actions
                        or not np.isfinite(freq) or not 0 < freq < .5 / s["dt_s"]):
                    raise ValueError("duplicate or invalid measurement action")
                actions.add(a)
                for name in ("waveform", "baseline"):
                    if name not in r:
                        continue
                    ref = r[name]
                    self.file(ref)  # validate path, size and checksum declaration, without reading trace
                    if name == "waveform":
                        key = ref["sha256"]
                        if key in contents and contents[key] != s["split"]:
                            raise ValueError("identical recording crosses splits")
                        contents[key] = s["split"]
            for task, label in s.get("labels", {}).items():
                if task not in TASKS or set(label) != {"value", "valid"}:
                    raise ValueError("each known task needs explicit value AND validity map")
                self.file(label["value"])
                self.file(label["valid"])

    def file(self, ref):
        path = (self.path.parent / ref["path"]).resolve()
        if not path.is_relative_to(self.path.parent) or path.suffix != ".npy":
            raise ValueError("NPY file must remain inside dataset bundle")
        if len(ref["sha256"]) != 64 or path.stat().st_size > 64 * 1024**2:
            raise ValueError("missing checksum or NPY exceeds per-record 64 MiB bound")
        return path

    def read(self, ref):
        path = self.file(ref)
        return self.arrays.read(path,ref["sha256"])

    def select(self, split):
        return [s for s in self.samples if s["split"] == split]

    def indices(self, s, count, seed):
        available = np.array([i for i, r in enumerate(s["records"]) if r["valid"]], dtype=int)
        n = len(available) if count == "full" else int(count)
        if not 1 <= n <= len(available):
            raise ValueError("measurement budget exceeds available valid records")
        # Nested, reproducible subsets, independent of labels and record values.
        return np.random.default_rng(stable_seed(seed, s["id"])).permutation(available)[:n]

    def observe(self, s, indices, scale):
        idx = list(indices)
        if not idx or len(set(idx)) != len(idx):
            raise ValueError("need distinct acquired indices")
        if scale["domain"] != s["domain"] or scale["observable"] != s["observable"]:
            raise ValueError("use the frozen scale for this domain AND physical observable")
        if not np.isfinite(scale["rms"]) or scale["rms"] <= 0:
            raise ValueError("invalid frozen scale")
        sensors = np.asarray(s["sensors_xy_m"])
        w, h, t = s["plate_m"]
        signals, context, ratio = [], [], []
        for i in idx:
            if type(i) not in (int, np.int32, np.int64) or not 0 <= i < len(s["records"]):
                raise ValueError("invalid acquired index")
            r = s["records"][i]
            if not r["valid"]:
                raise ValueError("cannot reveal an unavailable record")
            # Normalize in float64 before the explicit AI float32 conversion;
            # tiny physical amplitudes must not underflow before scaling.
            raw = np.asarray(self.read(r["waveform"]), dtype=np.float64)
            base = np.asarray(self.read(r["baseline"]), dtype=np.float64) if "baseline" in r else None
            if raw.shape != (s["n_time"],) or not np.isfinite(raw).all():
                raise ValueError("bad acquired trace")
            if base is not None and (base.shape != raw.shape or not np.isfinite(base).all()):
                raise ValueError("bad matched healthy baseline")
            signals.append(scale_channels(raw, base, r["frequency_hz"], scale).astype(np.float32))
            full, change = scale_factors(scale, r["frequency_hz"]); ratio.append(change / full)
            context.append([*(sensors[r["tx"]] / [w, h]), *(sensors[r["rx"]] / [w, h]),
                            r["frequency_hz"] / 1e6, s["dt_s"] * 1e6, s["t0_s"] * 1e3,
                            w, h, t * 1000, float(base is not None)])
        result = {"signals": torch.tensor(np.stack(signals))[None],
                "context": torch.tensor(context, dtype=torch.float32)[None],
                "observed": torch.ones(1, len(idx), dtype=torch.bool),
                "thickness_mm": torch.tensor([t * 1000], dtype=torch.float32),
                "clock_s":torch.tensor([[[s["dt_s"],s["t0_s"]] for _ in idx]],dtype=torch.float64),
                "normalization_rms":torch.tensor([scale["rms"]],dtype=torch.float64)}
        if "per_frequency" in scale:
            # One number can no longer undo the scaling, so nothing may assume it can.
            del result["normalization_rms"]
            # change scale / full-signal scale: scaled healthy signal = channel 0 - ratio * channel 1.
            result["change_scale_ratio"] = torch.tensor([ratio], dtype=torch.float64)
        return result

    def labels(self, s, shape=None):
        labels = {}
        for task, refs in s.get("labels", {}).items():
            value = np.asarray(self.read(refs["value"]), dtype=np.float32)
            valid = np.asarray(self.read(refs["valid"]))
            if value.ndim!=2 or min(value.shape)<1:raise ValueError("spatial labels must be nonempty two-dimensional maps")
            if shape is None:shape=value.shape
            if value.shape != shape or valid.shape != shape or valid.dtype != bool:
                raise ValueError("labels must match declared output grid; validity must be Boolean")
            known = value[valid]
            upper = s["plate_m"][2] * 1000 if task == "depth_mm" else 4096 if task=="instance_id" else 1
            if not np.isfinite(known).all() or (known < 0).any() or (known > upper).any():
                raise ValueError("invalid supervised label values")
            if task=="instance_id" and not np.equal(known,np.floor(known)).all():
                raise ValueError("instance IDs must be nonnegative integers")
            labels[task] = (torch.tensor(np.where(valid, value, 0))[None, None],
                            torch.tensor(valid.copy())[None, None])
        if "depth_mm" in labels and "footprint" in labels:
            d, dv = labels["depth_mm"]
            f, fv = labels["footprint"]
            if ((d > 0) & (f == 0) & dv & fv).any():
                raise ValueError("depth contradicts known healthy footprint")
        if "instance_id" in labels and "footprint" in labels:
            ids,iv=labels["instance_id"];f,fv=labels["footprint"]
            if (((ids>0)!=(f>=.5))&iv&fv).any():raise ValueError("instance IDs contradict known footprint")
        return labels

    def fit_scales(self, mode="single"):
        """Training plates only. mode "per_frequency" adds, for every frequency, one
        fixed scale for the full signal and one for the defect's change."""
        if mode not in ("single", "per_frequency"):
            raise ValueError("unknown signal scale mode")
        accum = {}
        bands = {}
        for s in self.select("train"):
            key = (s["domain"], s["observable"])
            total, count = accum.get(key, (0., 0))
            for r in s["records"]:
                if r["valid"]:
                    a = np.asarray(self.read(r["waveform"]), dtype=np.float64)
                    if a.shape != (s["n_time"],) or not np.isfinite(a).all():
                        raise ValueError("bad scale training trace")
                    total += float(a @ a)
                    count += a.size
                    if mode == "per_frequency":
                        band = bands.setdefault(key, {}).setdefault(float(r["frequency_hz"]), [0., 0, 0., 0])
                        band[0] += float(a @ a); band[1] += a.size
                        if "baseline" in r:
                            change = a-np.asarray(self.read(r["baseline"]), dtype=np.float64)
                            band[2] += float(change @ change); band[3] += a.size
            accum[key] = total, count
        result = [{"domain": k[0], "observable": k[1], "rms": float(np.sqrt(v[0] / v[1])) if v[0] else 1.}
                  for k, v in sorted(accum.items()) if v[1]]
        if mode == "per_frequency":
            for scale in result:
                rows = sorted(bands[scale["domain"], scale["observable"]].items())
                if any(not b[0] or not b[2] for _, b in rows):
                    raise ValueError("per-frequency scales need training signals and defect changes at every frequency")
                scale["per_frequency"] = [{"frequency_hz": f, "signal_rms": float(np.sqrt(b[0]/b[1])), "change_rms": float(np.sqrt(b[2]/b[3]))} for f, b in rows]
        return result


def scale_factors(scale, frequency_hz):
    """(full-signal scale, defect-change scale), fixed numbers from training plates; never from the recording itself."""
    if "per_frequency" not in scale:
        return scale["rms"], scale["rms"]
    for row in scale["per_frequency"]:
        if np.isclose(row["frequency_hz"], frequency_hz, rtol=1e-9, atol=0.):
            pair = row["signal_rms"], row["change_rms"]
            if not all(np.isfinite(v) and v > 0 for v in pair):
                raise ValueError("invalid frozen scale")
            return pair
    raise ValueError(f"no frozen signal scale for {frequency_hz} Hz")


def scale_channels(raw, base, frequency_hz, scale):
    """[2, T]: scaled full signal and scaled change. Without a healthy recording the change is
    unknown: the channel is empty and the caller must set the context's baseline flag to 0."""
    full, change = scale_factors(scale, frequency_hz)
    return np.stack([raw/full, (raw-base)/change if base is not None else np.zeros_like(raw)])


def get_scale(scales, sample):
    return next(s for s in scales if (s["domain"], s["observable"]) == (sample["domain"], sample["observable"]))


def collate(observations):
    """Pad only already-observed inputs, without inspecting hidden records."""
    lengths = {o["signals"].shape[-1] for o in observations}
    if len(lengths) != 1:
        raise ValueError("batch separately by sample count; no implicit resampling")
    m = max(o["signals"].shape[1] for o in observations)
    b, t = len(observations), next(iter(lengths))
    result = {"signals": torch.zeros(b, m, 2, t), "context": torch.zeros(b, m, 11),
              "observed": torch.zeros(b, m, dtype=torch.bool),
              "thickness_mm": torch.cat([o["thickness_mm"] for o in observations])}
    if any("normalization_rms" in o for o in observations):
        if not all("normalization_rms" in o for o in observations):raise ValueError("batch normalization scales must be explicit for all specimens")
        result["normalization_rms"]=torch.cat([o["normalization_rms"] for o in observations])
    if any("plate_xy_cpu" in o for o in observations):
        if not all("plate_xy_cpu" in o for o in observations):raise ValueError("consistent CPU plate metadata required")
        result["plate_xy_cpu"]=torch.cat([o["plate_xy_cpu"] for o in observations])
    if any("clock_s" in o for o in observations):
        if not all("clock_s" in o for o in observations):raise ValueError("consistent physical clock metadata required")
        result["clock_s"]=torch.zeros(b,m,2,dtype=torch.float64)
        for i,o in enumerate(observations):result["clock_s"][i,:o["clock_s"].shape[1]]=o["clock_s"][0]
    if any("physics_maps" in o for o in observations):
        if not all("physics_maps" in o for o in observations):raise ValueError("every specimen in a physics batch needs explicit maps, including masked unavailable maps")
        if len({tuple(o["physics_maps"].shape[1:]) for o in observations})!=1:raise ValueError("physics map grids must match within a batch")
        result["physics_maps"]=torch.cat([o["physics_maps"] for o in observations])
    if any("physical_context" in o for o in observations):
        if not all("physical_context" in o for o in observations):raise ValueError("explicit physical context required for every accuracy batch specimen")
        result["physical_context"]=torch.cat([o["physical_context"] for o in observations])
        for name in ("group_velocity_m_s","phase_velocity_m_s","packet_delay_s","velocity_valid"):
            result[name]=torch.zeros(b,m,dtype=observations[0][name].dtype)
            for i,o in enumerate(observations):result[name][i,:o[name].shape[1]]=o[name][0]
    for i, o in enumerate(observations):
        n = o["signals"].shape[1]
        for key in ("signals", "context", "observed"):
            result[key][i, :n] = o[key][0]
    result["record_counts_cpu"]=result["observed"].sum(1)
    result["valid_record_indices"]=result["observed"].flatten().nonzero().flatten()
    return result
