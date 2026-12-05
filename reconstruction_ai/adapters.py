"""AI-side converters. Read existing bank files, never import protected code."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.ndimage import label

from .audit import sha
from .train import ai_output, save_json


def put_array(root, name, value):
    if Path(name).name!=name or "/" in name or "\\" in name:raise ValueError("array name must be a plain basename")
    path = ai_output(Path(root) / (name + ".npy"))
    with path.open("xb") as f:
        np.save(f, value, allow_pickle=False)
    return {"path": path.name, "sha256": sha(path)}


def centers(footprint):
    components, count = label(footprint)
    result = np.zeros_like(footprint, dtype=np.float32)
    for i in range(1, count+1):
        yy, xx = np.nonzero(components == i)
        result[int(np.round(yy.mean())), int(np.round(xx.mean()))] = 1.
    return result


def convert_bank(source, output, *, group_id, geometry_id, material, license_id):
    """Explicitly convert ONE existing schema-1 bank, with a 128 MiB cap.

    Bank units, metadata, time grid, depth label and array hashes are retained.
    Mechanical displacement is never reinterpreted as PZT voltage. Caller must
    identify physical specimen and geometry, not invent independent specimens.
    """
    source, output = Path(source).resolve(), ai_output(output)
    if output.exists():
        raise FileExistsError("conversion destination must be new")
    with zipfile.ZipFile(source) as z:
        if sum(x.file_size for x in z.infolist()) > 128*1024**2:
            raise MemoryError("bank exceeds bounded adapter input limit")
    with np.load(source, allow_pickle=False) as bank:
        expected = {"manifest", "waveforms", "baseline", "sensors_xy_m", "time_s", "depth_mm"}
        if set(bank.files) != expected:
            raise ValueError("not a complete schema-1 waveform bank")
        manifest = json.loads(str(bank["manifest"].item()))
        if manifest["schema_version"] != 1:
            raise ValueError("unsupported source schema")
        arrays = {k: bank[k] for k in expected - {"manifest"}}
    for k, a in arrays.items():
        digest = hashlib.sha256()
        digest.update(f"{a.dtype.str}:{a.shape}".encode())
        digest.update(np.ascontiguousarray(a).tobytes())
        if digest.hexdigest() != manifest["sha256"][k]:
            raise ValueError(f"source integrity failure: {k}")
    time = arrays["time_s"]
    if len(time) < 64 or not np.isfinite(time).all() or not np.allclose(np.diff(time), time[1]-time[0], rtol=1e-7, atol=1e-15):
        raise ValueError("source needs a finite uniform grid of at least 64 samples")
    output.mkdir(parents=True)
    records = []
    for i, a in enumerate(manifest["actions"]):
        records.append({"tx": a["transmitter"], "rx": a["receiver"], "frequency_hz": a["frequency_hz"], "valid": True,
                        "waveform": put_array(output, f"wave-{i:04d}", arrays["waveforms"][i]),
                        "baseline": put_array(output, f"baseline-{i:04d}", arrays["baseline"][i])})
    meta, plate = manifest["metadata"], manifest["plate"]
    if meta["split"] not in ("train", "validation", "test", "uncertainty_calibration", "physical_holdout"):
        raise ValueError("source split needs explicit AI split assignment before conversion")
    depth = arrays["depth_mm"]
    footprint = (depth > 0).astype(np.float32)
    validity = put_array(output, "label-valid", np.ones_like(depth, bool))
    labels = {k: {"value": put_array(output, k, v), "valid": validity}
              for k, v in (("depth_mm", depth), ("footprint", footprint), ("center", centers(footprint)))}
    sample = {"id": meta["specimen_id"], "group_id": group_id, "geometry_id": geometry_id,
              "split": meta["split"], "domain": meta["domain"], "observable": meta["observable"],
              "damage_kind": "material_loss", "material": material, "license": license_id,
              "source": str(source), "source_sha256": sha(source), "source_manifest": manifest,
              "validation_status": meta["validation_status"],
              "plate_m": [plate["width_m"], plate["height_m"], plate["thickness_m"]],
              "sensors_xy_m": arrays["sensors_xy_m"].tolist(), "dt_s": float(time[1]-time[0]),
              "t0_s": float(time[0]), "n_time": len(time), "records": records, "labels": labels}
    save_json(output / "manifest.json", {"schema_version": 2, "samples": [sample]})
    return output / "manifest.json"
