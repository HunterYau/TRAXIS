"""Bounded, read-only metadata inventory of selected existing NPZ sources."""
import json
from pathlib import Path
import zipfile

import numpy as np

from .audit import ROOT, sha
from .train import save_json


def npz_header(path):
    result = {"path": str(path), "bytes": path.stat().st_size, "arrays": {}}
    with zipfile.ZipFile(path) as z:
        entries = z.infolist()
        if len(entries) > 100:
            return {**result, "skipped": "more than 100 entries"}
        for entry in entries:
            if not entry.filename.endswith(".npy"):
                continue
            with z.open(entry) as f:
                version = np.lib.format.read_magic(f)
                if version == (1,0):
                    shape, order, dtype = np.lib.format.read_array_header_1_0(f)
                elif version == (2,0):
                    shape, order, dtype = np.lib.format.read_array_header_2_0(f)
                else:
                    continue
                result["arrays"][entry.filename] = {"shape":list(shape),"dtype":str(dtype),"uncompressed_bytes":entry.file_size}
        if "manifest.npy" in z.namelist() and z.getinfo("manifest.npy").file_size < 128*1024:
            with np.load(path,allow_pickle=False) as b:
                manifest = json.loads(str(b["manifest"].item()))
                result["metadata"] = manifest.get("metadata")
                result["plate"] = manifest.get("plate")
                result["actions"] = manifest.get("actions")
                if "sensors_xy_m" in b and b["sensors_xy_m"].size <= 200:
                    result["sensors_xy_m"] = b["sensors_xy_m"].tolist()
    if path.stat().st_size <= 128*1024**2:
        result["sha256"] = sha(path)
    return result


def inventory(output):
    source_root = ROOT.parent.parent
    cache = source_root / "outputs/pzt-development/pzt-randomization-reference-20261111/cache"
    paths = sorted(cache.glob("*.npz"))[:32]
    selected = source_root / "outputs/runpod-results/lts-six-frequency-20261124T211750130998Z/lts-005/normal-broadband/100khz/waveforms.npz"
    if selected.exists(): paths.append(selected)
    rows=[]
    for path in paths:
        try: rows.append(npz_header(path))
        except (ValueError,OSError,KeyError) as error: rows.append({"path":str(path),"error":str(error)})
    configs={r["metadata"]["parent_specimen_id"] for r in rows if r.get("metadata")}
    result={"scope":"selected cache and one recorded waveform output; not an exhaustive data audit",
            "sources":rows,"bank_parent_ids":sorted(configs),
            "accepted_research_material_loss_configurations":0,
            "acceptance_reason":"no source reviewed here establishes a qualified independent multi-defect depth training corpus"}
    save_json(output,result)
    return result


if __name__=="__main__":
    out=ROOT/"reconstruction_ai/evidence/local-data-inventory.json"
    result=inventory(out)
    print(json.dumps({"inspected_sources":len(result["sources"]),"parent_ids":result["bank_parent_ids"],
                      "accepted_research_material_loss_configurations":0}))
