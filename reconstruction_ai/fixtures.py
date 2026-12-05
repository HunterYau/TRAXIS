"""Tiny random plumbing fixtures, NOT a wave simulator or accuracy benchmark."""
from pathlib import Path

import numpy as np

from .adapters import centers, put_array
from .train import ai_output, save_json


def make_fixture(output, size=16):
    output = ai_output(output)
    output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(73)
    samples = []
    setup = [("train", "material_loss", n) for n in (0,1,2,3)]
    setup += [(split, "material_loss", 2) for split in ("validation", "uncertainty_calibration", "test")]
    setup += [(split, "surrogate", 1) for split in ("train", "validation")]
    for i, (split, kind, n) in enumerate(setup):
        prefix = f"fixture-{i}"
        depth = np.zeros((size,size), np.float32)
        for j, (y,x) in enumerate(((3,3),(11,11),(3,11))[:n]):
            depth[y:y+2, x:x+2] = .5 + .5*j
        footprint = (depth>0).astype(np.float32)
        valid = put_array(output, prefix+"-valid", np.ones((size,size), bool))
        values = {"depth_mm": depth, "footprint": footprint, "center": centers(footprint)} if kind == "material_loss" else {"surrogate_center": centers(footprint)}
        labels = {k: {"value": put_array(output, prefix+"-"+k,v), "valid": valid} for k,v in values.items()}
        records = []
        for k, (tx, rx) in enumerate(((0,1),(1,0),(0,2),(2,0),(1,2),(2,1))):
            # Random independent arrays intentionally contain no defect signal.
            raw = rng.normal(0, .1, 128).astype(np.float32)
            base = rng.normal(0, .1, 128).astype(np.float32)
            records.append({"tx":tx, "rx":rx, "frequency_hz":100000., "valid":True,
                            "waveform":put_array(output,prefix+f"-wave-{k}",raw),
                            "baseline":put_array(output,prefix+f"-baseline-{k}",base)})
        samples.append({"id":prefix,"group_id":prefix,"geometry_id":prefix,
                        "split":split,"domain":"fixture-target" if kind=="material_loss" else "fixture-magnet",
                        "observable":"arbitrary","damage_kind":kind,"material":"none: random fixture",
                        "license":"project test fixture","source":"random arrays; no physical wave/defect relationship",
                        "validation_status":"plumbing_only","plate_m":[.016,.016,.003],
                        "sensors_xy_m":[[0,0],[.016,0],[0,.016]],"dt_s":1e-6,"t0_s":0.,"n_time":128,
                        "records":records,"labels":labels})
    save_json(output / "manifest.json", {"schema_version":2,"samples":samples})
    return output / "manifest.json"
