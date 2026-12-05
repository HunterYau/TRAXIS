"""Commands remain AI-local; research execution always requires explicit mode."""
import argparse
import json
from pathlib import Path

from .adapters import convert_bank
from .evaluate import evaluate_run, plot_learning
from .fixtures import make_fixture
from .model import ModelConfig
from .train import TrainConfig, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fixture")
    f.add_argument("output", type=Path)
    t = sub.add_parser("train")
    t.add_argument("--manifest", required=True, type=Path)
    t.add_argument("--output", required=True, type=Path)
    t.add_argument("--config", required=True, type=Path)
    t.add_argument("--init-encoder", type=Path)
    e = sub.add_parser("evaluate")
    e.add_argument("--manifest", required=True, type=Path)
    e.add_argument("--checkpoint", required=True, action="append", type=Path)
    e.add_argument("--output", required=True, type=Path)
    e.add_argument("--split", choices=["validation","uncertainty_calibration","test","physical_holdout"], default="test")
    e.add_argument("--budgets", nargs="+", default=["5","10","25","50","100","full"])
    e.add_argument("--seeds", type=int, nargs="+", default=[11,23,47])
    e.add_argument("--calibration", type=Path)
    e.add_argument("--alpha", type=float, default=.1)
    e.add_argument("--threshold", type=float, default=.5)
    e.add_argument("--matching-iou", type=float, default=.1)
    e.add_argument("--mc-passes", type=int, default=1)
    c = sub.add_parser("convert-bank")
    c.add_argument("--source", required=True, type=Path)
    c.add_argument("--output", required=True, type=Path)
    for field in ("group-id", "geometry-id", "material", "license-id"):
        c.add_argument("--"+field, required=True)
    a = p.parse_args()
    if a.command == "fixture":
        print(make_fixture(a.output))
    elif a.command == "train":
        cfg = json.loads(a.config.read_text())
        _, result = train(a.manifest, a.output, ModelConfig(**cfg["model"]), TrainConfig(**cfg["training"]), a.init_encoder)
        plot_learning(a.output)
        print(json.dumps(result, indent=2))
    elif a.command == "evaluate":
        budgets = ["full" if x=="full" else int(x) for x in a.budgets]
        rows = evaluate_run(a.manifest, a.checkpoint, a.output, split=a.split, budgets=budgets, seeds=a.seeds,
                            calibration_path=a.calibration, alpha=a.alpha, threshold=a.threshold,
                            min_iou=a.matching_iou, mc_passes=a.mc_passes)
        print(json.dumps({"evaluated_rows":len(rows),"output":str(a.output)}))
    else:
        print(convert_bank(a.source,a.output,group_id=a.group_id,geometry_id=a.geometry_id,
                           material=a.material,license_id=a.license_id))


if __name__ == "__main__":
    main()
