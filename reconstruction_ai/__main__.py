"""Commands remain AI-local; research execution always requires explicit mode."""
import argparse
import json
from pathlib import Path

from .adapters import convert_bank
from .evaluate import evaluate_run, plot_learning
from .fixtures import make_fixture
from .model import ModelConfig
from .memorize import compare_outline,evaluate_memorized,outline_pair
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
    t.add_argument("--init-model",type=Path)
    t.add_argument("--resume",type=Path)
    t.add_argument("--stop-after",type=int)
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
    e.add_argument("--instance-mode",choices=["components","center"],default="components")
    e.add_argument("--center-threshold",type=float,default=.5)
    e.add_argument("--min-separation-mm",type=float,default=2.)
    e.add_argument("--center-tolerance-mm",type=float,default=10.)
    e.add_argument("--domains",nargs="+")
    e.add_argument("--fit-probability",action="store_true")
    e.add_argument("--probability-calibration",type=Path,action="append")
    e.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    e.add_argument("--precision",choices=["float32","bfloat16","float16"],default="float32")
    e.add_argument("--cache-mib",type=float,default=0.)
    e.add_argument("--physics-cache-mib",type=float,default=0.)
    e.add_argument("--no-plots",action="store_true")
    m = sub.add_parser("memorize-check",help="score a memorization run on its own two training plates (diagnostic, not accuracy)")
    m.add_argument("--manifest", required=True, type=Path)
    m.add_argument("--checkpoint", required=True, type=Path)
    m.add_argument("--output", required=True, type=Path)
    m.add_argument("--threshold", type=float, default=.5)
    m.add_argument("--center-threshold", type=float, default=.5)
    m.add_argument("--no-plots", action="store_true")
    o = sub.add_parser("outline-pair",help="write matching memorization configs with the outline option off and on; trains nothing")
    o.add_argument("--config", required=True, type=Path)
    o.add_argument("--samples", required=True, nargs=2)
    o.add_argument("--updates", required=True, type=int)
    o.add_argument("--output", required=True, type=Path)
    q = sub.add_parser("outline-compare",help="compare two memorize-check results: option off, then on")
    q.add_argument("--off", required=True, type=Path)
    q.add_argument("--on", required=True, type=Path)
    q.add_argument("--output", required=True, type=Path)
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
        _, result = train(a.manifest, a.output, ModelConfig(**cfg["model"]), TrainConfig(**cfg["training"]), a.init_encoder,
                          init_model=a.init_model,resume=a.resume,stop_after=a.stop_after)
        plot_learning(a.output)
        print(json.dumps(result, indent=2))
    elif a.command == "evaluate":
        budgets = ["full" if x=="full" else int(x) for x in a.budgets]
        rows = evaluate_run(a.manifest, a.checkpoint, a.output, split=a.split, budgets=budgets, seeds=a.seeds,
                            calibration_path=a.calibration, alpha=a.alpha, threshold=a.threshold,
                            min_iou=a.matching_iou, mc_passes=a.mc_passes,instance_mode=a.instance_mode,
                            center_threshold=a.center_threshold,min_separation_mm=a.min_separation_mm,domains=a.domains,
                            fit_probability=a.fit_probability,probability_calibrations=a.probability_calibration,center_tolerance_mm=a.center_tolerance_mm,
                            device=a.device,precision=a.precision,cache_mib=a.cache_mib,write_plots=not a.no_plots,physics_cache_mib=a.physics_cache_mib)
        print(json.dumps({"evaluated_rows":len(rows),"output":str(a.output)}))
    elif a.command == "memorize-check":
        print(json.dumps(evaluate_memorized(a.manifest,a.checkpoint,a.output,threshold=a.threshold,center_threshold=a.center_threshold,
                                            write_plots=not a.no_plots),indent=2))
    elif a.command == "outline-pair":
        for path in outline_pair(json.loads(a.config.read_text()),a.samples,a.updates,a.output):print(path)
    elif a.command == "outline-compare":
        print(json.dumps(compare_outline(a.off,a.on,a.output),indent=2))
    else:
        print(convert_bank(a.source,a.output,group_id=a.group_id,geometry_id=a.geometry_id,
                           material=a.material,license_id=a.license_id))


if __name__ == "__main__":
    main()
