"""Write controlled experiment configurations and commands; never execute them."""
import argparse
import json
from pathlib import Path

from .data import Dataset
from .train import ai_output, compatible, save_json


def plan(manifest, base_config, output, sizes=(100,250,500), seeds=(2026,2027,2028)):
    dataset=Dataset(manifest)
    base=json.loads(Path(base_config).read_text())
    target=[s for s in dataset.select("train") if compatible(s,"target")]
    eligible=len({s["group_id"] for s in target})
    if not target or any(n>eligible or n<1 for n in sizes):
        raise ValueError(f"requested training sizes must fit the {eligible} available independent target groups")
    out=ai_output(output)
    out.mkdir(parents=True,exist_ok=False)
    commands=[]
    for seed in seeds:
        for aggregation in ("attention","mean"):
            for size in sizes:
                for method in ("scratch","ssl","surrogate"):
                    name=f"{aggregation}-{method}-n{size}-seed{seed}"
                    cfg=json.loads(json.dumps(base))
                    cfg["model"]["aggregation"]=aggregation
                    cfg["training"].update(mode="research",stage="target",seed=seed,target_groups=size)
                    config_path=out/(name+".json")
                    save_json(config_path,cfg)
                    init="" if method=="scratch" else f' --init-encoder "reconstruction_ai/runs/{method}-seed{seed}/best-CHOOSE-ON-SOURCE-VALIDATION.pt"'
                    commands.append({"name":name,"status":"planned; not executed", "method":method,"target_groups":size,"seed":seed,
                                     "command":f'python -B -m reconstruction_ai train --manifest "{Path(manifest)}" --config "{config_path}" --output "reconstruction_ai/runs/{name}"{init}'})
        for stage in ("ssl","surrogate"):
            cfg=json.loads(json.dumps(base))
            cfg["training"].update(mode="research",stage=stage,seed=seed,target_groups=None)
            save_json(out/f"{stage}-seed{seed}.json",cfg)
    save_json(out/"experiments.json",{"commands":commands,"executed":False,
              "matching_rules":"identical target group order, update budgets, seeds, subsets, validation criteria, thresholds and holdouts; select checkpoint on validation, not test",
              "source_pretraining":"run ssl/surrogate configs first only after source metadata and license audit; both use encoder-only transfer",
              "evaluation":"freeze checkpoint and calibration; evaluate 5,10,25,50,100,full with the same subset seeds on each model; aggregate repeats within group first",
              "ensemble":"use selected checkpoints for three independent seeds of one method, never different ablations"})
    return commands


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--base-config",type=Path,default=Path("reconstruction_ai/configs/future-target.json"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sizes",type=int,nargs="+",default=[100,250,500])
    p.add_argument("--seeds",type=int,nargs="+",default=[2026,2027,2028])
    a=p.parse_args()
    print(json.dumps({"planned_runs":len(plan(a.manifest,a.base_config,a.output,a.sizes,a.seeds)),"executed":False}))
