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
        for aggregation in (("attention",) if base["model"].get("architecture")=="accuracy" else ("attention","mean")):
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


def phase2_plan(manifest,base_config,output,groups,seed=2026):
    """One-factor architecture/method ablations; every entry remains unexecuted."""
    from .augmentation import sensor_permutation
    dataset=Dataset(manifest)
    samples=[s for s in dataset.samples if s["split"] in ("train","validation") and compatible(s,"target")]
    available=len({s["group_id"] for s in samples if s["split"]=="train"})
    if not 1<=groups<=available: raise ValueError("training budget must fit available independent groups")
    base=json.loads(Path(base_config).read_text())
    if base["model"].get("architecture")=="accuracy":
        raise ValueError("phase2 compact-model capacity switches do not apply to the accuracy model; use plan() for controlled scratch/SSL/surrogate comparisons")
    base["model"].update(temporal_bins=8,spatial_grid=8,decoder_blocks=0,task_blocks=0,physics_mode="none")
    base["training"].update(mode="research",stage="target",seed=seed,target_groups=groups,symmetry=[],balance_domains=False)
    variants=[("baseline",{},{}),("output-256",{"output_size":256},{}),("temporal-16",{"temporal_bins":16},{}),("temporal-32",{"temporal_bins":32},{}),
              ("spatial-16",{"spatial_grid":16},{}),("spatial-32",{"spatial_grid":32},{}),
              ("capacity",{"width":32,"embedding":128},{}),("decoder",{"decoder_blocks":1},{}),
              ("task-adapters",{"task_blocks":1},{}),("das",{"physics_mode":"das"},{}),
              ("rapid",{"physics_mode":"rapid"},{}),("both-physics",{"physics_mode":"both"},{}),
              ("symmetry",{},{"symmetry":["r90","mx"]})]
    out=ai_output(output);out.mkdir(parents=True,exist_ok=False);rows=[]
    for name,model_changes,train_changes in variants:
        cfg=json.loads(json.dumps(base));cfg["model"].update(model_changes);cfg["training"].update(train_changes)
        reason=None
        if cfg["model"]["spatial_grid"]>cfg["model"]["output_size"]:reason="spatial grid exceeds output"
        if model_changes.get("physics_mode") and any(not s.get("physics") for s in samples):reason="some specimens lack required physics metadata; do not fabricate it"
        if train_changes.get("symmetry"):
            try:
                for s in samples:
                    for transform in train_changes["symmetry"]:sensor_permutation(s,transform)
            except ValueError as error:reason=str(error)
        path=out/(name+".json");save_json(path,cfg)
        rows.append({"name":name,"executed":False,"eligibility_issue":reason,"config":str(path),
                     "command":f'python -B -m reconstruction_ai train --manifest "{manifest}" --config "{path}" --output "reconstruction_ai/runs/phase2-{name}-seed{seed}"'})
    save_json(out/"phase2-experiments.json",{"runs":rows,"executed":False,
              "controls":"identical target groups/seed/subsets/schedule/holdouts; one factor at a time; run independent seeds before inference",
              "instance_comparison":"evaluate the same checkpoint with components and center modes; choose thresholds on validation only",
              "multifidelity":"use audited domain-restricted configs and full-model transfer or balanced_domains; do not mix observables",
              "magnet_comparison":"existing plan() still prepares scratch/SSL/auxiliary localization comparisons; pretrain matching encoder shapes"})
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--base-config",type=Path,default=Path("reconstruction_ai/configs/future-target.json"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sizes",type=int,nargs="+",default=[100,250,500])
    p.add_argument("--seeds",type=int,nargs="+",default=[2026,2027,2028])
    p.add_argument("--phase2",action="store_true")
    a=p.parse_args()
    rows=phase2_plan(a.manifest,a.base_config,a.output,a.sizes[0],a.seeds[0]) if a.phase2 else plan(a.manifest,a.base_config,a.output,a.sizes,a.seeds)
    print(json.dumps({"planned_runs":len(rows),"executed":False}))
