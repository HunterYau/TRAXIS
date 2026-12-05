"""Small CPU-only verification, at most seven optimizer updates in total."""
from dataclasses import replace
import argparse
import importlib.metadata
import io
import json
from pathlib import Path
import shutil
import time
import unittest

import psutil
import torch

from .audit import ROOT, check, sha
from .aggregate import aggregate
from .data import Dataset, get_scale
from .evaluate import evaluate_run, plot_learning
from .fixtures import make_fixture
from .model import ModelConfig, Reconstructor
from .train import TrainConfig, load_checkpoint, save_json, train


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tag",default="verification")
    tag=parser.parse_args().tag
    if not tag or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in tag):
        raise ValueError("simple run tag required")
    evidence=ROOT/"reconstruction_ai/evidence"/tag
    output=ROOT/"reconstruction_ai/runs"/tag
    if output.exists():
        raise FileExistsError("preserve earlier verification; rename its AI run directory explicitly")
    output.mkdir(parents=True)
    evidence.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    available=psutil.virtual_memory().available/1024**2
    if available<1536: raise MemoryError("need at least 1.5 GiB currently free RAM for verification")
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(ROOT/"reconstruction_ai/tests"))
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (output/"unit-tests.txt").write_text(stream.getvalue())
    test_result={"tests":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),
                 "passed":result.wasSuccessful(),"log":str((output/"unit-tests.txt").relative_to(ROOT))}
    save_json(evidence/"unit-tests.json",test_result)
    if not result.wasSuccessful():
        print(stream.getvalue()); raise RuntimeError("unit checks failed")
    manifest=make_fixture(output/"fixture")
    cfg=ModelConfig(output_size=16,width=4,embedding=16,heads=2,dropout=.1)
    config=TrainConfig(max_steps=2,min_measurements=5,max_measurements=6,validation_budget=5,max_rss_mib=1536,max_seconds=60)
    summaries={}
    _,summaries["scratch"]=train(manifest,output/"scratch",cfg,config)
    for stage in ("ssl","surrogate"):
        _,summaries[stage]=train(manifest,output/stage,cfg,replace(config,stage=stage,max_steps=1))
        _,summaries[stage+"_target"]=train(manifest,output/(stage+"-target"),cfg,replace(config,max_steps=1),output/stage/"last.pt")
    for name in ("scratch","ssl","surrogate","ssl-target","surrogate-target"):
        plot_learning(output/name)
    checkpoint=output/"scratch/last.pt"
    evaluate_run(manifest,[checkpoint],output/"calibration",split="uncertainty_calibration",budgets=(5,"full"),seeds=(11,))
    rows=evaluate_run(manifest,[checkpoint],output/"evaluation",budgets=(5,"full"),seeds=(11,),
                      calibration_path=output/"calibration/calibration.json")
    aggregate([("fixture",output/"evaluation")],output/"aggregate")
    # Different epoch counts above test plumbing only; they must never rank transfer.
    data=Dataset(manifest); sample=data.select("test")[0]
    model,metadata=load_checkpoint(checkpoint)
    obs=data.observe(sample,data.indices(sample,5,11),get_scale(metadata["scales"],sample))
    with torch.no_grad():
        before=model(obs)["depth_mm"]
        after=load_checkpoint(checkpoint)[0](obs)["depth_mm"]
    torch.testing.assert_close(before,after,rtol=0,atol=0)
    # Explicit shape/resource probes: no optimizer updates and no real data.
    torch.set_num_threads(1)
    full_model=Reconstructor(ModelConfig(output_size=128)).eval()
    probe={k:(v.repeat(1,100//v.shape[1],*([1]*(v.ndim-2))) if k in ("signals","context","observed") else v)
           for k,v in obs.items()}
    # This is a tensor throughput probe, not 100 independent acquisitions.
    with torch.no_grad():
        begin=time.perf_counter(); value=full_model(probe); latency=time.perf_counter()-begin
    self_check=check(json.loads((ROOT/"reconstruction_ai/evidence/protected-before.json").read_text()))
    save_json(evidence/"protected-after.json",self_check)
    if not self_check["passed"]: raise RuntimeError("simulation protection check failed")
    summary={"purpose":"software plumbing only; random waveforms have no physical relationship to fixture labels",
             "full_training_run":False,"simulation_invoked":False,"adaptive_selection_modified":False,
             "optimizer_updates":1+sum(x["updates"] for x in summaries.values()),
             "unit_tests":test_result,"small_runs":summaries,"evaluation_rows":len(rows),
             "checkpoint_roundtrip_identical":True,"initial_available_ram_mib":available,
             "elapsed_s":time.perf_counter()-start,"torch":str(torch.__version__),
             "packages":{p:importlib.metadata.version(p) for p in ("numpy","scipy","torch","psutil","matplotlib")},
             "cpu_probe":{"parameters":sum(p.numel() for p in full_model.parameters()),"record_tensor_count":probe["signals"].shape[1],
                          "n_time":128,"output_shape":list(value["depth_mm"].shape),"single_forward_s":latency,
                          "process_rss_mib":psutil.Process().memory_info().rss/1024**2},
             "calibration_status":"one fixture group gives vacuous [0,h] intervals; physical calibration unvalidated",
             "accuracy_claim":"none", "checkpoint_sha256":sha(checkpoint)}
    save_json(evidence/"verification.json",summary)
    for source,name in ((output/"scratch/learning-curve.png","fixture-learning-curve.png"),
                        (output/"evaluation/case-0000-budget-5-seed-11.png","fixture-reconstruction.png"),
                        (output/"evaluation/measurement-curve.png","fixture-measurement-curve.png")):
        shutil.copyfile(source,evidence/name)
    print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
