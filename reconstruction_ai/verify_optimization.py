"""Bounded correctness/performance audit; fresh evidence tags only."""
import argparse
import io
import json
from pathlib import Path
import time
import unittest
import psutil
import torch

from .audit import ROOT,sha,check,git
from .model import ModelConfig
from .performance import sampled_ram,dataflow_profile,numeric_profile,gpu_profile
from .train import save_json,source_hashes
from .verify_accuracy import profile


def main():
    p=argparse.ArgumentParser();p.add_argument("--tag",required=True);p.add_argument("--gpu-profile",action="store_true")
    p.add_argument("--records",type=int,default=5);p.add_argument("--samples",type=int,default=65537);p.add_argument("--specimens",type=int,default=1)
    a=p.parse_args()
    if not a.tag or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in a.tag):raise ValueError("simple fresh tag required")
    root=ROOT/"reconstruction_ai";out=root/"evidence"/a.tag
    if out.exists():raise FileExistsError("preserve previous evidence")
    prior={str(path.relative_to(root)):sha(path) for path in (root/"evidence").rglob("*") if path.is_file()}
    out.mkdir();runtime=root/"runs"/a.tag
    if runtime.exists():raise FileExistsError("preserve prior runtime artifacts")
    runtime.mkdir();started=time.perf_counter();stream=io.StringIO()
    tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.discover(str(root/"tests")))
    (out/"tests.txt").write_text(stream.getvalue(),encoding="utf-8")
    measured={};profile_error=None
    if tests.wasSuccessful():
        try:
            with sampled_ram() as ram:
                measured["model"]=profile(ModelConfig(architecture="accuracy",accuracy_version=2,output_size=256,accuracy_checkpoint_min_samples=4096))
                measured["numeric"]=numeric_profile()
                if psutil.virtual_memory().available/1024**2>=1536:measured["dataflow"]=dataflow_profile(runtime)
                else:measured["dataflow"]={"executed":False,"reason":"insufficient free RAM"}
                measured["gpu"]=gpu_profile(a.records,a.samples,a.specimens) if a.gpu_profile else {"executed":False,"reason":"GPU probe not requested; current CUDA availability recorded separately","peak_allocated_mib":None,"peak_reserved_mib":None}
            measured["ram"]=ram
        except Exception as error:
            profile_error={"type":type(error).__name__,"message":str(error),"partial_measurements_retained":True}
    protected=check(json.loads((root/"evidence/protected-before.json").read_text()))
    changed=[path for path,digest in prior.items() if sha(root/path)!=digest]
    sources=json.loads((root/"evidence/local-data-inventory.json").read_text())["sources"]
    changed_data=[item["path"] for item in sources if sha(item["path"])!=item["sha256"]]
    report={"base":"4584815","branch":git("branch","--show-current").decode().strip(),"tests":tests.testsRun,"failures":len(tests.failures),"errors":len(tests.errors),
            "skipped":[{"test":str(test),"reason":reason} for test,reason in tests.skipped],"measurements":measured,"elapsed_s":time.perf_counter()-started,
            "protected":protected,"changed_previous_evidence":changed,"inventoried_source_files":len(sources),"changed_inventoried_data":changed_data,
            "source_sha256":source_hashes(),"cuda_build":torch.version.cuda,"cuda_available":torch.cuda.is_available(),"full_training":False,"simulation_invoked":False,
            "accuracy_claim":False,"profile_error":profile_error,"passed":tests.wasSuccessful() and protected["passed"] and not changed and not changed_data and profile_error is None}
    save_json(out/"report.json",report);print(json.dumps({k:v for k,v in report.items() if k!="source_sha256"},indent=2))
    if not report["passed"]:print(stream.getvalue());raise SystemExit(1)


if __name__=="__main__":main()
