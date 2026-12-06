"""Bounded final refinement tests, representative profiling and immutable evidence."""
import argparse
import io
import json
from pathlib import Path
import time
import unittest

import torch
from .audit import ROOT,check,git,sha
from .model import ModelConfig
from .train import save_json,source_hashes
from .verify_accuracy import profile


def main():
    p=argparse.ArgumentParser();p.add_argument("--tag",required=True);p.add_argument("--profile-only",action="store_true");a=p.parse_args()
    if not a.tag or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in a.tag):raise ValueError("simple fresh tag required")
    root=ROOT/"reconstruction_ai";out=root/"evidence"/a.tag
    if out.exists():raise FileExistsError("preserve prior evidence")
    previous={str(path.relative_to(root)):sha(path) for path in (root/"evidence").rglob("*") if path.is_file()}
    out.mkdir();started=time.perf_counter()
    cfg=ModelConfig(architecture="accuracy",accuracy_version=1,output_size=256)
    if a.profile_only:
        measured=profile(cfg);save_json(out/"profile.json",measured);print(json.dumps(measured,indent=2));return
    stream=io.StringIO();suite=unittest.defaultTestLoader.discover(str(root/"tests"))
    tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/"tests.txt").write_text(stream.getvalue(),encoding="utf-8")
    measured=profile(cfg) if tests.wasSuccessful() else {"executed":False,"reason":"tests failed"}
    protected=check(json.loads((root/"evidence/protected-before.json").read_text()))
    changed=[path for path,digest in previous.items() if sha(root/path)!=digest]
    sources=json.loads((root/"evidence/local-data-inventory.json").read_text())["sources"]
    changed_data=[item["path"] for item in sources if sha(item["path"])!=item["sha256"]]
    report={"base":"d93b25b","branch":git("branch","--show-current").decode().strip(),"tests":tests.testsRun,
            "failures":len(tests.failures),"errors":len(tests.errors),"skipped":[{"test":str(x),"reason":reason} for x,reason in tests.skipped],
            "profile":measured,"elapsed_s":time.perf_counter()-started,"protected":protected,
            "changed_previous_evidence":changed,"inventoried_source_files":len(sources),"changed_inventoried_data":changed_data,
            "source_sha256":source_hashes(),"cuda_build":torch.version.cuda,"cuda_available":torch.cuda.is_available(),
            "full_training":False,"simulation_invoked":False,"accuracy_claim":False,
            "passed":tests.wasSuccessful() and protected["passed"] and not changed and not changed_data}
    save_json(out/"report.json",report);print(json.dumps({k:v for k,v in report.items() if k!="source_sha256"},indent=2))
    if not report["passed"]:print(stream.getvalue());raise SystemExit(1)


if __name__=="__main__":main()
