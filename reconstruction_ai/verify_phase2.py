"""Reproducible small Phase 2 tests, profile and protected-file audit."""
import argparse
import importlib.metadata
import importlib.util
import io
import json
from pathlib import Path
import time
import unittest

from .audit import ROOT,check,git,sha
from .profiling import profile_actual
from .train import save_json,source_hashes


def main():
    p=argparse.ArgumentParser();p.add_argument("--tag",default="phase2-final");a=p.parse_args()
    if not a.tag or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in a.tag):raise ValueError("simple fresh tag required")
    root=ROOT/"reconstruction_ai";out=root/"evidence"/a.tag
    if out.exists():raise FileExistsError("preserve earlier verification evidence")
    old={str(f.relative_to(root)):sha(f) for f in (root/"evidence").rglob("*") if f.is_file()}
    out.mkdir(parents=True);start=time.perf_counter()
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.discover(str(root/"tests"))
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/"unit-tests.txt").write_text(stream.getvalue())
    profile=profile_actual()
    integrity=check(json.loads((root/"evidence/protected-before.json").read_text()))
    previous=[name for name,digest in old.items() if sha(root/name)!=digest]
    selected=json.loads((root/"evidence/local-data-inventory.json").read_text())["sources"]
    changed_sources=[s["path"] for s in selected if "sha256" in s and sha(s["path"])!=s["sha256"]]
    changes=git("diff","--name-status","da2739b").decode().splitlines()
    untracked=[n for n in git("ls-files","--others","--exclude-standard").decode().splitlines()]
    versions={name:importlib.metadata.version(name) for name in ("torch","numpy","scipy","psutil","matplotlib")}
    phase1=json.loads((root/"evidence/verification-v3/verification.json").read_text())["packages"]
    same_versions=versions==phase1
    report={"phase2_base":"da2739b","branch":git("branch","--show-current").decode().strip(),
            "tests":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),
            "skipped":[{"test":str(test),"reason":reason} for test,reason in result.skipped],
            "software":versions,"shared_dependency_versions_match_phase1":same_versions,
            "optional_hdf5":importlib.metadata.version("h5py") if importlib.util.find_spec("h5py") else None,
            "optional_hdf5_module":importlib.util.find_spec("h5py").origin if importlib.util.find_spec("h5py") else None,
            "elapsed_s":time.perf_counter()-start,"source_sha256":source_hashes(),"profile":profile,
            "protected":integrity,"changed_previous_evidence":previous,"changed_selected_sources":changed_sources,
            "diff":changes,"new_paths":untracked,"full_training":False,"new_simulations":False,"gpu_used":False,
            "passed":result.wasSuccessful() and integrity["passed"] and not previous and not changed_sources and same_versions}
    save_json(out/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("source_sha256","diff","new_paths")},indent=2))
    if not report["passed"]: print(stream.getvalue());raise SystemExit(1)


if __name__=="__main__":main()
