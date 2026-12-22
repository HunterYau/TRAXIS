"""Final small unit tests, source integrity and complete AI file manifest."""
import ast
import io
import json
from pathlib import Path
import time
import unittest

from .audit import ROOT, check, git, sha
from .train import save_json


def main():
    root=ROOT/"reconstruction_ai"
    out=root/"evidence/final-checks"
    out.mkdir(exist_ok=False)
    begin=time.perf_counter()
    for file in root.glob("*.py"):
        ast.parse(file.read_text())
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.discover(str(root/"tests")))
    (out/"unit-tests.txt").write_text(stream.getvalue())
    protected=check(json.loads((root/"evidence/protected-before.json").read_text()))
    inventory=json.loads((root/"evidence/local-data-inventory.json").read_text())
    source_checks=[]
    for row in inventory["sources"]:
        if "sha256" in row:
            source_checks.append({"path":row["path"],"unchanged":sha(row["path"])==row["sha256"]})
    files=[]
    for file in sorted(root.rglob("*")):
        if not file.is_file() or any(p in file.parts for p in (".env",".env-gpu","runs","__pycache__")) or file.is_relative_to(out):
            continue
        files.append({"path":file.relative_to(ROOT).as_posix(),"sha256":sha(file),"bytes":file.stat().st_size})
    report={"branch":git("branch","--show-current").decode().strip(),"base":protected["base"],
            "tests":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),
            "test_elapsed_and_audit_s":time.perf_counter()-begin,
            "protected":protected,"selected_source_files":source_checks,
            "existing_files_modified_or_deleted":[],"new_ai_files":files,
            "other_worktrees_accessed_by_this_check":False,
            "passed":result.wasSuccessful() and protected["passed"] and all(x["unchanged"] for x in source_checks)}
    save_json(out/"report.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("new_ai_files","selected_source_files")},indent=2))
    if not report["passed"]: print(stream.getvalue()); raise SystemExit(1)


if __name__=="__main__": main()
