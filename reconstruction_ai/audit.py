"""Read-only integrity audit of every pre-existing tracked file."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
BASE = "54a25d9d12216871bba2a4ec1c1cecec3814b226"


def git(*args):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}",
         "-c", f"safe.directory={ROOT.parent.parent.as_posix()}", *args], cwd=ROOT)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def snapshot():
    entries = git("ls-tree", "-rz", BASE).split(b"\0")
    result = {}
    for entry in filter(None, entries):
        meta, name = entry.split(b"\t", 1)
        name = name.decode("utf-8")
        result[name] = {"tree_entry": meta.decode(), "sha256": sha(ROOT / name)}
    return {"base": BASE, "files": result}


def check(before):
    now = snapshot()
    changed = [p for p, v in before["files"].items() if now["files"].get(p) != v]
    # Include committed changes, index changes and untracked files, even ignored
    # files outside the AI allowlist. Existing outputs live in other worktrees.
    names = set(git("diff", "--name-only", BASE).decode().splitlines())
    names.update(x.decode() for x in git("ls-files", "--others", "-z").split(b"\0") if x)
    outside = sorted(p for p in names if not p.startswith("reconstruction_ai/"))
    imports = []
    for p in (ROOT / "reconstruction_ai").rglob("*.py"):
        if any(x in p.parts for x in (".env", ".env-gpu", "runs", "data")):
            continue
        import ast
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            modules = ([node.module or ""] if isinstance(node, ast.ImportFrom) else
                       [a.name for a in node.names] if isinstance(node, ast.Import) else [])
            if any(x == "traxis" or x.startswith("traxis.") for x in modules):
                imports.append(str(p.relative_to(ROOT)))
    return {"base": BASE, "protected_files": len(now["files"]),
            "changed_protected_files": changed, "outside_allowlist": outside,
            "simulation_imports": imports, "passed": not (changed or outside or imports),
            "simulation_runtime_regression_measured": False}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["snapshot", "check"])
    p.add_argument("--path", type=Path, default=ROOT / "reconstruction_ai/evidence/protected-before.json")
    a = p.parse_args()
    if a.mode == "snapshot":
        a.path.parent.mkdir(parents=True, exist_ok=True)
        with a.path.open("x", encoding="utf-8") as f:
            json.dump(snapshot(), f, indent=2)
    else:
        result = check(json.loads(a.path.read_text()))
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 1)
