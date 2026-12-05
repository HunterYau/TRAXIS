"""Create an AI-only interpreter without installing into the simulation venv.

For this verification, reuse installed packages read-only through a local PTH.
For independent future installations, use requirements.txt in a fresh venv.
"""
import json
from pathlib import Path
import site
import sys
import venv

root = Path(__file__).resolve().parent
destination = root / ".env"
if destination.exists():
    raise FileExistsError("AI environment already exists")
packages = [p for p in site.getsitepackages() if Path(p).is_dir() and "site-packages" in p]
venv.EnvBuilder(with_pip=False).create(destination)
site_dir = destination / "Lib/site-packages"
(site_dir / "readonly-existing-packages.pth").write_text("\n".join(packages)+"\n", encoding="utf-8")
print(json.dumps({"ai_interpreter":str(destination/"Scripts/python.exe"),"readonly_package_roots":packages,
                  "shared_dependencies_modified":False,"source_interpreter":sys.executable}))
