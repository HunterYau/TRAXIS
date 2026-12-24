"""Result files of the dataset-preparation steps."""
import json
from pathlib import Path

RES = Path('docs/research-results/dsm/dataset_prep')


def dump(name, obj): RES.mkdir(parents=True, exist_ok=True); (RES/name).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)), encoding='utf-8')
