# Own glue thickness for every PZT: split the finished plates

All plates are made with 30 um glue. This step splits the signals of every finished plate into S0 and A0 parts, once per plate. Afterwards any set of 8 thicknesses (10-60 um) is applied in under a second. Method and errors: `docs/dsm-glue-protocol.md` (method M2; use only M2).
**No plate file is changed.** The parts go to a new folder `glue_parts` next to `plates` (1.7 MB per plate). Keep the folders `fits` and `walls`: this step needs them.

Needs: the finished dataset folder (`plates`, `fits`, `walls`, `tables`, `shared`) and the Python environment of the first copy (`dataset510\venv`). Start only when no plates are being made any more: both use all processor cores.

```powershell
# 1. a SEPARATE copy of the code, next to the first one (do not touch the first copy)
git clone -c core.longpaths=true --single-branch --branch research/glue-table https://github.com/HunterYau/TRAXIS.git traxis-glue
cd traxis-glue
$py = "<folder of the first copy>\dataset510\venv\Scripts\python.exe"
$data = "<dataset folder>"

# 2. test five plates; must end with ALL PASS
& $py -m examples.dsm_glue_tool check --data $data --only F001,F002,F291,F292,F442

# 3. all plates; the same command continues after a stop
& $py -m examples.dsm_glue_tool split-all --data $data --workers 8
```

- Time, one process: about 6 s for one recess, 25-35 s for two (measured on the first computer). It uses fewer processes than asked for if RAM is short: 2 GB each, and 3 GB always stay free.
- Every plate is checked: the parts must add up to the spectra stored in the plate file within 1e-5. A plate that fails is listed as `NOT DONE` and gets no parts file; the others go on. All results are in `glue_parts\split_log.jsonl`.
- `No such file ... scattering\D..._d....npz`, `fits\...` or a wall file: that plate was made with a table, fit or wall that is not in the folder given. Other folders: `--plates`, `--fits`, `--walls`, `--out`.

Use in Python: `G = Glue(r'<dataset folder>\shared\healthy_response.npz')`, `a = G.adjust(plate_file, parts_file, {'P1': 15., ..., 'P8': 47.})`, `healthy, defect = G.signals(a)`; the thicknesses are saved in `a['glue_um']`.
