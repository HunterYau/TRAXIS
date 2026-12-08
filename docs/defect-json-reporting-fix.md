# Completed-run JSON report recovery

The H100 run from `0928501` completed both 350-us propagations. The final
aggregate report then failed with `TypeError: Object of type bool is not JSON
serializable`. This was a NumPy boolean nested inside a threshold result;
NumPy 2.5 names its scalar class `bool`, distinct from Python's built-in bool.
Individual comparison reports used a different serializer and had succeeded.

The atomic JSON writer in `examples/defect_h100_study.py` now explicitly converts
NumPy boolean and integer scalars, and floating scalars up to FP64, to their
equivalent JSON numeric/boolean types. Unsupported objects are still rejected.
`allow_nan=False` remains. No metrics are stringified or normalized, and an
invalid new report cannot replace a valid existing report.

Three new tests reproduce nested NumPy thresholds, verify numeric/FP64 value
preservation, reject nonfinite values without overwriting the prior file, and
reject unknown objects. The expanded local regression suite passed **97 tests**.
The new integrity module's **15 tests** also passed on the destination.

Only the reporting source and its tests were updated on the pod, after retaining
copies of both original files and the failure log. Recovery used the existing
`--postprocess` entry point. Both completed physical archives were preserved;
no propagation, stability screening, mesh change or integration change was
performed. The recovered `all-results.json` and `all-results.txt` were verified
to exist on the destination. Scientific rendering follows independently.

The large measured coarse/fine waveform discrepancies are real outputs of this
study, not repaired by this serialization change. The existing 1% acceptance
rule remains; the study fails that rule and schedules no additional simulation.
Full-plate temporal and spatial accuracy are not established by a stable run.

The refreshed offline archive is `outputs/runpod-transfer/vram-004`. Previous
archives remain unchanged. The exact physical-run source bundle remains vram-003;
the recording of this reporting-only patch accompanies the destination results
as `postprocessing-json-fix.json`.
