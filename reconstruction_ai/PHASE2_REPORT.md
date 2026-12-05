# Reconstruction AI Phase 2

This phase continues `da2739b` on `research/ai-reconstruction-v2` in its existing isolated worktree. All source, documentation, configuration, dependency and evidence changes are inside `reconstruction_ai/`. No full training, new simulation, GPU workload, adaptive measurement-selection development, push or merge was performed. The other Codex worktree was not accessed.

The deliverable is implemented and tested infrastructure, **not a demonstrated accurate physical reconstructor**. Public data eligibility and independent depth supervision remain unresolved scientific gates.

## Implemented methods

**Physics-guided inputs.** `physics.py` implements residual-envelope bistatic DAS and correlation-change/elliptical RAPID maps, each with a separate coverage channel. Original waveforms still enter the encoder. A learned auxiliary convolutional branch fuses the four channels at the spatial seed; maps do not become depth labels. `physics_mode` selects `none`, `das`, `rapid` or `both`, retaining a direct-waveform control.

DAS uses the recorded time origin/sample interval, actual TX/RX coordinates, explicit wave mode, calibrated/reference per-frequency group velocity and a declared packet delay. RAPID uses an explicit time window and shape factor greater than one. Both require legitimate matched healthy baselines and a documented isotropic single-mode path approximation. Constant-signal correlation is rejected. Missing metadata raises by default; an explicit `physics_missing: mask` policy gives unavailable maps zero evidence/coverage and records the reason. Available-zero evidence remains distinguishable from absent coverage. The code never consults unacquired records or labels to build maps. `collate` retains maps when padding different acquired-set sizes.

These are conventional localization approximations, not calibrated depth inversions. See [Sharif Khodaei and Aliabadi](https://doi.org/10.1088/0964-1726/23/7/075007) for DAS/RAPID comparisons and [RAPID correlation/ellipse formulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5457249/). Mode conversion, reflections, anisotropy, uncertain coupling and closely interacting defects can bias their maps. No suitable experimental baseline/velocity metadata was established in this task, so the physics algorithms were checked with analytic known-answer fixtures rather than claimed physically validated.

**Symmetry.** `augmentation.py` implements rotations/reflections of coordinates and `[y,x]` maps with the physical lower-left convention. Sensor automorphisms remap TX/RX identities back to the canonical array; waveform references, availability/acquisition masks and labels follow consistently. Splits and independent IDs stay unchanged. Training applies augmentation after selecting a specimen/subset and transforms label validity as well as values. It never persists variants as new specimens.

The sample must explicitly declare allowed transforms, isotropic response, invariant boundaries, equivalent transducers and an assessment source. Quarter turns need a square plate. Invariant scalar voltage is supported; out-of-plane displacement/velocity requires `observable_component: out_of_plane` and `symmetry.scalar_response: true`. General vector/strain orientation transforms remain unsupported and are refused. Real asymmetric bonding/support/electronics can invalidate these assumptions. Only after an actual eligibility assessment, a sample's metadata can contain:

```json
"symmetry": {
  "allowed": ["r90", "mx"],
  "isotropic": true,
  "boundary_invariant": true,
  "sensor_equivalent": true,
  "source": "replace with the actual eligibility record"
}
```

**Multi-fidelity/domain learning.** `fidelity.py` and the training extensions support domain-restricted stages, separate training-only normalization, equal-domain then task/group/record sampling, full-model compatible-domain initialization, and optional initial encoder freezing. Genuine material-loss domains need audited fidelity level/source and a common compatibility group with the same physical observable. Compatibility labels are declarations to substantiate, not proof supplied by a string comparison. Source and target held-out specimen/geometry lineage cannot overlap. Fine-tuning starts a fresh optimizer and refits only its selected target training scales.

The exact sample keys are `fidelity.level`, `fidelity.compatibility_group` and `fidelity.source`. Use real domain names in training `domains`; use separate low/high configs with the same model and `--init-model path/to/source.pt` for a sequential comparison. `balance_domains: true` selects the joint alternative. Keep the source pretraining/validation groups disjoint from target holdouts, and retain a target-only control with the same genuine-data budget.

Magnet SSL/localization comparisons remain available. `pretrain_kinds` defaults to `surrogate`; other explicitly selected sources retain their actual kinds, units and provenance. They cannot become thinning labels. Joint source pretraining refuses mixed observables. Encoder-only cross-observable representation transfer remains an explicit experiment, not an assertion of interchangeable physics or beneficial transfer.

**Offline active learning.** `active_learning.py` ranks future independent design configurations using training coverage, jointly varied depth/diameter, defect count/edge gap, optional supplied location mean/spread, validation deficiencies and available model uncertainty. Scores, selected configurations, weights and missing-UQ flags are saved. Geometry descriptors and ranking weights are heuristics, not a proven acquisition optimum. Location coverage is disabled explicitly if coordinates are unavailable.

`validation_deficiencies` refuses test/calibration metrics. `uncertainty_from_pool` uses only existing independent unlabeled `pool` scans, frozen model scales and acquired measurements; it rejects test data and training/selection groups. A genuinely unmeasured proposed configuration has no waveform-derived uncertainty unless a legitimate existing pilot is linked. The framework recommends data to collect later: it cannot launch simulations, provision pods, or rank PZT measurement actions.

## Architecture and instance extraction

`ModelConfig` now exposes `temporal_bins` (1–128), `spatial_grid` (8/16/32), width/embedding/heads/dropout, output grid, extra residual decoder blocks and separate task feature adapters. Defaults retain Phase 1 layer names/shapes and predictions. Larger pooling/query grids offer controlled capacity comparisons, not an established accuracy gain; increasing bins cannot recover information already lost upstream. No pretrained external backbone or seismic weights were added.

Task adapters separate occupancy, conditional depth and center features after the shared decoder. The occupancy/Beta mixture still derives physically bounded expected loss, remaining thickness and variance consistently. Optional encoder gradient-cosine diagnostics expose task conflicts; neither the adapters nor these diagnostics prove that interference is solved.

`instances.py` uses center peaks, physical-distance seed suppression and multi-source geodesic propagation inside the predicted footprint. It preserves all unseeded footprint components. This can split a touching footprint when meaningful separate centers exist. It can also oversplit or fail when centers are unreliable. A declared 64-seed safety guard raises rather than silently dropping detections. Explicit `instance_id` ground truth is supported; otherwise true instance metrics remain footprint-component metrics, labeled as such. There is no claim that touching defects can be identified from union masks alone.

Output-resolution comparisons use a common label grid at least as fine as every model. `grids.py` repeats each predicted cell exactly onto integer subcells, preserving all reference labels and the coarse model's cell-constant assumption. It does not interpolate finer information or silently coarsen truth/uncertainty. Native/reference grids are recorded. A 128/256 comparison therefore requires a common reference of at least 256, or finer compatible integer refinement.

## Conversion and reliable continuation

`ingest.py` provides explicit bounded selectors for numeric NPY/NPZ/MAT and optional HDF5/MAT v7.3 data. Every source has SHA-256, explicit variable/axis indices and reviewed channel metadata. Time/units/pair mappings, baseline semantics, masks and labels are not guessed. Numeric source values and source files are preserved. Ingestion mappings can remain in the AI area while using a declared read-only project `source_root`; other worktrees are rejected. MATLAB structs/Julia objects/pickle/rendered wavefields require separately reviewed numeric extraction and are not executed.

`configs/public-ingestion-profiles.json` supplies source-specific checklists for CFRP magnets, cracked aluminum, full-field thinning, COQTEL and MINC. It does not pretend that archive field layouts, licenses or complete labels have been audited. `strain` is a distinct observable. No new public dataset was downloaded or accepted for quantitative training. The optional 3.2-MB `h5py==3.16.0` wheel was installed without dependencies **only** into the AI environment; its module path and unchanged core dependency versions are recorded. Shared requirements and installed core packages were not changed.

Exact-resume checkpoints now include model/optimizer, StepLR/scaler where enabled, CPU/CUDA torch RNGs, Python/NumPy RNGs, subset/augmentation sampler state, SSL mask RNG and decoder, selected training IDs, normalization, history, best score and early-stopping counter. Files publish atomically after a complete write, without replacing older artifacts. Interrupted writes do not leave a corrupt final-name checkpoint. `--resume` writes a new run segment and checks the same planned training/model configuration, code/manifest fingerprints and scales. Resource bounds may change. A completed/early-stopped checkpoint does not silently restart. Legacy Phase 1 checkpoints still load for inference/transfer, but cannot provide states they never saved.

CPU deterministic continuation was checked against uninterrupted controls with dropout, augmentation, scheduler, task-gradient diagnostics, SSL masking and decoder updates. Parameters, optimizer tensors, relevant RNG states, specimen/subset sequence, losses, learning rates and early-stop counters matched exactly. This does not certify CUDA/AMP or cross-version/hardware equivalence. Process-crash recovery resumes the last fully published checkpoint; unsaved work cannot be recovered.

Evaluation now flushes each completed case row rather than holding all metrics until the end. Failures retain those rows and a machine-readable failure receipt. Aggregation rejects incomplete evaluations. Non-material-loss examples and explicitly excluded domains are recorded as exclusions; genuine unfavorable outcomes are not filtered by performance. Model/method settings, physics validity, thresholds, domains, grids, seeds and measurement subsets accompany results.

## Tests and observed resources

Final evidence: `evidence/phase2-final-v4/report.json` and `unit-tests.txt`. **All 52 tests passed, with zero failures, errors or skips**, covering Phase 1 regressions and Phase 2 additions. The final verification took about **12.88 seconds**. Earlier check directories are preserved, including the initial mixed-surrogate validation-reporting failure and the then-skipped optional HDF5 check. Successful software fixtures must not rank reconstruction methods or be reported as physical accuracy.

Known-answer checks cover DAS amplitude/coverage and RAPID correlation/ellipse behavior, hidden-NaN masking and missing metadata, symmetry coordinate/map/action/mask alignment, unsupported transformations, 8/16/32 spatial grids, 128/256 outputs, gradients, map batching, common-grid cell projection, center separation, multi-fidelity exclusions/transfers/scales, active-pool/test isolation, numeric MAT/NPZ/HDF5 conversion, atomic publication and incomplete-evaluation retention. A retained Phase 1 checkpoint reproduces its recorded predictions within the stated numerical tolerance. The tiny training controls use only random plumbing data; no individual training call exceeds three planned updates in the final suite.

The actual-length profile reads two archived numerical voltage traces of 65,537 samples each without truncation/downsampling, with finite forward/backward gradients and zero optimizer updates. It exercises the waveform encoder only. The final invocation took about **0.031 seconds forward and 0.095 seconds backward**; sampled process RSS was about **408 MiB before, 435 MiB after forward, and 441 MiB after backward**. About **4,620 MiB RAM** was available before it ran. Missing sensor geometry and a matched healthy baseline prevent treating this file as a validated full reconstruction/physics-map case. Normalization is profile-only and never enters training statistics. These are single CPU debugging observations, not production throughput, peak-memory or GPU-fit claims.

## Files and future procedure

Modified: `model.py`, `train.py`, `data.py`, `adapters.py`, `metrics.py`, `evaluate.py`, `aggregate.py`, `plan.py`, `__main__.py`, `README.md`, `DEVELOPMENT_REPORT.md`, `DATASETS.md`.

Added: `physics.py`, `augmentation.py`, `fidelity.py`, `grids.py`, `instances.py`, `active_learning.py`, `ingest.py`, `profiling.py`, `verify_phase2.py`, `tests/test_phase2.py`, two metadata/checklist JSONs, `requirements-optional.txt`, this report and new tagged evidence directories. No pre-existing result, dataset or protected source was deleted or replaced.

Before research training:

1. Qualify waveform/label/channel/time/observable mappings and freeze independent specimen/geometry splits. Preserve real physical plate IDs even for within-plate source configuration studies; configurations are not independent plates. Do not rename shared geometry across fidelities or augmentation to bypass splitting.
2. Supply actual physics calibration and symmetry/fidelity eligibility records, or keep those methods disabled. The blank `physics-example.json` intentionally cannot validate a dataset.
3. Use `plan --phase2` for one-factor temporal/spatial/capacity/decoder/task/physics/symmetry ablations, and the original plan for matched scratch/magnet comparisons. Select compatible domain stages explicitly for low-fidelity pretraining and high-fidelity fine-tuning. All generated commands are unexecuted plans.
4. Keep target groups, seeds, subsets, loss grid, update/selection budgets and test rules matched. Compare instance extraction using the same checkpoint. Choose method settings and thresholds on validation, calibrate on separate groups, and report each independent test plate.
5. Profile actual trace lengths and all ensemble passes on currently available RAM/VRAM before scaling. The two-record CPU profile does not establish fit for a 100-record full-length batch on an 8-GB GPU. No Runpod resources were accessed or changed.
6. Follow README commands for explicit continuation, conversion, evaluation, recommendations and fresh-tag verification. Do not execute research-scale examples until data and compute are deliberately prepared.

The remaining research questions are quantitative depth identifiability, negative transfer, sparse/nearby multi-defect accuracy, true calibration, conditional-distribution adequacy and sim-to-real generalization. This phase makes those comparisons runnable; it does not settle them.

## Protection

The repeated audit verifies all **1,389 original protected files**, including existing simulation/adaptive code and shared requirements, remain byte-identical. All 22 previously inventoried sources and historical evidence files remain unchanged. Core package versions match Phase 1; optional HDF5 lives only in the AI environment. No protected imports or changes outside `reconstruction_ai/` were found. No simulation was invoked, and no simulation performance regression measurement is claimed.
