# TRAXIS reconstruction AI v2

The accuracy model is selected with `architecture: accuracy` and `configs/accuracy-target.json`. Current `accuracy_version: 2` corrects physical timing/STFT alignment and pooling SSL, and adds bounded caching, true specimen batches, ordered CPU workers, optional CUDA prefetch, periodic recovery and GPU evaluation to the existing 4,770,897-parameter architecture. The original `architecture: baseline` and older accuracy checkpoint modes remain. See [OPTIMIZATION_REPORT.md](OPTIMIZATION_REPORT.md) for current tests, measured CPU profiles, H100 configurations and unverified GPU limits; [REFINEMENT_REPORT.md](REFINEMENT_REPORT.md) and [ACCURACY_REPORT.md](ACCURACY_REPORT.md) preserve the preceding design/data/calibration rationale. Research configurations remain **unexecuted templates**, not selected schedules or reconstruction-accuracy claims.

This is an independent, runnable reconstruction subsystem prepared for later research training. **No reconstruction-accuracy result is established.** The executed checks use tiny random fixtures with no physical connection between waveform and defect. No full training, new simulation, adaptive-selection development, or GPU workload was run.

Development branch: `research/ai-reconstruction-v2`, based on `research/defect-unified-transient` at `54a25d9d12216871bba2a4ec1c1cecec3814b226`. Worktree: `.worktrees/ai-reconstruction-v2`. The original checkout stays on `research/mor-broadband-comparison`. No other worktree is needed for these commands.

## Scope and protection

All reconstruction changes, configurations, tests, environments, documentation, fixtures and results live in `reconstruction_ai/`. The original 1,389 files predating this package remain protected, including old `traxis` reconstruction used by shared experiment/policy workflows. Phase 2 changes only this new AI package; historical evidence and raw data remain read-only. This package never imports `traxis`, runs a simulator, calls an adaptive selector, or changes shared requirements or packaging. Runtime writers reject destinations outside this package.

`evidence/protected-before.json` records raw-file SHA-256 and base tree entries for **1,389 pre-existing files**. `python -B -m reconstruction_ai.audit check` checks their bytes, all changed/untracked paths against the AI allowlist, and source imports. The successful verification snapshot is in `evidence/verification-v2/protected-after.json`; later final evidence is recorded separately. This is a content-integrity check, not a measured simulation performance regression. No simulation benchmark was rerun.

## Compact baseline and common inference contract

Shared evaluation now reports detected-defect depth from `conditional_depth_mm`; `depth_mm` is the probability-weighted expected material-loss map. These are different quantitative statistics. New boundary, physical-depth/thickness and probability-calibration metrics, plus disjoint calibration-pool instructions, are documented in the accuracy report. Historical reports retain their original metric definitions.

The compact model uses residual 1D convolutions on current and matched-baseline residual waveforms and an explicit amplitude branch. `temporal_bins` retains configurable timing detail (default 8). Sensor coordinates, frequency, sample interval, time origin, plate width/height/thickness and baseline availability provide measurement context. `spatial_grid` selects 8×8, 16×16 or 32×32 spatial queries over unordered acquired records. Cross-attention scales with the number of spatial queries times acquired records, avoiding full record self-attention. Width, embedding, output grid, additional `decoder_blocks` and independent `task_blocks` are configurable. Defaults preserve the Phase 1 state-dictionary layout. A masked mean-pooling alternative remains available.

There are separate true-defect center and surrogate-location heads. A footprint probability and conditional Beta depth distribution form a bounded material-loss mixture. Its mean is `P(defect) * E[depth | defect]`; remaining thickness and variance are derived from the same distribution. This keeps depth and footprint associated spatially and permits any number of separated components, including zero. The mean remains soft; no hard footprint gate hides depth uncertainty. Components yield centroid, footprint area, equivalent diameter, and spatially associated mean/maximum depth. Mean depth is the statistic used for matched-instance depth error.

Touching holes can merge on a finite grid. Evaluation now optionally uses center-seeded geodesic separation inside the footprint, with a declared center threshold and physical minimum seed separation. Unseeded footprint components remain detections. Explicit `instance_id` labels allow touching true defects to remain distinct; without them, true instance counts still come from connected components and are identified as such in metrics. Center seeds cannot recover missing footprint or unavailable true instance identity. Equivalent diameter is not a fitted circular-hole diameter for irregular damage. The center head is supervised only where its own labels exist.

This is a fresh PyTorch implementation, with no imported external code or pretrained weights. [Set Transformer](https://github.com/juho-lee/set_transformer) motivates order-invariant aggregation; [OpenFWI/InversionNet](https://github.com/lanl/OpenFWI) motivates waveform-to-property decoding. Neither supplies a verified matching PZT checkpoint. [WaveDL](https://github.com/ductho-le/WaveDL) is a useful framework reference, but its published demonstration concerns finite-dimensional dispersion inversion rather than this multi-defect map contract. Adding that dependency would not establish transferable depth prediction.

```python
from reconstruction_ai.data import Dataset, get_scale
from reconstruction_ai.train import load_checkpoint
from reconstruction_ai.uncertainty import predict
from reconstruction_ai.physics import attach_physics
from reconstruction_ai.accuracy_context import attach_accuracy_context

data = Dataset("reconstruction_ai/data/accepted/manifest.json")
model, checkpoint = load_checkpoint("reconstruction_ai/runs/target/best-000100.pt")
sample = data.select("test")[0]
indices = data.indices(sample, count=25, seed=11)
observed = data.observe(sample, indices, get_scale(checkpoint["scales"], sample))
observed, physics_status = attach_physics(observed, sample, model.config)
observed = attach_accuracy_context(observed, sample, model.config)
maps = predict([model], observed)  # no labels or simulations
```

Inference accepts `signals[B,M,2,T]`, `context[B,M,11]`, Boolean `observed[B,M]`, and `thickness_mm[B]`. Padding is masked before convolution, amplitude computation, and attention; hidden NaNs cannot leak. An empty observed mask returns a finite learned prior through a null token. `Dataset.observe` requires at least one acquired record and opens only the chosen records and their legitimate matched baselines, never labels or unacquired channels. `collate` pads acquired sets of a common trace length. Variable lengths must be batched separately; there is no silent resampling, truncation, or invented baseline.

## Data contract

Schema 2 is JSON metadata plus one NPY per waveform/baseline, with SHA-256 references. This deliberately avoids decompressing a full-scan NPZ during sparse inference. See `fixtures.py` for a small complete example and `data.py` for validation. `convert-bank` reads a bounded existing schema-1 bank into a new AI bundle without importing protected modules or changing its source. Combine converted samples into a new manifest only after assigning globally namespaced specimen and geometry IDs.

Each sample records independent `group_id` (physical plate or independent simulated configuration), `geometry_id` (all repeats/symmetry variants of an underlying geometry), split, source/license, material, domain, observable, validation status, physical dimensions, sensor positions, exact uniform sampling grid, and unique directed TX/RX/frequency records. Do not infer reciprocity or count repeated scans as independent specimens. Same specimen, geometry, or byte-identical raw recording cannot cross splits. A healthy reference may legitimately be shared; its specimen identity and acquisition conditions belong in provenance. Missing material constants and uncertain coupling remain explicit data limitations.

Maps use `[y,x]`, row zero at the lower physical y edge, and cell centers uniformly spanning the declared plate. Supported model sizes are 16–512 powers of two. For output-resolution ablations, labels stay on a common reference grid at least as fine as all compared outputs. Integer refinement repeats predicted cells, including their probability/distribution parameters; it never coarsens ground truth or invents finer predicted detail. Native/reference grids are recorded. Coarsening predictions/uncertainty onto a less-fine reference is rejected. Waveform amplitudes are normalized in float64 with training-only RMS, then converted explicitly to float32; raw files retain original precision. No phase/time alignment, per-trace peak scaling, or observable conversion is implicit. AMP is an explicit CUDA-only option, not used in these checks. Domain/observable scales are frozen in checkpoints. An unseen domain requires deliberate calibration/adaptation.

Each label task has independent `value` and Boolean `valid` maps. Missing labels can contain NaNs outside the validity mask. Location-only data do not supply footprints or zero depths. A regional average depth must not be broadcast to every pixel. Magnet/contact-load labels use `surrogate_center`, never material-loss footprint or depth. The source manifest must establish waveform/label correspondence; hashes detect changed files, not semantically misassigned specimens. Manually check several source cases and coordinate conventions before accepting a dataset.

## Training methods

* Target-only supervised training anchors quantitative performance. Masked BCE learns known footprint/location labels; a balanced regional Smooth L1 loss learns expected material loss, and a positive-depth Beta likelihood learns conditional spread. Task losses average only over known labels. Foreground and healthy-region losses are balanced separately.
* Task strata, independent groups, and then recordings are sampled hierarchically. Abundant repeats or localization-only cases cannot simply outvote depth supervision. One specimen per optimizer update keeps memory bounded.
* Random, reproducible acquired subsets vary from the declared minimum to the available maximum; full scans are explicitly supported in evaluation. The same seed gives nested budget subsets. These are static reconstruction subsets, not an adaptive policy.
* Magnet self-supervision masks temporal segments and reconstructs acquired normalized traces; auxiliary supervised pretraining learns only surrogate location. Both transfer **only the waveform encoder**, with fresh quantitative heads and target-only fine-tuning. Source validation and all transfer lineage are retained. A fair experiment uses matched target groups, seeds, subsets, optimization/selection budgets and untouched holdouts. The short pipeline checks do not compare transfer accuracy.
* AdamW, dropout, gradient clipping, validation-group means and early stopping are implemented. Optional StepLR, temporary encoder freezing and encoder task-gradient cosine diagnostics support controlled fine-tuning. Phase 2 checkpoints add exact-resume model/optimizer/scheduler/scaler states, Python/NumPy/torch/CUDA RNGs, measurement/augmentation sampler and SSL mask RNGs, SSL decoder state, history, selected specimen IDs, best score and early-stop counter. Loading uses `weights_only=True`. Same-source, same-data CPU interruption/resumption is tested for identical parameters, optimizer tensors, subsets and losses. Use `--resume` for continuation; `--init-encoder` and `--init-model` start fresh optimizers and are transfer, not exact resume. Legacy checkpoints remain inference/transfer compatible but lack exact-resume state.

Optional DAS/RAPID features, guarded symmetry, compatible-domain learning and offline training-configuration recommendations are now implemented; their metadata requirements and commands follow below. Actual benefit, negative transfer, depth/size ambiguity, interacting defects and sim-to-real shift remain empirical questions. Existing simulation/DAS/selection code is unchanged.

## Uncertainty and metrics

`predict` combines conditional/occupancy variance with ensemble or MC-dropout disagreement using the law of total variance. Ensembles must use independent seeds of one selected method, not different ablations. A single model has zero ensemble disagreement; that does not mean it is certain. Beta moments and dropout are modeling assumptions, not proof of calibrated physical uncertainty.

Split-conformal intervals are fitted only on independent `uncertainty_calibration` groups, after model selection. A maximum standardized residual per specimen accounts conservatively for correlated pixels, repeats and the calibrated budget/subset list. Finite-sample rank is `ceil((n+1)*(1-alpha))`; insufficient groups correctly return vacuous `[0,h]` intervals. Calibration artifacts bind to exact checkpoint hashes, pass counts and budgets. Exchangeability, comparable measurement conditions and representative groups are required; distribution shift can invalidate coverage. Report empirical whole-plate and defect-region coverage and width on new specimens. No physical calibration has been demonstrated.

Recorded metrics include whole-known-grid and true-defect-region loss MAE/RMSE, remaining-thickness errors, Dice/IoU, false-positive/missed areas and counts, maximum-cardinality IoU-gated component matching, centroid/area/equivalent-diameter/mean-depth errors, loss-volume absolute error, interval coverage/width, and error–uncertainty correlation. Unknown regions do not become healthy background. Instance metrics require a complete footprint map. Missing matches are counted, with no fabricated localization errors. Empty known masks give unavailable metrics; two completely healthy known masks give Dice/IoU 1. Thresholds must be fixed on development data before test evaluation.

Every case/budget/seed has a JSONL row, input indices, NPZ maps, and labeled figures; losses/configuration/resources/checkpoint provenance are separate machine-readable artifacts. `aggregate` averages repeated scans/subsets within independent groups before computing group means/spread, and produces CSV/JSON and training-size curves. Full-scan prediction is a reference, not ground truth. Unsupported budgets are recorded as skipped, never clamped and relabeled. No unfavorable valid result is filtered out.

## Running locally

Run from this AI worktree root. The verification environment `.env` reads the unchanged core packages through a local PTH. Phase 2 installed optional `h5py==3.16.0` only into this AI environment; no shared package was installed/upgraded. For an independent future installation, create an AI-local venv, install `reconstruction_ai/requirements.txt`, and add `requirements-optional.txt` when HDF5 support is needed. Select CPU or compatible GPU PyTorch deliberately; no GPU wheel was installed here.

```powershell
Set-Location C:\Users\bobty\PycharmProjects\HelloWorld\TRAXIS\.worktrees\ai-reconstruction-v2
& ./reconstruction_ai/.env/Scripts/python.exe -B -m unittest discover -s reconstruction_ai/tests -v
& ./reconstruction_ai/.env/Scripts/python.exe -B -m reconstruction_ai.verify --tag fresh-check
& ./reconstruction_ai/.env/Scripts/python.exe -B -m reconstruction_ai.audit check
```

Each verification tag must be new; prior results are preserved. Tests and plotting caches stay under the AI package. `evidence/debug-failures.json` retains the development failures and fixes.

Future commands below are **not executed** and require an accepted, independently split dataset. Start with a separately configured few-step resource pilot on actual trace lengths; then explicitly choose research steps and limits. The future-target config is an editable example, not a selected training schedule or claim of fit.

```powershell
# Read one existing bank into a new AI-only bundle.
python -B -m reconstruction_ai convert-bank --source path/to/bank.npz --output reconstruction_ai/data/converted-case --group-id source:plate-01 --geometry-id source:geometry-01 --material 6061-T6 --license-id project-owned

# Prepare controlled scratch/SSL/auxiliary-pretraining plans; executes no runs.
python -B -m reconstruction_ai.plan --manifest reconstruction_ai/data/accepted/manifest.json --output reconstruction_ai/runs/planned-comparisons --sizes 100 250 500

# Train later, after choosing a realistic config and obtaining data.
python -B -m reconstruction_ai train --manifest reconstruction_ai/data/accepted/manifest.json --config reconstruction_ai/configs/future-target.json --output reconstruction_ai/runs/target-seed2026

# Select best checkpoint on validation; then fit uncertainty on reserved groups.
python -B -m reconstruction_ai evaluate --manifest reconstruction_ai/data/accepted/manifest.json --checkpoint reconstruction_ai/runs/target-seed2026/best-000100.pt --split uncertainty_calibration --output reconstruction_ai/runs/calibration --budgets 5 10 25 50 100 full
python -B -m reconstruction_ai evaluate --manifest reconstruction_ai/data/accepted/manifest.json --checkpoint reconstruction_ai/runs/target-seed2026/best-000100.pt --split test --calibration reconstruction_ai/runs/calibration/calibration.json --output reconstruction_ai/runs/test --budgets 5 10 25 50 100 full
python -B -m reconstruction_ai.aggregate --run scratch=reconstruction_ai/runs/test --output reconstruction_ai/runs/summary
```

Change checkpoint names to actual selected artifacts. Repeat `--checkpoint` for ensemble members. Match validation budgets to available records; never invent extra acquisitions. `plan` refuses training sizes beyond available independent groups and leaves source-checkpoint selection explicit. Use multiple seeds and genuine 0/1/2/3+ defect configurations, nearby defects and independently varied sizes/depths before claiming sparse multi-defect accuracy.

The local target is a 3060 Ti with 8 GB VRAM and about 16 GB RAM; this task used CPU PyTorch only. The recorded 100-record probe uses just 128 time samples, so it cannot establish fit or latency for the inspected 65,537-sample traces. Before a larger calculation, check current free RAM/VRAM and profile one actual-length forward/backward pass, including optimizer, ensemble and data overhead. Record peak allocated VRAM, sampled RSS and full wall time. Streaming by specimen avoids loading the corpus into memory; preserve waveform/grid resolution and stop on resource bounds. Do not rely on the H200 pod without rechecking its current allocation/state/price and obtaining required compute approval. No cloud compute was accessed or changed.

Dataset findings and outstanding acceptance work are in [DATASETS.md](DATASETS.md); development evidence and limitations are in [DEVELOPMENT_REPORT.md](DEVELOPMENT_REPORT.md).

## Opt-in objectives, planned limits and memorization check

Details and measured before/after numbers: [FIXES_REPORT.md](FIXES_REPORT.md). Defaults reproduce earlier runs exactly.

* `center_loss: "gaussian_focal"`, `center_sigma_mm: 4.0`: center target with a width in mm. Center scores are lower than with the old loss when location is uncertain, so choose `--center-threshold` on validation plates.
* `footprint_loss: "unbalanced"`: no forced 50/50 weight between defect and background. On in the baseline config; off in the accuracy configs until `outline-pair` and `outline-compare` have tested it.
* `separation_training: false`: leaves the touching-defect head untrained; evaluation then ignores its map.
* Every evaluation writes `defect-summary.json/.csv/.png`: depth error and bias, Dice, diameter, location, misses and false alarms by measurement count.
* When `max_seconds` or a memory limit is reached, training saves the last completed update to `last.pt` and `summary.json` says `planned_time_limit` or `planned_memory_limit`. Continue with `--resume`. A real out-of-memory crash saves nothing new.
* `mode: "memorization"` with `memorize_samples: ["plate-a","plate-b"]` trains on every valid record of two training plates at every update. It is a learning check, not accuracy evidence, and its checkpoints are refused everywhere except this command:

```powershell
python -B -m reconstruction_ai memorize-check --manifest path/to/manifest.json --checkpoint reconstruction_ai/runs/memorize/last.pt --output reconstruction_ai/runs/memorize-check
```

## Local GPU environment

`.env-gpu` holds only the CUDA build of PyTorch and reads the other packages from the shared environment. `.env` stays CPU-only. To recreate it, make a venv without pip, install the official `torch==2.15.0+cu132` wheel into it with `--no-deps`, and only then add the same `readonly-existing-packages.pth` file that `.env` has. In that order pip never sees the shared CPU copy.

```powershell
# Cost only, random signals. Refuses to start if another program is using the GPU.
& ./reconstruction_ai/.env-gpu/Scripts/python.exe -B -m reconstruction_ai.gpu_costs --config reconstruction_ai/configs/learning-test-gpu-accuracy.json --output reconstruction_ai/runs/gpu-costs-new
```

On the GPU use `determinism: "warn"`, not "strict". On a 16 GB computer keep float32, because mixed precision needs more RAM.

## Phase 2 usage

See [PHASE2_REPORT.md](PHASE2_REPORT.md) for physics assumptions, metadata examples, symmetry eligibility, multi-fidelity protocols, public conversion, active-learning limitations and measured checks. Set model `physics_mode` to `none`/`das`/`rapid`/`both`; default `physics_missing: error` requires legitimate baselines and documented propagation metadata. `configs/physics-example.json` is intentionally incomplete and cannot substitute for calibration. Training `symmetry` requires explicit invariant-material/boundary/transducer declarations and a valid sensor permutation. Set `domains` and `balance_domains` only after auditing `fidelity` metadata; full-model transfer requires compatible genuine material loss and the same observable. Encoder-only source comparisons remain separate.

```powershell
# Future full-scale examples only; require qualified data and a resource pilot.
# Stop cooperatively at step 200 of the same planned total schedule.
python -B -m reconstruction_ai train --manifest reconstruction_ai/data/accepted/manifest.json --config reconstruction_ai/configs/future-target.json --output reconstruction_ai/runs/segment-1 --stop-after 200
python -B -m reconstruction_ai train --manifest reconstruction_ai/data/accepted/manifest.json --config reconstruction_ai/configs/future-target.json --resume reconstruction_ai/runs/segment-1/last.pt --output reconstruction_ai/runs/segment-2

# One-factor plans: architecture, physics and symmetry. Executes no runs.
python -B -m reconstruction_ai.plan --phase2 --manifest reconstruction_ai/data/accepted/manifest.json --sizes 100 --seeds 2026 --output reconstruction_ai/runs/phase2-plans

# Compare center separation on the same frozen model/measurement subsets.
python -B -m reconstruction_ai evaluate --manifest reconstruction_ai/data/accepted/manifest.json --checkpoint reconstruction_ai/runs/target-seed2026/best-000100.pt --split validation --instance-mode center --center-threshold 0.5 --min-separation-mm 5 --output reconstruction_ai/runs/center-validation

# Explicit numeric-array ingestion; source files remain read-only.
python -B -m reconstruction_ai.ingest --mapping reconstruction_ai/data/import-mapping.json --output reconstruction_ai/data/converted

# Future training-configuration recommendations; never launches simulations.
python -B -m reconstruction_ai.active_learning --pool reconstruction_ai/data/design-pool.json --count 10 --output reconstruction_ai/runs/recommendations.json

# CPU-only verification with a fresh tag; previous evidence is preserved.
python -B -m reconstruction_ai.verify_phase2 --tag phase2-new-check
```

Resume writes a new segment, restores optimizer/scheduler/scaler, all relevant RNG/sampler/SSL decoder/early-stop states, and preserves earlier history. It checks configuration, code/data fingerprints and fitted scales. Keep the same planned `max_steps`; only resource limits (time, memory, `prefetch_mib`) may change. Legacy Phase 1 checkpoints support inference/transfer, but lack exact-resume state. CUDA/AMP state is supported but GPU equivalence is untested. Use `--init-model` for a new compatible-domain fine-tuning run, and `--init-encoder` for representation transfer; both start fresh optimizers.

For 128/256 output comparisons, supply a common reference label grid at least as fine as both outputs. Predictions are expanded by exact integer cell repetition; ground truth is never coarsened and no finer predicted detail is invented. Evaluation records native/reference grids, method configurations, physics status and explicit non-target exclusions. Choose center thresholds, training methods, physics parameters and capacities on development specimens only; retain test and uncertainty-calibration groups independently.
