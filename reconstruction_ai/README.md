# TRAXIS reconstruction AI v2

This is an independent, runnable reconstruction subsystem prepared for later research training. **No reconstruction-accuracy result is established.** The executed checks use tiny random fixtures with no physical connection between waveform and defect. No full training, new simulation, adaptive-selection development, or GPU workload was run.

Development branch: `research/ai-reconstruction-v2`, based on `research/defect-unified-transient` at `54a25d9d12216871bba2a4ec1c1cecec3814b226`. Worktree: `.worktrees/ai-reconstruction-v2`. The original checkout stays on `research/mor-broadband-comparison`. No other worktree is needed for these commands.

## Scope and protection

All new source, configurations, tests, environments, documentation, fixtures and results live in `reconstruction_ai/`. Every pre-existing tracked file is protected, including old reconstruction code: it is imported by the existing experiment/policy workflow, so replacing it could affect another subsystem. This package never imports `traxis`, runs a simulator, calls an adaptive selector, or changes shared requirements or packaging. Runtime writers reject destinations outside this package. Existing raw outputs are read-only.

`evidence/protected-before.json` records raw-file SHA-256 and base tree entries for **1,389 pre-existing files**. `python -B -m reconstruction_ai.audit check` checks their bytes, all changed/untracked paths against the AI allowlist, and source imports. The successful verification snapshot is in `evidence/verification-v2/protected-after.json`; later final evidence is recorded separately. This is a content-integrity check, not a measured simulation performance regression. No simulation benchmark was rerun.

## Architecture and inference

The compact model uses residual 1D convolutions on current and matched-baseline residual waveforms, eight retained temporal bins, and an explicit amplitude branch. Sensor coordinates, frequency, sample interval, time origin, plate width/height/thickness and baseline availability provide measurement context. Eight-by-eight spatial queries attend to the unordered acquired records. Cross-attention costs scale with 64 times the record count, avoiding a quadratic full-scan self-attention matrix. A residual convolutional decoder produces spatially aligned outputs. A masked mean-pooling alternative is available for comparison.

There are separate true-defect center and surrogate-location heads. A footprint probability and conditional Beta depth distribution form a bounded material-loss mixture. Its mean is `P(defect) * E[depth | defect]`; remaining thickness and variance are derived from the same distribution. This keeps depth and footprint associated spatially and permits any number of separated components, including zero. The mean remains soft; no hard footprint gate hides depth uncertainty. Components yield centroid, footprint area, equivalent diameter, and spatially associated mean/maximum depth. Mean depth is the statistic used for matched-instance depth error.

Touching holes can merge on a finite grid. Four-connected components do not solve touching-instance segmentation or recover subpixel dimensions. Equivalent diameter is not a fitted circular-hole diameter for irregular damage. The optional center head is supervised only where its own labels exist; component localization remains available from a supervised footprint.

This is a fresh PyTorch implementation, with no imported external code or pretrained weights. [Set Transformer](https://github.com/juho-lee/set_transformer) motivates order-invariant aggregation; [OpenFWI/InversionNet](https://github.com/lanl/OpenFWI) motivates waveform-to-property decoding. Neither supplies a verified matching PZT checkpoint. [WaveDL](https://github.com/ductho-le/WaveDL) is a useful framework reference, but its published demonstration concerns finite-dimensional dispersion inversion rather than this multi-defect map contract. Adding that dependency would not establish transferable depth prediction.

```python
from reconstruction_ai.data import Dataset, get_scale
from reconstruction_ai.train import load_checkpoint
from reconstruction_ai.uncertainty import predict

data = Dataset("reconstruction_ai/data/accepted/manifest.json")
model, checkpoint = load_checkpoint("reconstruction_ai/runs/target/best-000100.pt")
sample = data.select("test")[0]
indices = data.indices(sample, count=25, seed=11)
observed = data.observe(sample, indices, get_scale(checkpoint["scales"], sample))
maps = predict([model], observed)  # no labels or simulations
```

Inference accepts `signals[B,M,2,T]`, `context[B,M,11]`, Boolean `observed[B,M]`, and `thickness_mm[B]`. Padding is masked before convolution, amplitude computation, and attention; hidden NaNs cannot leak. An empty observed mask returns a finite learned prior through a null token. `Dataset.observe` requires at least one acquired record and opens only the chosen records and their legitimate matched baselines, never labels or unacquired channels. `collate` pads acquired sets of a common trace length. Variable lengths must be batched separately; there is no silent resampling, truncation, or invented baseline.

## Data contract

Schema 2 is JSON metadata plus one NPY per waveform/baseline, with SHA-256 references. This deliberately avoids decompressing a full-scan NPZ during sparse inference. See `fixtures.py` for a small complete example and `data.py` for validation. `convert-bank` reads a bounded existing schema-1 bank into a new AI bundle without importing protected modules or changing its source. Combine converted samples into a new manifest only after assigning globally namespaced specimen and geometry IDs.

Each sample records independent `group_id` (physical plate or independent simulated configuration), `geometry_id` (all repeats/symmetry variants of an underlying geometry), split, source/license, material, domain, observable, validation status, physical dimensions, sensor positions, exact uniform sampling grid, and unique directed TX/RX/frequency records. Do not infer reciprocity or count repeated scans as independent specimens. Same specimen, geometry, or byte-identical raw recording cannot cross splits. A healthy reference may legitimately be shared; its specimen identity and acquisition conditions belong in provenance. Missing material constants and uncertain coupling remain explicit data limitations.

Maps use `[y,x]`, row zero at the lower physical y edge, and cell centers uniformly spanning the declared plate. Targets and predictions must share an explicit grid; unsupported grids are rejected, not silently coarsened. Supported model sizes are 16–512 powers of two. Keep native references and document any separately approved AI-side label rasterization. Waveform amplitudes are normalized in float64 with training-only RMS, then converted explicitly to float32 for this AI; source files retain their original precision. No phase/time alignment, per-trace peak scaling, mixed precision, or observable conversion is implicit. Fit separate scales for each domain/observable and save them in checkpoints. An unseen domain requires a deliberate calibration/adaptation decision.

Each label task has independent `value` and Boolean `valid` maps. Missing labels can contain NaNs outside the validity mask. Location-only data do not supply footprints or zero depths. A regional average depth must not be broadcast to every pixel. Magnet/contact-load labels use `surrogate_center`, never material-loss footprint or depth. The source manifest must establish waveform/label correspondence; hashes detect changed files, not semantically misassigned specimens. Manually check several source cases and coordinate conventions before accepting a dataset.

## Training methods

* Target-only supervised training anchors quantitative performance. Masked BCE learns known footprint/location labels; a balanced regional Smooth L1 loss learns expected material loss, and a positive-depth Beta likelihood learns conditional spread. Task losses average only over known labels. Foreground and healthy-region losses are balanced separately.
* Task strata, independent groups, and then recordings are sampled hierarchically. Abundant repeats or localization-only cases cannot simply outvote depth supervision. One specimen per optimizer update keeps memory bounded.
* Random, reproducible acquired subsets vary from the declared minimum to the available maximum; full scans are explicitly supported in evaluation. The same seed gives nested budget subsets. These are static reconstruction subsets, not an adaptive policy.
* Magnet self-supervision masks temporal segments and reconstructs acquired normalized traces; auxiliary supervised pretraining learns only surrogate location. Both transfer **only the waveform encoder**, with fresh quantitative heads and target-only fine-tuning. Source validation and all transfer lineage are retained. A fair experiment uses matched target groups, seeds, subsets, optimization/selection budgets and untouched holdouts. The short pipeline checks do not compare transfer accuracy.
* AdamW, dropout, gradient clipping, validation-group means and early stopping are implemented. Checkpoints contain configuration, model/optimizer state, torch/subset RNG state, scales, manifest/source hashes and base simulator revision. Loading is strict with `weights_only=True`. Automatic full-state resume is not exposed; a new run can initialize its encoder from a checkpoint. Never describe an encoder restart as an exact optimizer resume.

DAS/RAPID inputs, symmetry augmentation, multi-fidelity mixing, and active learning are deferred. The reviewed local traces do not establish mode velocities, complete healthy matches or invariant support/bonding needed to validate those transformations. Existing DAS and simulation code remain unchanged. The direct baseline makes a later physics-map comparison possible without forcing a localization bias. Source-domain negative transfer, depth/size ambiguity, interacting defects, and sim-to-real shift remain empirical questions, not solved by these losses.

## Uncertainty and metrics

`predict` combines conditional/occupancy variance with ensemble or MC-dropout disagreement using the law of total variance. Ensembles must use independent seeds of one selected method, not different ablations. A single model has zero ensemble disagreement; that does not mean it is certain. Beta moments and dropout are modeling assumptions, not proof of calibrated physical uncertainty.

Split-conformal intervals are fitted only on independent `uncertainty_calibration` groups, after model selection. A maximum standardized residual per specimen accounts conservatively for correlated pixels, repeats and the calibrated budget/subset list. Finite-sample rank is `ceil((n+1)*(1-alpha))`; insufficient groups correctly return vacuous `[0,h]` intervals. Calibration artifacts bind to exact checkpoint hashes, pass counts and budgets. Exchangeability, comparable measurement conditions and representative groups are required; distribution shift can invalidate coverage. Report empirical whole-plate and defect-region coverage and width on new specimens. No physical calibration has been demonstrated.

Recorded metrics include whole-known-grid and true-defect-region loss MAE/RMSE, remaining-thickness errors, Dice/IoU, false-positive/missed areas and counts, maximum-cardinality IoU-gated component matching, centroid/area/equivalent-diameter/mean-depth errors, loss-volume absolute error, interval coverage/width, and error–uncertainty correlation. Unknown regions do not become healthy background. Instance metrics require a complete footprint map. Missing matches are counted, with no fabricated localization errors. Empty known masks give unavailable metrics; two completely healthy known masks give Dice/IoU 1. Thresholds must be fixed on development data before test evaluation.

Every case/budget/seed has a JSONL row, input indices, NPZ maps, and labeled figures; losses/configuration/resources/checkpoint provenance are separate machine-readable artifacts. `aggregate` averages repeated scans/subsets within independent groups before computing group means/spread, and produces CSV/JSON and training-size curves. Full-scan prediction is a reference, not ground truth. Unsupported budgets are recorded as skipped, never clamped and relabeled. No unfavorable valid result is filtered out.

## Running locally

Run from this AI worktree root. The verification environment `.env` is inside the package and reads existing installed packages through a local PTH; it does not install or change shared dependencies. For a fully separate future installation, create another AI-local venv and install `reconstruction_ai/requirements.txt` there. Select a CPU PyTorch wheel for CPU work or a compatible GPU wheel deliberately; no install was performed in this task.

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
