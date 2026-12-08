# Reconstruction development report

The correctness/performance audit continues `4584815` on the same branch/worktree. [OPTIMIZATION_REPORT.md](OPTIMIZATION_REPORT.md) documents current version-2 timing/SSL fixes, bounded data reuse/batching, periodic recovery, GPU evaluation, actual CPU measurements and H100 limits. All reports below remain historical; no physical reconstruction-accuracy claim or GPU-fit certification has been added.

The final refinement continues `d93b25b` on the same branch/worktree. Current design, actual 86-passed/one-CUDA-skipped verification, profiles, H100 readiness limits and file inventory are in [REFINEMENT_REPORT.md](REFINEMENT_REPORT.md). The sections linked below remain historical accounts; their parameter counts and training controls describe those earlier commits. All simulation/data/evidence protections remain in force.

The accuracy redesign continues Phase 2 commit `000007c` on `research/ai-reconstruction-v2`. Current architecture, tests, limitations, file inventory and instructions are in [ACCURACY_REPORT.md](ACCURACY_REPORT.md). It retains the compact network as an independent baseline and preserves the earlier reports/evidence. All current changes remain inside `reconstruction_ai/`; no full training or simulation was performed.

Phase 2 continues `da2739b` on the same worktree, changing only `reconstruction_ai/`. Current implementation and validation are in [PHASE2_REPORT.md](PHASE2_REPORT.md). The sections below preserve the **Phase 1 historical report**; statements about deferred methods and absent exact resume describe that earlier commit. Historical evidence files remain unchanged.

## Branches, isolation and changes

Original checkout: `research/mor-broadband-comparison`, `9f9f5ab`. After fetching remote refs and reviewing branch tip dates/history, the base selected was `research/defect-unified-transient`, `54a25d9d12216871bba2a4ec1c1cecec3814b226`: the December 4 continuation containing the latest unified defect-transient work. New branch/worktree: `research/ai-reconstruction-v2`, `.worktrees/ai-reconstruction-v2`. Existing branches, uncommitted work and the other Codex worktree are preserved. No merge or push was performed.

Every changed path is newly added under `reconstruction_ai/`. **No pre-existing file was edited, replaced, renamed or deleted.** In particular, shared simulation dependencies/configurations, existing reconstruction baselines, selectors, data-generation/export, benchmarks, experiments and results were not changed. There is no import of protected `traxis` modules. The root project packaging/CLI are deliberately not wired to this package; invoke it explicitly from this worktree.

New source groups:

| Files | Purpose |
| --- | --- |
| `__init__.py`, `__main__.py` | Independent package and CLI |
| `data.py`, `adapters.py`, `fixtures.py`, `inventory.py` | Hashed sparse inputs, existing-bank adapter, random plumbing fixtures, bounded read-only inventory |
| `model.py`, `train.py` | Residual waveform/spatial-attention and mean-pooling models; bounded mixture depth; masked tasks; regularized streaming training and encoder transfer |
| `metrics.py`, `uncertainty.py`, `evaluate.py`, `aggregate.py` | Physical-grid/instance metrics; ensemble/MC and group-conformal intervals; case artifacts; group-aware tables and curves |
| `plan.py`, `configs/debug.json`, `configs/future-target.json` | Configurable debug/future runs and nonexecuting controlled-comparison plans |
| `audit.py`, `verify.py`, `tests/test_reconstruction.py` | Protected-file hashes, small verification pipeline and known-answer tests |
| `setup_environment.py`, `requirements.txt`, `.gitignore` | AI-local interpreter/dependency manifest and ignored AI runtime artifacts |
| `README.md`, `DATASETS.md`, this report, `evidence/` | Operation, research eligibility and reproducible verification evidence |

The AI interpreter reads installed packages through an AI-local PTH. No packages were installed/upgraded and no simulation environment files were changed. Future independent installs must use an AI-only environment. Verification used CPU only, one torch CPU thread, and no cloud/pod operation. New code/artifacts are left for review in this worktree; see final delivery status for whether they are committed.

## Implemented design and scientific limits

Selected design: compact residual waveform encoder, amplitude bypass, explicit measurement/plate context, spatial-query cross-attention, residual spatial decoder and aligned footprint/conditional-depth/location outputs. It has an explicit mean-pooling alternative. Multiple separated defects are represented spatially, and each component retains its own depth. A footprint/Beta hurdle distribution derives material-loss mean, remaining thickness and variance consistently. The default 128-grid probe has 118,485 parameters. Neither the grid nor hyperparameters were selected by measured reconstruction performance.

Masked task/region losses, task/group-balanced sampling, variable static measurement subsets, AdamW, dropout, gradient clipping, validation-group early stopping, checkpoint roundtrip, separate magnet SSL/auxiliary localization stages, and target-only encoder fine-tuning are implemented. Future plans compare both aggregators and scratch/SSL/auxiliary transfer with matched target-data budgets/seeds. No magnet benefit has been established. Task losses and normalization never manufacture missing depth or read held-out labels. Inputs do not contain label maps, full-scan-derived localization features or unavailable measurements.

Ensemble/MC uncertainty and separate specimen-level conformal calibration are functional, with checkpoint/budget binding and explicit small-sample vacuity. This does not establish physical calibration or resolve multimodal inverse ambiguity. Sparse-depth identifiability, equal-volume size/depth alternatives, interacting defects, negative transfer, and sim-to-real shifts still require accepted waveforms. A single depth mean and Beta conditional distribution may underrepresent multimodal solutions. Touching defects can merge in component extraction. No subpixel footprint precision or arbitrary-material generalization is claimed.

Physics-map fusion, symmetry, multi-fidelity and active-learning implementations were not added: no accepted compatible source/healthy timing/boundary metadata was established to justify them, and the direct baseline must remain available to expose bias. Adaptive selection remains entirely outside this work.

## Executed verification

The successful `verification-v3` pipeline ran **24 tests, zero failures/errors**, plus tiny CPU training-stage checks: two scratch updates, one masked-waveform update, one SSL-initialized target update, one surrogate-localization update, and one surrogate-initialized target update. Together with the unit-test checkpoint update, that is **seven optimizer updates in this pipeline**. Earlier debug attempts and subsequent final checks are separate, not hidden; their failures are recorded in `evidence/debug-failures.json`, and old runtime directories are retained. There was no full training run.

Tests cover known-answer whole/defect map errors, Dice/IoU/empty masks, nonzero dimensions/depth/localization errors, volume/thickness arithmetic, reordered multi-defect association, missed/false detections, acquired-subset determinism, poisoned hidden paths and NaN padding, true acquired zero signals, missing baselines, missing-label zero gradients, a manually verified BCE gradient, unit/domain/checksum guards, specimen/geometry/duplicate-record split leakage, surrogate-label restrictions, both model aggregators and physical bounds, conformal ranks/grouping/clipping/holdout exclusion, total-variance arithmetic, existing-bank conversion without source changes, experiment-plan generation without execution, research-fixture rejection, AI-only write paths, finite forward/backward passes and strict checkpoint loading.

The fixture-only calibration/evaluation pipeline saved two held-out budget rows (5 and full 6 records), maps, error/uncertainty images, learning/measurement curves, and group-summary tables. It intentionally gives vacuous depth intervals with only one independent calibration group. The random signals carry no physical defect information: the recorded losses/maps cannot demonstrate useful reconstruction or rank architectures/pretraining.

Measured `verification-v3` execution was about **12.45 seconds**. Tiny training runs sampled about **323–326 MiB RSS**. A separate single forward pass with **100 repeated short record tensors × 128 samples**, producing `[1,1,128,128]`, took about **0.016 seconds**; the whole process then used about **394 MiB RSS**. These are CPU debugging observations, not robust throughput estimates or evidence of 100 independent measured acquisitions. They do not extrapolate to the inspected 65,537-sample traces, GPU memory, or a real full training run. About 2.13 GiB RAM was free at that verification's start; resource checks preceded execution. No simulation performance regression was measured.

Evidence: `evidence/verification-v3/verification.json`, `unit-tests.json`, `protected-after.json` and explicitly fixture-labeled PNGs. Checkpoint/optimizer/RNG/config/history artifacts reside under ignored `runs/verification-v3/`; they are debug artifacts, not trained scientific models. Full future commands and acceptance gates are in the README.

## Data and protection conclusions

The bounded local inspection covered 22 cached/output NPZ files but did not establish a qualified independent multi-defect depth corpus. Public-source landing pages/READMEs were checked; no public waveform archive was downloaded or used. [DATASETS.md](DATASETS.md) records source-specific accessibility, dimensions, label semantics, reported versus accepted counts, incompatibilities and remaining audits. No current reconstruction accuracy, physical uncertainty coverage, magnet benefit, measurement-count accuracy curve or training-size accuracy curve is claimed.

All **1,389 protected tracked files were byte-identical** to their predevelopment working-tree snapshot at the successful verification. Base tree entries were retained, there were no changes outside the AI allowlist, and no protected imports were detected. Selected pre-existing data files were inventoried read-only with hashes. This audit does not claim to hash every ignored output, certify the simulator's physics, or measure unchanged runtime; existing simulation was never invoked. Final audit results follow the last code/document checks.

Next required scientific work: qualify and freeze independent target-domain specimen/geometry splits and true footprint/depth labels; profile a tiny actual-length loading/forward/backward pilot within currently available local resources; separately conduct full-scan feasibility and then matched sparse/transfer/training-size studies; fit uncertainty on independent calibration plates and report per-plate test results. The software is ready for those steps; data and physical accuracy acceptance remain outstanding.
