# Core-AI-
ECG

## Core-AI | Holter and wearable ECG research platform

This repository implements a versioned multi-head ECG research pipeline. It is an early research prototype, not a clinical diagnostic device.

- [Detailed development plan](docs/PROJECT_PLAN.md)
- [Current project state](docs/PROJECT_STATE.md)
- [Data dictionary](docs/DATA_DICTIONARY.md)
- [Label standard](docs/LABEL_STANDARD.md)
- [Data registry](docs/DATASET_REGISTRY.md)

### Google Colab: M0

**Recommended:** [M0 one-click startup](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/M0_START_HERE.ipynb) combines both workflows below in a single Colab runtime. Authorize Drive and select Run all; monitor environment.json and smoke_report.json.

1. Open [00: Environment and synthetic multi-head smoke test](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/00_environment.ipynb).
2. Authorize Google Drive mounting (same account that owns the private research folder `MyDrive/ECG-Core-AI`). Set the runtime to GPU if available; CPU is sufficient for an initial wiring smoke.
3. Run all cells. The notebook clones the current GitHub source, runs unit checks and one optimization step on **synthetic** inputs, and saves a versioned environment report to Drive.
4. Continue with [01: Public MIT-BIH data and XQRS baseline smoke](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/01_prepare_data.ipynb). It streams at most four public records, 300 seconds per record, and saves an isolated research smoke report and a small illustration.
5. Results are research infrastructure checks only, not an independent test split or evidence of clinical accuracy. No full dataset training begins automatically.

### Google Colab: M1a / H1 quality training

**[Open H1 quality-training notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/02_quality_train.ipynb)**. Select GPU, mount the already-created research Drive, Run all. The notebook checks imports and tests in a fresh interpreter, prepares bounded expert-labelled BUT QDB 1.0.0 windows with subject separation (9/3/3), trains a quality-only CNN and a traditional SQI logistic baseline, saves resumable checkpoints and compares validation/test metrics on a research pilot. No full dataset download, external diagnosis or clinical accuracy claims.

- [M1 H1 protocol](docs/M1_H1_PROTOCOL.md)
- [Configuration and frozen subject split](configs/m1_quality.json)
- All data and generated metrics/checkpoints stay under the dedicated Google Drive project. No experiment outputs in GitHub.
- If training is interrupted, re-open with original dataset/run paths, enable RESUME and run all; a matching commit/config/dataset/environment is required. Do not overwrite a completed run.

### Google Colab: M1b / H2 QRS localization

[Open H2 QRS-training notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/03_qrs_train.ipynb). H1's first real experiment was reviewed; see [H1 findings](docs/M1_H1_REVIEW.md). H2 is separately trained on bounded MIT-BIH patient-held-out windows, compares to native XQRS at 50/150ms, fuses overlap probabilities and maps predictions to original sample points. Detailed [H2 protocol](docs/M1_H2_PROTOCOL.md). The first Colab artifacts, cache hashes, split and frozen prediction scores were independently verified; neural test detection trails XQRS. See [H2 review](docs/M1_H2_REVIEW.md). Checkpoints exist; neural inference was not rerun. No H1 prediction gating.

### Google Colab: M2 / H4 beat classification

[Open H4 beat-classification notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/05_beat_train.ipynb). Reuse the user-confirmed H2 dataset/experiment in the same Drive; exact cache and split verification before training. Compare morphology/RR CNN vs logistic regression on reference points, and both frozen XQRS and neural H2 localization cascades at 50ms. Export 128-d morphology embeddings for future H5. First H4 GPU experiment verified against prediction artifacts; poor S/F and V precision mean H4 is not accepted as a classifier. [H4 review](docs/M2_H4_REVIEW.md). Clinical and real-time wearable applicability are not established. [H4 protocol](docs/M2_H4_PROTOCOL.md).

### Google Colab: M2 / H5 morphology template pilot

[Open H5 template notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/05b_template_pilot.ipynb). Frozen H2/H4 inputs; compare record-local QRS-waveform correlation and H4 embedding complete-linkage grouping, train-only threshold selection, reference/XQRS/neural H2 comparisons. Each beat retained; representative samples, median work waves, mixed reference diagnostics and explicit review-only templates, **no automatic classification changes**. Actual Colab artifact review complete; waveform comparator outperformed frozen learned embeddings on test reference-label pair F1. [H5 protocol](docs/M2_H5_PROTOCOL.md) and [H5 review](docs/M2_H5_REVIEW.md).

### Google Colab: M3 / H6 independent rhythm candidate pilot

[Open H6 rhythm-training notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/06_rhythm_train.ipynb). New bounded AFDB v1.0.0 dataset, fixed 12/4/4 recording groups (patient identities unverified). Compare RR logistic, waveform CNN and waveform+RR fusion on pure 30-second AFIB versus other-rhythm (N-marker) windows. No H4 dependence; no episode boundary, AF burden, sinus label or clinical diagnostic claim. See [protocol](docs/M3_H6_PROTOCOL.md) and [config](configs/m3_rhythm.json). First real Colab experiment reviewed; RR baseline outperformed both neural routes. [H6 review](docs/M3_H6_REVIEW.md).

### Google Colab: M3 / H7 continuous AF candidate event pilot

[Open H7 event pilot notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/07_event_pilot.ipynb). Freeze the actual H6 run; verify checkpoint re-inference; read fixed contiguous three one-hour excerpts in each H6-exposed validation/test record, decode 15s tiles with independent fixed and validation-selected hysteresis, score native duration/event IoU and uncensored boundary errors. Candidate-only review, not independent/external or clinical, no full-record burden. [Protocol](docs/M3_H7_PROTOCOL.md), [config](configs/m3_events.json). Actual run reviewed: RR selected time F1 94.04% but event F1 only 23.53%, no clinical acceptance. [H7 review](docs/M3_H7_REVIEW.md).

### Google Colab: M3 / H8 coarse beat pattern pilot

[Open H8 pattern notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/08_pattern_pilot.ipynb). Reuse actual H2/H4 artifacts on CPU; detect observed coarse S/V bigeminy/trigeminy, consecutive pairs/triplets/4+ runs with explicit barrier/coverage and one-to-one strict and relaxed reference-proxy scoring. Fixed score gates, stable linked beat identities, no auto confirmation, no VT/SVT or clinical PAC/PVC claims. Actual H8 cloud artifact review complete; all 19 hashed outputs exactly reproduced, performance not accepted. [H8 protocol](docs/M3_H8_PROTOCOL.md), [H8 review](docs/M3_H8_REVIEW.md).

### Google Colab: M4 / H9 uncertainty and review pilot

[Open H9 uncertainty notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/09_uncertainty_pilot.ipynb). CPU, frozen H2/H4/H6/H7/H8, no neural retraining. Fit validation-only temperature scalars, compare calibrated score and cross-model agreement policies, expose selective error/coverage and missed beats per class/record, propagate evidence review flags to unchanged H7/H8 candidates. No independence, clinical acceptance or auto-confirmation. Actual cloud run verified; no clinical acceptance. [H9 protocol](docs/M4_H9_PROTOCOL.md), [H9 review](docs/M4_H9_REVIEW.md).

### Google Colab: M4 / H10 statistics and internal structured export

[Open H10 statistics notebook](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/10_statistics_export.ipynb). CPU, frozen H7/H8/H9, independently reconstruct H9 archived decision/report and evidence flags; native-coordinate, per-method observed center/candidate/time statistics, adjacency RR proxy, explicit source scope and unavailable intervals; internal versioned JSON Schema, linked evidence, flattened CSV. Actual cloud run reviewed; all 104 scope statistics and CSV reproduced. Review-only, separate datasets, not full-record clinical burden or interoperability standard. [H10 protocol](docs/M4_H10_PROTOCOL.md).

### Google Colab: permanent workbench (recommended)

[Open ECG Core AI Workbench](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/ECG_Core_AI_WORKBENCH.ipynb). Save one copy to Drive and retain the same notebook. Initialize once per active runtime; sync GitHub and show progress; execute only explicitly released next task. Reviewed history is read-only notes, and complete/unreviewed or failed runs block duplicate execution. H3_TRAIN verified (reference-scoped test macro-F1 89.15%, 641 unassessed candidates); H3_MEASURE reviewed; next H3_BATCH six-stage CPU research package with 60 epochs and fixed QTDB external evaluation. [Batch protocol](docs/M4_H3_BATCH_PROTOCOL.md). [H3 training review](docs/M4_H3_TRAIN_REVIEW.md), [interval audit protocol](docs/M4_H3_MEASURE_PROTOCOL.md). [H3 data review](docs/M4_H3_DATA_REVIEW.md), [H3 training protocol](docs/M4_H3_TRAIN_PROTOCOL.md). [Workbench protocol](docs/WORKBENCH.md), [H3 data protocol](docs/M4_H3_DATA_PROTOCOL.md), [H10 review](docs/M4_H10_REVIEW.md).

### Local deterministic checks

```sh
python -m pip install -r requirements-m1.txt
python -m pip install -e ".[research]"
python -m unittest discover -s tests -v
python -m ecg_core.evaluation.smoke --config configs/m0.json --output-root /path/to/research/evaluation
```

The public-data download requires network access to PhysioNet and approved usage. PyTorch/CUDA training is optional and handled separately in Colab. Do not publish data or weights, patient information, model credentials, or training outputs into this public repository. Keep the currently documented research project state updated after verified runs.

### Current permanent workbench stage: M7 SVDB transfer

M6 monitored, M7_SVDB_TRANSFER ready: fixed new development cohort (36 train / 12 development validation / 30 reserved and not accessed), 60 epochs if audit passes, frozen M5/M6 controls, three transfer/replay arms, native XQRS cascade, coarse H8 proxy/count error, post-selection exposed MITDB regression. Record grouping proxies only; not independent patient or clinical validation. Use the same workbench, ② sync then ③ execute after reading this research scope. [M7 protocol](docs/M7_SVDB_TRANSFER_PROTOCOL.md). [Extended roadmap](docs/ROADMAP_M6_M10.md).

### Current stage: M8A localization/classifier alignment

M7 monitor-only; M8A_ALIGNMENT runs eleven tasks, 12 H2 epochs + three 16-epoch H4 arms, same cached development data and no reserve access. Four detector comparisons, observed-center training, full detected-stream selection with missing/unmatched accounting and review gates, H8 and old MITDB regression. Use permanent workbench ② and ③. [Protocol](docs/M8A_ALIGNMENT_PROTOCOL.md).
