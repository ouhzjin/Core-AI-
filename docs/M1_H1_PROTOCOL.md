# M1 / H1 — ECG signal quality pilot protocol v1.0

Date: 2026-12-16. **Research prototype, not a medical diagnostic device.**
This implements the first half of the original M1 milestone (H1). H2 learned QRS detection will be a separate M1b experiment, before the later beat/rhythm modules. The full PROJECT_PLAN.md remains authoritative for task IDs H1–H9.

## Data and supervision

Primary dataset: [Brno University of Technology ECG Quality Database 1.0.0](https://physionet.org/content/butqdb/1.0.0/).
Cite Nemcova et al., PhysioNet (2020), DOI 10.13026/kah4-0w24, licensed CC BY 4.0; also Smital et al., IEEE TBME (2020), DOI 10.1109/TBME.2020.2969719 and the dataset's requested current citation. Verify downstream commercial/regulatory suitability separately.

18 recordings, 15 subjects, free-living ambulatory one-lead ECG acquired at 1 kHz, with sparse expert-consensus quality annotations (some records fully annotated). Most recordings are only partly labelled; exclude absent or class-0 annotations. The dataset also has accelerometry, **not used in this ECG-only pilot**. No noise-type labels or rhythm reference inferred.

Public raw layout checked against source [example CSV](https://physionet.org/content/butqdb/1.0.0/100001/100001_ANN.csv), [header](https://physionet.org/content/butqdb/1.0.0/100001/100001_ECG.hea) and [annotation reader](https://physionet.org/content/butqdb/1.0.0/ann_reader.m). Use consensus in columns 10–12 (1-based), convert source inclusive 1-based sample endpoints to 0-based half-open intervals. Convert physical uV/mV/V to mV before resampling finite homogeneous windows to 250 Hz. Original source indices, lead/unit, annotation SHA and prepared arrays' hash stay in the manifest. No whole-day download is requested; each WFDB read is bounded to 64 seconds, maximum 216 range reads (server/network behavior may differ).

### Reference classes

| Source class | Internal target | Meaning | QRS candidate usability | Detailed morphology candidate |
|---|---:|---|---|---|
| 1 | 0 | P, QRS and T waveforms discernible | yes | yes |
| 2 | 1 | QRS discernible despite limited detail | yes | no |
| 3 | 2 | QRS unreliable | no | no |
| 0 or unlabelled | missing | no reference | unknown | unknown |

These are source quality definitions, not validated downstream performance guarantees. Rhythm usability remains unknown for every source class; prediction confidence is not calibrated. Reject/abstain thresholds will be validated separately. Class 0, mixed windows and missing/nonfinite signals do not become negative/normal training examples. No clinical diagnosis is derived from quality.

## Split and bounded sampling

Explicit fixed split in configs/m1_quality.json, assigned by the first three digits of the public recording ID, as specified by source. Train 9, validation 3, test 3 **subjects**. Repeated records from 100/103 remain in the same split. Neither MIT-BIH nor its derived noise-stress data are included here. Before future cross-dataset training, audit overlaps and patient identities separately.

Select non-overlapping 8 s homogeneous windows on source grid, up to 4 blocks per recording/class and 8 windows per block: maximum 1,728 windows (3.84 hours). Reproducible seeded block sampling; real counts may be lower. Do not sample from annotation gaps. Because of class caps, selection of selected annotated segments and exclusion of transition windows, the dataset is a class-enriched pilot, **not a representative estimate of 24-hour coverage**. Report actual accepted counts by record/class and excluded nonfinite windows; fail on truncated inputs, inconsistent metadata or absent training classes.

## Two experimental models

- SQI reference: 14 signal features: amplitude, variability, first differences, flat/extreme fraction, spectral fractions and spectral entropy. train-only scaling, class-weighted logistic regression. Export numeric parameters/feature names.
- H1 CNN: the M0 ResNet-style encoder architecture (32 channels), fixed asinh input transform retaining relative amplitude information, mean/max temporal pooling, independent three-class projection; weighted cross-entropy, AdamW, gradient clipping. 12 epochs, batch 24, LR 3e-4. Not dense samplewise labels or joint multitask training yet. Encoder checkpoint can initialize subsequent shared-encoder experiments; future joint training must re-evaluate H1 to detect negative transfer.

## Evaluation and experiment tracking

Validation macro-F1 over present reference classes selects checkpoint; missing classes identified. Three-class macro-F1 reported only when all three reference classes appear. Test is untouched by model selection, evaluated only after the best epoch. Report confusion matrix, accuracy, precision, recall, F1, false acceptance of class 3 as class 1/2, false rejection of class 1/2 into class 3, and subject-level metrics. Class caps distort prevalence-dependent metrics. No clinical acceptance thresholds, no external-device generalization, no confidence calibration, and no continuous stream claims.

Drive: datasets/butqdb/1.0.0/<run> stores compressed windows.npz and manifest.json; experiments/<run> stores run_manifest.json, history.json, last.pt, best_model.pt, sqi_baseline.json, predictions.json, metrics.json. Each epoch writes checkpoint atomically (model, optimizer, best model/history, CPU/CUDA random state). Resume requires exact experiment identity (dataset manifest/hash, config, Git commit, package versions, GPU/CPU/environment); keep original paths. Resume only the last completed epoch. No AMP/scheduler yet. GitHub only stores code/configs/tests, not data or experiment outputs.

## Gate

1. Local deterministic contract tests + mocked data path; check Python and notebook code cells compile.
2. Colab tests including Torch forward/backward, actual PhysioNet retrieval/label coverage, immutable manifest and confirmed subject separation.
3. Run H1 and SQI; inspect actual held-out metrics and error examples, not a performance promise; review quality transitions, motion, rare severe artifacts and downstream QRS impact.
4. Then H2 learned QRS; separate MIT-BIH patient split and independent test. Design noise robustness and Holter/other wearable external validation before deployment.
