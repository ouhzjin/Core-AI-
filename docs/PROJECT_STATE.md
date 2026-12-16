# Project state — M0 verified, M1a reviewed, M1b H2 artifact-reviewed, M2 H4 ready for GPU trial

**Date:** 2026-12-16
**Current milestone:** M2 — independent H4 classification following H2 artifact review. H1/H2 pilots not clinically finalized.
**Clinical status:** research prototype only; no validated clinical performance or clinical deployment.

## M0 actual cloud execution

- Canonical starting code: c4bf99a662292428a9e573e05a936709356e834eb92cfcc827618bb3248b1e8e.
- 2026-12-16 M0 environment report (04:10 UTC): Tesla T4, CUDA available, Python 3.13.18, Torch 2.14.1+cu130, WFDB 4.3.1; one synthetic optimizer step finite, 30,030 parameters. Not physiological model training.
- M0 public smoke (04:11 UTC): four MIT-BIH records 100/105/119/200, first 300 seconds each, native 360 Hz MLII, 150 ms match tolerance, XQRS baseline; 1546 TP, 1 FP, 1 FN, F1 99.935%, no run errors. Selected pilot only, not independent clinical validation or a trained model.
- Colab/Gemini import-path fix synced to main in 020c4e8a4921de21fa3877d19a5a02aad623b2cdda348d700ee8cbcce6ca80d3, verified 19 source cells equal to saved Drive notebook. M0_START_HERE current source preserves fix and omits saved cell outputs. No historical rewrite.
- M0 gate: actual reports and plot verified in Drive. GitHub stores source only going forward; outputs in the private project Drive.

## M1a H1 actual cloud experiment

- Run m1_h1_20261216T072620Z_926efcc4 on Tesla T4, code 9767522f7cbb941d3b25e1cb95dfcaeb5c162ca98ec18b20bc97b4ad9679bbac. BUT QDB expert consensus, 820 windows / 18 recordings / 15 subjects. Dataset and manifest hashes verified, patient isolation and source-coordinate nonoverlap verified.
- 466 train, 145 validation, 209 test windows; 9/3/3 subjects. 12 epochs, best CNN epoch 6. Test macro-F1: SQI 81.19%, CNN 73.82%; class 3 false acceptance 0/64 both, class 1/2 false rejection 28/145 SQI vs 8/145 CNN. Subject heterogeneity and overfitting indicate more H1 work. Test only 3 subjects, rare poor-quality support from 2 subjects. Not clinical evidence.
- First H1 baseline frozen. Model and epoch checkpoint present; real interrupted resume unverified. No testing thresholds tuned on examined holdout. See [M1_H1_REVIEW.md](M1_H1_REVIEW.md).

## M1b H2 first experiment

- User-confirmed run `m1_h2_20261216T083415Z_4c68b91e`; Colab execution, actual manifest/cache SHA-256, patient split, training history and frozen predictions verified through authenticated Drive. Best epoch 12, threshold 0.7, Tesla T4. Recomputed all eight result rows; checkpoints present but not loaded; no new model inference or resume verification.
- Validation 50ms F1: neural 99.78%, XQRS 99.25%; test 50ms F1: neural 95.21%, XQRS 99.46% (neural: 2901/48/244 TP/FP/FN; XQRS: 3114/3/31). Test 150ms F1: neural 96.49%, XQRS 99.52%. Neural generalization is inadequate relative to this baseline. Freeze both predictions, do not tune on reviewed test. Prefer XQRS for pilot cascade comparison; no clinical acceptance. See [H2 review](M1_H2_REVIEW.md).
- H2 source protocol: 47 records / 46 groups (30/8/8), M0 exposed records train only, first 300s, native channel 0, record 207 excluded. Verified scored time 14,018.675 / 14,100 s and 17,864 / 17,941 reference beats. Record 114 (V5 first lead) accounts for 197 / 244 neural misses; V sensitivity 83.98% neural / 88.28% XQRS. Descriptive, no tuning on reviewed test. H4 audit repeats cache and frozen metric checks.

## M2 H4 / H5 precursor

| Item | State |
|---|---|
| Reference-centred H4 morphology/RR and six-class training | implemented |
| Patient separation, explicit missing-class support, train-only baseline | implemented and deterministic tests |
| XQRS and neural H2 cascades, matched-only and true end-to-end scores | implemented, frozen location counts verified at runtime |
| 128-d morphology embedding/index for H5, provenance and checkpoint | implemented; embedding quality not evaluated |
| Colab entry | 05_beat_train.ipynb |
| H4 GPU training and held-out metrics | pending |
| H3 delineation / H5 clustering / H6-H9 / external validation | pending |

This is source-code progress, not verified H4 training or template performance. H2 holdout already reviewed, so external validation remains essential. See [H4 protocol](M2_H4_PROTOCOL.md).

Local checks: 50 tests discovered, 47 passed, 3 Torch-dependent tests skipped locally (PyTorch unavailable). Notebook source code and modules compile. Real H2 cache preflight: 11,758 / 2,961 / 3,145 H4 reference-centered beats; both frozen detector crops and training-only logistic feature pipeline verified. Validation S=2, F=3, U absent from both validation/test; rare-class generalization cannot be established. Actual GPU tests/training and resume continuity need Colab validation.
