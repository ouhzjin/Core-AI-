# Project state — M0–M2 pilots reviewed, M3 H6 ready

**Date:** 2026-12-16
**Current milestone:** M3 — H5 actual experiment reviewed; independent H6 pure-window rhythm pilot ready for Colab. H1/H2/H4/H5 not clinically finalized.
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

## M2 H4 actual experiment

- Run `m2_h4_20261216T100316Z_70c154cc`, Tesla T4, 70,534 parameters, 15 epochs, best epoch 6. Run/metrics/history/H2 cache and prediction identities verified. All oracle and two cascade aggregate/per-subject/record classification scores reconstructed from actual saved predictions. 17,864 archived 128-d embedding rows finite/unit-normalized, coordinate/label index and hash verified. Checkpoints exist; bytes/inference not rerun yet.
- Held-out reference-point test accuracy 80.38%, macro-F1 45.78% (logistic baseline 44.09% macro); XQRS cascade macro-F1 45.20%, learned H2 cascade 42.69%. S 0/18, F 0/6, V recall 84.77%, precision 31.36%; logistic V F1 70.67% versus neural 45.78%. Not accepted as a classifier. No automatic template class transfer. Test supports only five classes; U absent. See [H4 review](M2_H4_REVIEW.md).

## M2 H5 actual experiment

- Run `m2_h5_20261216T101829Z_e03cea9e`, Tesla T4; actual seven template artifacts, 158 record-method evaluations, source/cache/manifest hashes, coordinates, membership and recomputed scores verified. Colab H4 reload and frozen predictions: zero max abs difference; no local neural inference rerun. See [H5 review](M2_H5_REVIEW.md).
- Train thresholds waveform .90 / embedding .80. XQRS test waveform 161 review units, pair F1 64.15%, purity 99.26%, repeated coverage 97.37%; embedding 346 units, pair F1 40.15%, purity 99.33%, coverage 92.20%. Proxy reference agreement, not morphology ground truth. Mixed units include 16/18 vs 15/18 S; no auto relabel. Prefer waveform research baseline; freeze test results.

## M3 H6 independent rhythm pilot

| Item | State |
|---|---|
| AFDB v1.0.0 source/label protocol and pre-fixed 12/4/4 record groups | implemented; patient identity unverified |
| Bounded pure-window native ECG ingestion, explicit unavailable/mixed windows, hash validation | implemented; mocked tests only |
| XQRS RR logistic, shared waveform encoder and separate waveform/fusion heads | implemented |
| Validation-only checkpoint selection, per-record and missing-RR scores | implemented |
| Real AFDB ingestion and independent GPU training | pending Colab |
| H3, H4 improvement, H7 event boundary, H8, H9, clinical/continuous/wearable validation | pending |

See [H6 protocol](M3_H6_PROTOCOL.md), `configs/m3_rhythm.json`, `notebooks/06_rhythm_train.ipynb`. Local 67 tests discovered, 62 passed and 5 skipped (PyTorch unavailable). Notebook source compiled; actual H6 GPU and real AFDB ingestion pending. No clinical performance or acceptance.
