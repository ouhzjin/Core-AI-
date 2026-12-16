# Project state — M0–M3 H6 pilots reviewed, H7 ready

**Date:** 2026-12-16
**Current milestone:** M3 — H6 actual pure-window experiment reviewed; H7 frozen model continuous AF candidate event pilot ready for Colab. No clinical module acceptance.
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

## M3 H6 actual experiment

- Run `m3_h6_20261216T103633Z_369b97a1`, Tesla T4, 133,956 parameters, 12 epochs, waveform best 9, fusion best 1. Actual 1,236 pure windows (716/250/270) from fixed 12/4/4 AFDB records; independent patient identity unverified. Actual cache, all declared artifact and metrics hashes, validation-selected epochs, scaler, recorded predictions and every aggregate/per-record/RR subgroup score audited. RR probabilities exactly reproduced; neural checkpoint bytes verified, neural inference not rerun locally.
- Test macro-F1: RR logistic 86.43%, waveform 71.90%, fusion 67.94%. AFIB TP/FN: 135/18, 112/41, 81/72; RR comparator preferred for pilot; no retuning on viewed test. H6 not accepted clinically. [H6 review](M3_H6_REVIEW.md).

## M3 H7 continuous event pilot

- Frozen H6 model audit and checkpoint reproduction, label-independent 3×1 h excerpt selection on each existing 4+4 held-out (H6-exposed) record, 30s/15s score fusion, hard abstention, fixed/validation-only selected hysteresis, native time/event scoring, censored edges, artifact hashes and resume implemented. No new neural training or independent test claim.
- Local 78 tests: 73 passed, 5 skipped (Torch/WFDB unavailable). Synthetic H7 workflow/interruption resume tested; actual H6 non-neural audit passed. New real H7 checkpoint re-inference and continuous signals pending Colab. See [H7 protocol](M3_H7_PROTOCOL.md), `configs/m3_events.json`, `notebooks/07_event_pilot.ipynb`.
- H3, H4 improvement, H8/H9, full-record/independent/wearable validation pending. No AF burden/clinical diagnosis or deployment claim.
