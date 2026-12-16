# M1b H2 — first Colab experiment independently reproduced

Date: 2026-12-16. Run: `m1_h2_20261216T083415Z_4c68b91e`. Screenshots first confirmed execution; subsequent authenticated Drive access verified manifest, metrics, history, frozen predictions and the actual cached public research signal. Both `best_model.pt` and `last.pt` exist; weights were not loaded and neural inference was not rerun. Completion is not a clinical or model acceptance gate.

Source protocol: [M1_H2_PROTOCOL.md](M1_H2_PROTOCOL.md). Actual Drive code revision `80fd6a3a763a79d01ec84d0271bcb83ec3cff20129092a59a94c3bf09eb0bfc5`, Tesla T4, 42,017 parameters, 12 epochs, best epoch 12 and threshold 0.7 selected on validation only. The dataset manifest and records.npz SHA-256 match the run metrics, the frozen patient split matches, histories/manifests agree, and re-scoring frozen predictions reproduces all eight aggregate rows (TP/FP/FN and timing metrics) below. Scope: first 300s of MIT-BIH 1.0.0, native lead 0, 47 records/46 patient groups, record 207 excluded, fixed 30/8/8 group split; 14,100 recorded seconds, 81.325 masked seconds (99.42% scorable time), 17,864 scored reference beats of 17,941. No patient-independent external cohort or real-time evaluation.

| Split | Method | Tolerance | TP | FP | FN | Se (%) | PPV (%) | F1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| validation | neural | 50ms | 2957 | 9 | 4 | 99.8649 | 99.6966 | 99.7807 |
| validation | XQRS | 50ms | 2927 | 10 | 34 | 98.8517 | 99.6595 | 99.2540 |
| validation | neural | 150ms | 2961 | 5 | 0 | 100.0000 | 99.8314 | 99.9156 |
| validation | XQRS | 150ms | 2937 | 0 | 24 | 99.1895 | 100.0000 | 99.5931 |
| test | neural | 50ms | 2901 | 48 | 244 | 92.2417 | 98.3723 | 95.2084 |
| test | XQRS | 50ms | 3114 | 3 | 31 | 99.0143 | 99.9038 | 99.4570 |
| test | neural | 150ms | 2940 | 9 | 205 | 93.4817 | 99.6948 | 96.4883 |
| test | XQRS | 150ms | 3116 | 1 | 29 | 99.0779 | 99.9679 | 99.5209 |

The neural model leads on validation, but falls behind XQRS on held-out test by 4.2486 percentage points F1 at 50ms and misses 244 vs 31. At 150ms it still misses 205 vs 29. Matched-beat 50ms test timing MAE is approximately 6.68ms neural vs 4.91ms XQRS; matched-only error excludes misses. The discrepancy could reflect subject/morphology distribution shift, noisy recordings, training sample imbalance, threshold/refractory or model errors; aggregate scores alone do not prove a cause.

## Failure distribution and class support (50ms test)

- 197 of 244 neural misses (80.7%) occur on record 114 (native first lead V5; 78/275 detected, 28.36% sensitivity); XQRS detects all 275 in that record. The neural model's next largest missed count is record 233 (36 missed, 36 FP). Record 114 is one V5 example, not proof the lead alone explains the failure: each split contains one V5 record, all remaining first leads are MLII. Analyze on the reviewed holdout descriptively only; don't tune thresholds or model against it.
- Neural misses 203/2,515 N and 41/256 V; XQRS misses 1/2,515 N and 30/256 V. V sensitivity is 83.98% neural vs 88.28% XQRS, so neither detector is an adequate universal baseline for ventricular ectopy. S and F support is only 18 and 6 on test, respectively; perfect detection here is not proof of robustness. U has no test reference.
- Actual H4 oracle extraction preflight reuses exactly the scored H2 centers; frozen detector crops complete inside score scope. Training/validation/test total 11,758 / 2,961 / 3,145 beats. Val S only 2, F only 3; U absent from both validation/test and only 5 train. Report instability; do not swap groups or tune on this reviewed test. The initial H4 training-only logistic preprocessing fit and probability matrix shapes were checked locally on the real cache, but no H4 performance was reported or selected.

## Research decision

- Freeze this result and both prediction sets, do not tune epoch/threshold on the reviewed test split.
- Prefer XQRS as the present research localization baseline for downstream cascade comparisons, not a clinical or universal detector claim. Independently train H4 on reference centers with the same patient groups; score both frozen localization cascades as well as reference-centered classification.
- Manifest/cache integrity, frozen prediction scores and aggregate failure distribution checked; model weights and real interrupted resume not exercised. H4 notebook repeats the cache/split audit before training and verifies cascade location counts against frozen H2 results.
- H2 next design experiment: pre-register group-aware validation and more diverse training including wide/low-amplitude/inverted/paced morphology, appropriate artifact stress tests, investigate threshold/refractory and multiscale features on train/validation only. New independent external patients/dataset are required for improved variant comparison after this test result has been reviewed.
- H1 and H2 remain separate (no H1-based filtering). No H3 delineation, real-time wearable, or clinical performance gate yet.
