# M3 H6 actual Colab experiment — reviewed 2026-12-16

Run `m3_h6_20261216T103633Z_369b97a1`, code `07dee44af7315d128aa33c4e1091b14dd7ba20a27d4a2069e92f589bf35d12ea`, Tesla T4, 133,956 parameters, 12 epochs. AFDB v1.0.0, 20 records, 1,236 selected 30s windows, 250Hz physical mV. Actual cache and all six declared artifact SHA-256 hashes, metrics/manifest identity, fixed record split, labels/range provenance, validation-selected epochs, train-only scaler, actual saved predictions and all aggregate/record/RR-status scores independently verified. All 520 held-out rows match exact manifest order; RR logistic probability reconstructed with max absolute difference 0 using original float32 scaler operation. Checkpoint bytes verified, no local neural inference (PyTorch unavailable); H7 will reload and reproduce all 520 actual held-out rows before continuous inference.

| Split | Record groups | Other rhythm N | AFIB | RR valid |
|---|---:|---:|---:|---:|
| Train | 12 | 431 | 285 | 716/716 |
| Validation | 4 | 111 | 139 | 249/250 |
| Test | 4 | 117 | 153 | 270/270 |

Best waveform epoch 9; fusion epoch 1. Threshold 0.5 across all methods. No changes after observing test.

| Split/method | TP / FP / FN / TN | Macro-F1 | AFIB F1 | Sensitivity | Specificity | AUROC |
|---|---|---:|---:|---:|---:|---:|
| Val RR logistic | 129 / 0 / 10 / 111 | 95.98% | 96.27% | 92.81% | 100% | 99.58% |
| Val waveform | 84 / 4 / 55 / 107 | 76.20% | 74.01% | 60.43% | 96.40% | 82.00% |
| Val fusion | 125 / 0 / 14 / 111 | 94.38% | 94.70% | 89.93% | 100% | 99.36% |
| Test RR logistic | 135 / 18 / 18 / 99 | 86.43% | 88.24% | 88.24% | 84.62% | 88.58% |
| Test waveform | 112 / 34 / 41 / 83 | 71.90% | 74.92% | 73.20% | 70.94% | 83.48% |
| Test fusion | 81 / 14 / 72 / 103 | 67.94% | 65.32% | 52.94% | 88.03% | 87.69% |

Record heterogeneity: test 07859 has only 38 positive windows; RR detects 37, waveform 7, fusion 4. Record 06995 accounts for 13/18 RR baseline FP and 30/34 waveform FP. Fusion best epoch 1 and validation-to-test drop are compatible with overfitting and/or record shift, not causal proof. No per-record threshold tuning. Test has only 4 record groups, patient identity mapping unavailable; class-capped pure-window results not continuous or clinical validation. Other rhythm N is not sinus rhythm.

Proceed to H7 frozen model comparator only: retain all three methods, prioritize RR research baseline based on validation/test descriptive ranking. Use validation only for event rule selection and retain fixed comparator. Same H6-exposed record groups, so H7 not independent external evidence. H6 classifiers remain unaccepted for clinical use. No episode duration or clinical AF burden from H6.
