# H3_TRAIN actual run review — 2026-12-17

Run `m4_h3_train_20261217T040432Z_b76748e5`, code commit `9d2e5939fe8d703d1567749e19ab5e6dccb744b01807ee5627a12f214f49c775`. Native 500 Hz static LUDB lead II, 138/29/30 records with three incomplete annotation records excluded. CPU, 78,722 parameters, 12 epochs; 67.34 s from start to complete. Independently verified five artifact hashes, source dataset hashes/record membership, source targets and mask counts, positive loss weights, 12 history entries, validation-selected epoch 12 and threshold .65, all 59 archived record scores and split/class aggregates from native candidate coordinates. Checkpoint bytes verified, not locally deserialized/inference-rerun (PyTorch unavailable); validation threshold trial probabilities and losses not independently regenerated. Train mean batch loss 1.57120→.48129; validation loss 1.42638→.51261.

| Test | TP | FP | FN | Unassessed | Precision | Recall | F1 | Onset/peak/offset MAE ms (matched) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| P | 195 | 67 | 3 | 439 | 74.43% | 98.48% | 84.78% | 9.28 / 3.07 / 7.56 |
| QRS | 272 | 14 | 4 | 65 | 95.10% | 98.55% | 96.80% | 8.24 / 2.78 / 7.68 |
| T | 222 | 49 | 24 | 137 | 81.92% | 90.24% | 85.88% | 14.95 / 9.31 / 14.14 |
| Micro | 689 | 130 | 31 | 641 | 84.13% | 95.69% | 89.54% | 10.70 / 4.96 / 9.73 |

Validation macro-F1 87.38%, test 89.15%. Test 1,460 total candidates, 641 unassessed; the accuracy of unassessed candidates is unknown, not negatives or TPs. Test duration MAE P/QRS/T 13.81/11.14/23.19 ms conditional on matched waves. All metrics reference-scoped, no evidence of clinical measurement or generalized long-record/wearable performance. Freeze held-out outputs; no test-driven tuning on these records. H3_MEASURE strictly associates full predicted wave lists without evaluation-scope information; reference is used only retrospectively to score coverage/errors. First local preflight shows severe P/T association limitations, requiring future development and new held-out data.
