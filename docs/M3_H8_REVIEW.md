# M3 H8 actual artifact review — 2026-12-17

User completed Colab run `m3_h8_20261217T014913Z_ef6f140d` at source commit `ce49b495099115cefd82fc6c421c9d5cb290ce15e35941901c5cf4ad98444365`. Metrics SHA256: `0280d0ff4c4c5575764f9847a5026b5aa08560cd747f047c9bc42b3f4fc8e0f8`. The run manifest points to the same metrics hash. All 19 declared JSON artifact hashes matched. Independently re-ran H8 using actual frozen H2 dataset, H2 and H4 archives; all 19 hashes, reference reports and full scoring reports exactly reproduced. No patient data, original observations, weights or generated results are committed.

Reference proxy events: train 161, validation 33, test 36; test support 8 records, only 3 with patterns. All 36 test reference proxy events are V coarse-class patterns (8 bigeminy, 3 trigeminy, 20 pairs, 5 triplets, zero 4+ runs). No S-pattern support in validation/test. These are annotation-derived deterministic patterns, not independently reviewed rhythm diagnoses.

| Test path | Exact argmax TP/FP/FN | Exact argmax F1 | Exact 0.7 score F1 | Relaxed argmax F1 |
|---|---:|---:|---:|---:|
| Oracle logistic | 15/111/21 | 18.52% | 17.19% | 18.52% |
| Oracle neural | 20/68/16 | 32.26% | 29.70% | 32.26% |
| XQRS→H4 | 16/76/20 | 25.00% | 23.76% | 25.00% |
| H2 neural→H4 | 13/65/23 | 22.81% | 17.82% | 29.82% |

XQRS/H4 usable-reference pattern coverage drops from 96.13% to 81.03% when the fixed 0.7 gate is applied; relaxed F1 rises to 29.70%, but strict F1 falls. No post-test gate selection. Exact and relaxed matches differ; neither is a clinical episode assessment.

**Decision:** infrastructure reproduction passed; H8 algorithm not accepted. Keep all candidates review-only. Major issues: limited support, classification and missed-beat propagation, boundary censorship, weak exact member detection. H9 should preserve evidence and explicitly show rejection/coverage rather than auto-confirming events. Later broaden annotation support and use independent record/patient partitions, improve localization and minority class classification, then validate event rules independently.
