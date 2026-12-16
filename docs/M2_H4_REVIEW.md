# M2 H4 — first completed and artifact-reproduced experiment

Date 2026-12-16. Run `m2_h4_20261216T100316Z_70c154cc`, source commit `bba32b1d560c1903441f61db56ec09fc21041ac9ccf42ec51c24382b97c30a13`. Tesla T4, 70,534 parameters, 15 epochs, validation macro-F1 selected epoch 6. Direct Drive read: run manifest, metrics, history, both prediction files, embedding index and embedding archive. H2 cache/hash/split and immutable H2 prediction identities verified. All oracle/cascade per-subject, record and aggregate classification metrics reproduced from saved predictions; all 17,864 embedding rows match the native reference coordinates and labels, finite 128-d unit vectors with matching archive SHA-256. Both checkpoint files exist; checkpoint bytes/inference not independently loaded at this review. Not a clinical performance claim.

| Evaluation mode | Validation macro-F1 | Test macro-F1 | Test micro-F1 |
|---|---:|---:|---:|
| Reference points, neural H4 | 43.09% | 45.78% | 80.38% |
| Reference points, logistic baseline | 40.82% | 44.09% | 58.38% |
| XQRS→H4, true cascade | 41.58% | 45.20% | 80.01% |
| Learned H2→H4, true cascade | 42.91% | 42.69% | 74.66% |

Macro-F1 over reference-present classes only. U has no validation/test reference support. H4 reference points use true centers and RR; not detected-mode performance. Both cascades reproduce H2 location counts at 50 ms and count unmatched observations as errors. Frozen H2 test results were already reviewed.

| Coarse class | Test support | Neural precision | Neural recall | Neural F1 | Logistic F1 |
|---|---:|---:|---:|---:|---:|
| N | 2515 | 97.56% | 78.05% | 86.72% | 67.95% |
| S | 18 | 0% | 0% | 0% | 1.88% |
| V | 256 | 31.36% | 84.77% | 45.78% | 70.67% |
| F | 6 | 0% | 0% | 0% | 0.38% |
| P | 350 | 93.55% | 99.43% | 96.40% | 79.59% |
| U | 0 | unavailable | unavailable | unavailable | no reference support |

H4 is **not accepted as a classifier**: 461 of 2,515 N references are called V. In 475 neural V false positives, 316 are on public record 118 and 147 on 203 (descriptive observations only); this concentration suggests patient-specific morphology or distribution shift, not a proven cause. V logistic F1 70.67% actually exceeds neural 45.78%, so neither averaged accuracy nor model sophistication justifies preferring one universally. S 0/18 correct; F 0/6; val S=2/F=3, U=train 5 only. Rare-class estimates and selection are unstable. H2 locator and H4 classifier need further independent development.

## Decision and next work

- Freeze first-pilot checkpoint/predictions/split, no tuning on reviewed test. Keep XQRS as current research locator given H2 comparison.
- H5 can use the archived 128-d morphology embedding, but compare to non-learned waveform baseline; no H4 predicted labels determine clusters, no automatic relabeling, no noise/clinical accuracy claims. H5 measures grouping/coverage/conflicts, not replacing H4 classification.
- Further H4 development: obtain representative independently licensed annotated data with sufficient S/F/V patients, use group-aware validation before architecture or loss comparison, assess within-patient morphology versus RR and cross-lead shift, audit N/V hard negatives and class weights on train/validation only, calibrate confidence and assess rejection/error coverage; keep untouched external patients for confirmation. Do not infer detailed diagnoses from coarse project-local categories.
