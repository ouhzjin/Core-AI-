# M1a / H1 first cloud experiment — reviewed

Date: 2026-12-16. Run: m1_h1_20261216T072620Z_926efcc4.
Code: 9767522f7cbb941d3b25e1cb95dfcaeb5c162ca98ec18b20bc97b4ad9679bbac.
Research only. Source: BUT QDB 1.0.0 (DOI 10.13026/kah4-0w24; CC BY 4.0).
Artifacts remain in authorized project Drive; this is a manually reviewed aggregate summary, not raw data, model weights or experiment output.

## Verified facts

- Actual cloud T4 GPU, Python 3.13.18, Torch 2.14.1+cu130, WFDB 4.3.1, sklearn 1.6.1. Report status passed; model, SQI artifact, final predictions and checkpoint present. Neural 27,523 parameters; 12 epochs, best epoch 6.
- 18 source records, 15 subjects, 820 valid 8-second windows (=109.33 minutes), zero nonfinite selected windows. Manifest and NPZ SHA-256 match the training report and Drive file metadata. Verified all original source intervals nonoverlapping and no patient across splits; validation/test predictions align to manifest. Class order 1/2/3.
- Train: 9 subjects, 466 windows (258/144/64); validation: 3 subjects, 145 windows (66/47/32); test: 3 subjects, 209 windows (90/55/64). All three classes present overall in each split. The test class 3 reference originates from only 2 subjects, and validation class 3 only 1 subject.
- Resume path exists and saved checkpoint present, but actual interrupted/resumed training not yet verified. No separately persisted Colab unit-test transcript was reviewed.

| Metric | SQI | H1 CNN |
|---|---:|---:|
| Validation accuracy | 84.83% | 80.00% |
| Validation macro-F1 | 84.45% | 82.89% |
| Test accuracy | 80.86% | 74.16% |
| Test macro-F1 | 81.19% | 73.82% |
| Test class 1 F1 | 74.13% | 70.89% |
| Test class 2 F1 | 87.39% | 56.45% |
| Test class 3 F1 | 82.05% | 94.12% |
| Test class 3 misclassified as 1/2 | 0/64 | 0/64 |
| Test class 1/2 misclassified as 3 | 28/145 (19.31%) | 8/145 (5.52%) |

Rows/reference and columns/prediction in order 1,2,3. SQI test confusion matrix [[53,12,25],[0,52,3],[0,0,64]]; CNN [[56,34,0],[12,35,8],[0,0,64]]. CNN loss fell from 0.9094 to 0.1968 while validation macro-F1 peaked at epoch 6 then fell to 0.7503: signs of overfitting.

## Interpretation and decision

SQI macro-F1 wins overall, but rejects more source quality classes 1/2 as 3. The algorithms disagree on 69/209 test windows; 26 CNN-only correct, 40 SQI-only correct, 14 both wrong (post-hoc descriptive review, not a fusion rule). Subject heterogeneity is material: one held-out record's 32 class-1 windows were all misclassified by SQI, whereas CNN recognized 24; another had all 26 class-1 windows mapped to class 2 by CNN, while SQI got 21. Confidence is uncalibrated. No inference of causal noise types or diagnoses.

H1 research feasibility gate passed, not operational quality gating. Freeze this reviewed test set and model v1. Do not adjust thresholds or choose a fusion on the already examined test data and then call it independent. Future H1v2: larger labelled, transition-inclusive, device-diverse data; subject-level validation, independently held external evaluation, SQI/CNN fusion and calibration; check downstream QRS performance instead of treating source class as a clinical guarantee. Specifically separate rhythm and morphology usability targets and noise types. Preserve raw signals for review. Strong false-accept result in a tiny, class-capped test does not prove safety or performance on continuous 24h records.

Proceed with separate H2 QRS baseline/training research without using unvalidated H1 predictions to remove samples. Joint optimization and production remain out of scope.
