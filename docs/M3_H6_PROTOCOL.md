# M3 / H6 independent rhythm candidate pilot — v0.1

## Goal and source

Compare three AFIB candidate classifiers on **pure 30 s source-labelled windows**, deliberately independent of unaccepted H1/H2/H4 predictions. This is not a diagnostic product, continuous segmentation, AF burden, AFL recognition, H7 event boundary, or clinical validation.

Source: [MIT-BIH Atrial Fibrillation Database v1.0.0](https://physionet.org/content/afdb/1.0.0/), DOI 10.13026/C2MW2D, Open Data Commons Attribution v1.0. Source describes 25 long recordings, 23 with two ECG signals at 250 Hz, manually produced rhythm annotations. Use original channel 0, recorded physical unit and native coordinates; convert ECG to mV. Do not use automatically generated .qrs or corrected .qrsc beat files. No pretrained H2/H4 or labels from another database used. Exclude annotation-only 00735/03665; conservatively exclude entire 04043/08405/08434 recordings because the source documents missing ECG blocks. This sacrifices coverage and does not establish robustness to signal dropout.

- Fixed 12/4/4 disjoint recording groups in config, seed 20261216, assigned independently of model results. Public metadata does not establish a complete patient-identity mapping; recording ID is a **proxy**, not verified person independent. Cross-database patient overlap remains unverified and therefore no mixed training, transfer learning or cross-dataset validation claim.
- Rhythm '+' annotation active state defines half-open native intervals. Before first marker, any unknown marker, explicit AFL/J, out-of-scope and mixed/boundary windows are not targets. '(AFIB' -> 1; '(N' -> 0 means other rhythms per source, NOT sinus or healthy. Duplicate conflicting markers fail.
- Global aligned nonoverlapping 30 s windows fully within one eligible source interval. At most 10 blocks per class/record, evenly spaced over chronological candidates, max 4 windows per block. At most 80 windows/record and 1600 overall, 800 minutes, bounded requested reads (not necessarily total HTTP transfers). Unsampled windows do not count as negatives. Each split must contain both classes; no resplitting after test viewing.
- Nonfinite windows or exact constant stretches >=0.5 s rejected and logged. Not exhaustive H1 or wearable signal quality; remaining artifacts possible. Native lead/unit preserved; record/source intervals, selected blocks, exclusions, labels, coordinates, data hash, code version, dependency versions saved to dataset manifest. XQRS per window only; short edge effects and missing RR explicitly reported.

## Comparison and training

1. Logistic regression on RR features: rate, mean/median/std/CV of RR, RMSSD, pNN50, median absolute adjacent interval difference, explicit validity indicator. RR quantities in seconds, rate in Hz. Fewer than 4 RR intervals or detector failures use zero placeholders with status/mask; not legitimate measured zeros. StandardScaler and class balancing fit on train only.
2. Waveform CNN with local centering/scaling, strided/dilated convolution and temporal pooling; raw-only head at inference.
3. Fusion head combines waveform representation with standardized RR. Both neural heads share the waveform encoder; jointly trained with equal weighted CE losses (inverse-square-root train class counts); this is not an independent raw-only *training* ablation. AdamW, 12 epochs, batch 32, fixed seed. Best checkpoint stored separately for each head via validation macro-F1, earliest ties. AFIB score threshold 0.5 predeclared for all methods, no calibration.

Report each method on validation/test: confusion, support, sensitivity, specificity, precision, AFIB-F1, macro-F1, accuracy, AUROC/AP, per record and RR-valid/missing groups. Single-class record AUROC/AP/macro-F1 undefined -> null. Frozen predictions by original coordinates and report hashes. No estimate of population prevalence or clinical burden from class-capped, discontiguous samples.

## Execution and gate

Open `notebooks/06_rhythm_train.ipynb`; create independent private Drive dataset and experiment; unit checks, actual preparation, GPU training. Save manifest, metrics, history, predictions, baseline parameters, best_waveform.pt, best_fusion.pt, last.pt and plot; no outputs in public repository. Interrupted training can resume from last.pt with same run/cache/commit/environment; incomplete dataset preparation requires new path. Before proceeding: confirm source/query success, cache and split identities, labels and missing flags, real model execution and heterogeneity. Recompute held-out metrics from actual saved predictions and inspect record-level errors; only then start H7 full-sequence boundary design. H3, H4 improvement, AFL/other rhythm classes, H8/H9, long continuous and wearable-specific validation remain open.

Local verification 2026-12-16: 67 tests discovered, 62 passed, 5 skipped for unavailable PyTorch (including synthetic H6 forward/backward and interrupted training/restore tests). Mocked AFDB cache IO covers all 20 record groups and hash rejection; no local real AFDB download or physiological training occurred. Colab actual data and GPU execution pending.
