# M2 H4 — patient-held-out beat classification and H5 embedding precursor

Research scope, not a medical diagnostic system. Based on the H2 source protocol and first review ([M1_H2_REVIEW.md](M1_H2_REVIEW.md)); code and configuration are versioned. H4 standalone training deliberately precedes joint fine-tuning and H3 delineation.

## Inputs, masks and labels

Reuse the immutable H2 dataset (no new download), original sample coordinates (native 360 Hz), 250 Hz work signal in mV, lead, subject and record identifiers. 47 records/46 groups, 30/8/8 split; prior M0 records remain train only. The H2 cache's coarse project-specific N/S/V/F/P/U reference labels are inherited; retain original annotation provenance via its source hash. Individual original WFDB beat symbols are not separately exported by this cache. Do not call N sinus, S PAC or V PVC without finer clinical labels. Not AAMI EC57 class scoring.

Reference centers are eligible inside the frozen H2 scoring mask, with complete fixed crop. Explicit exclusion counts and source-mask fraction in each crop are saved. Do not infer missing labels or use H1 filter predictions; the source mask is a research reference-defined scope, unavailable for clinical inference. Crops can border unknown intervals; report fraction rather than claim clean morphology. From 90 samples (360 ms) before to 110 samples (440 ms) after center, half-open 200-sample/0.8s crop. True reference centers and RR are used only for reference-centered (oracle) training/evaluation. For detected mode, centers and RR are computed from each frozen detector's own coordinates; RR cannot cross source-mask gaps. Eight RR features (seconds, ratio to local median and masks), up to four adjacent intervals per side, capped at 5 s / ratio 5 for model inputs. Offline future context is not a causal wearable implementation.

Actual audited H2 cache reference counts:

| Split | N | S | V | F | P | U | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 10019 | 257 | 675 | 170 | 632 | 5 | 11758 |
| validation | 2593 | 2 | 97 | 3 | 266 | 0 | 2961 |
| test | 2515 | 18 | 256 | 6 | 350 | 0 | 3145 |

Rare-class support, especially S/F on validation and missing U on validation/test, severely limits model selection and comparison. Keep the frozen split for this first feasibility pilot; later train/validation group-aware development and independent external validation need more representative patients; do not optimize based on this reviewed test.

## H4 model and comparator

- Initial 32-channel dilated residual ECG encoder, pooled morphology features, 128-dimensional L2-normalized morphology embedding, independent RR MLP, six-class classifier.
- Train-only class activity mask: classes missing in training are unavailable, not absorbed into U/N. Inverse-square-root class count weights for cross entropy, AdamW 3e-4, 15 epochs, batch 128, fixed seed. Fit only train; choose epoch by validation macro-F1 for reference-present classes; cannot select using test. Numerical outputs uncalibrated.
- Comparator: train-only standardization and class-balanced logistic regression on 40 pooled waveform values, four amplitude/change statistics, eight RR features.
- H5 embedding/row index exported by original split, with artifact hash. This is supervised morphology feature learning, not verified morphology clustering or contrastive training yet. H5 must fit/tune only on train/validation. No patient information or weights in repo.

## Evaluation and provenance

1. Oracle (reference points) neural and logistic baseline: confusion matrix, F1, precision, recall, support, per-class train support, per-subject, accuracy and micro/macro scores. Distinguish unavailable classes and absent-reference classes; macro-all-six null unless all six have reference support.
2. Separately score XQRS→H4 and learned H2→H4 on fixed validation/test predictions at 50 ms. Match once inside H2 score mask; wrong classification counts FP for predicted class and FN for reference class; unmatched detections FP and unmatched references FN. Produce matched-only classification, true end-to-end classification, location counts, subject/record detail. Verify H2 frozen counts before reporting. This is a retrospective controlled cascade, not uncensored inference on real wearable data.
3. H2 results are already seen; choice of XQRS as current baseline was informed by this pilot. Do not tune H4 on held-out results. An untouched external cohort or new patient split protocol is required for product-level confirmation. No clinical acceptance threshold asserted; inspect support and failure patterns, especially S/V.
4. Save git revision, configs, data and split digests, frozen H2 metrics/prediction digests, class inventory, packages, checkpoint/optimizer/RNG and history on private Drive, not GitHub. Same identity required for resume. Do not overwrite completed run.

Entry: `notebooks/05_beat_train.ipynb`. Defaults to the user-confirmed H2 run `m1_h2_20261216T083415Z_4c68b91e`. First execution validates data/checkpoint inputs, tests, and trains; report `M2_H4_READY_FOR_REVIEW` only at end. Actual H2 cache preflight and logistic feature fit/shape checks succeeded locally. The first actual H4 Colab GPU run has now been artifact-reproduced; see [H4 review](M2_H4_REVIEW.md). It is not accepted as a classifier. H5 is a separate review-template experiment; actual frozen checkpoint reload/inference and interrupted resume still need validation.
