# M2 H5 — record-local morphology review templates (first pilot)

H4 was artifact-reproduced but not accepted as a classifier ([H4 review](M2_H4_REVIEW.md)). H5 is a separate candidate-template review aid. It is not a diagnostic or automatic class-transfer engine. Reuse the frozen H2/H4 runs and patient separation. No new download, no H4 retraining, no use of reference labels or H4 class probabilities to assign a template. No H1 prediction gating or causal wearable claim.

## Methods and bounded scope

- Same 360 Hz native center/250 Hz physical-mV crop as H4. Waveform comparator mean-removes and L2-normalizes the 75-sample QRS-centered core (120 ms before, 180 ms after; Pearson-like dot product); retains polarity, no shift, no sign flip. Not formal QRS delineation.
- Learned comparator uses the frozen normalized H4 128-d morphology embedding (not RR or predicted class). For reference centers reuse the archived embeddings with exact row-index/hash validation; for XQRS/neural H2 centers re-encode through the frozen H4 checkpoint, verify a train-only archived embedding probe and reproduce saved H4 detected class probabilities within numeric tolerance.
- Each method uses complete-linkage clustering on bounded cosine distance. Threshold requires every pair within a group to meet similarity, preventing single-link chaining. Record, patient, split and lead cannot mix. Limit 2,000 observations per record: fail rather than truncate. First 300 seconds only; memory/time quadratic, not production 24 h.
- Same eligibility for both: full H4 source-mask crop (reference-defined research scope) and numerical nonflat core. Ineligible/singleton/outlier beats remain individual review units; no observation deleted. Groups <3 members marked small-review. Every template requires review, auto_relabel_allowed=false. Actual member representative is the cosine medoid; median mV waveform is an illustration, not a substitute for individual beat evidence.

## Parameter selection and score

Use only the original 30 train patient groups, reference centers; compare predeclared similarity grid (waveform .90/.93/.96/.98; embedding .80/.85/.90/.95/.98). Choose best mean record-level coarse-reference pair F1, ties choose higher similarity; save all candidates. This label proxy is not a true morphology gold standard. No H4 or H5 parameter tuning on the reviewed H2/H4 test.

Apply frozen thresholds independently per record on validation/test; within-record unsupervised grouping of the observed record is inference, not fitting a shared model on holdout. Report both oracle and detected XQRS/neural H2 paths. In detected mode score locations once at 50 ms inside H2 reference mask, compare exact frozen H2 counts; unmatched detections and missed references separately counted. Template pair precision/recall/F1 and majority purity only describe matched reference labels, including isolated review units and explicitly reporting coverage/conflicts. Patient/record distributions and mixed-class template members per class matter more than majority-purity alone, which can hide rare ectopy. Group count/review compression is theoretical upper bound, not validated reviewer time reduction. No clinical acceptance.

## Provenance and outputs

`notebooks/05b_template_pilot.ipynb` selects the user-confirmed H2/H4 runs by ID; clean Git clone, dependency/test checks, exact artifact re-score before candidate selection. Private Drive new H5 experiment directory contains run_manifest, metrics, complete template member/representative native coordinates and median work waves in separate files for each method/center source/split, with digests. Diagnostics/known labels are separate from template membership. Native beat association ID remains record/lead/source sample; template ID is namespaced by center source and feature method. No class is overwritten, and generated data/weights never commit to GitHub.

Local actual train-only preflight on audited data: waveform selected .90, embedding .80; 11,758 reference beats grouped into 435/397 review units respectively. Training coarse-label pair F1 61.77%/70.54%, majority purity 98.15%/98.72% (not independent, high majority dominance). These are development diagnostics, not proof of reviewer benefit or class correctness. Full validation/test and detected embedding inference on Colab remain pending.
