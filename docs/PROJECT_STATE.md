# Project state — M0–M4 H10 reviewed, permanent workbench and H3_DATA ready

**Date:** 2026-12-17
**Current milestone:** M4 — actual H10 cloud structured output and all scope statistics reproduced; permanent Colab workbench and H3 data audit ready. No clinical module acceptance.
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

## M3 H7 actual continuous event experiment

- Run `m3_h7_20261216T110221Z_6107858c`, 24h/5,736 windows/5,760 tiles, all 37 declared hashes, fixed source excerpts, 12 event artifact files, validation selection and reports independently reconstructed. Colab H6 rerun 0 probability difference across all 520 val/test windows for each method.
- Test RR selected time F1 94.04%, event F1 23.53% (6/37/2 TP/FP/FN; fixed 8.22%). Waveform 69.64%/6.45%, fusion 66.47%/1.83%. RR selected 22 unmatched candidates with no AF overlap and 15 with AF overlap but unmatched. All 8 test reference fragments censored; no uncensored edge MAE. Event continuity/false positives remain major deficits. Freeze rules, no test adjustment. [H7 review](M3_H7_REVIEW.md).

## M3 H8 pattern candidate pilot

- Deterministic coarse N/S/V pattern engine, observed bigeminy/trigeminy, pair/triplet/4+ run, explicit gap/score/unsupported-class barriers, exact-evidence and relaxed one-to-one matching, coverage, stable evidence beat IDs. Fixed gates argmax and 0.7; no auto confirmation or clinical labels.
- Actual H2/H4 authorized cached artifacts used in local preflight: 161/33/36 reference-derived pattern events train/val/test; no S patterns in val/test, 3 test records with reference patterns. Test strict micro F1 argmax oracle logistic 18.52%, oracle neural 32.26%, XQRS/H4 25.00%, neural H2/H4 22.81%. No tuning on results; not accepted. Actual cloud run verified: 19/19 artifact hashes and all reports independently reproduced. [H8 review](M3_H8_REVIEW.md).
- 89 prior local tests discovered, 84 passed, 5 skipped (Torch/WFDB unavailable). [H8 protocol](M3_H8_PROTOCOL.md), `configs/m3_patterns.json`, `notebooks/08_pattern_pilot.ipynb`. H3, H4/H7 improvement, statistics/schema, full-record/external/wearable validation remain pending.


## M4 H9 selective review pilot

- Validation-only scalar temperature and selection, score-only versus score + observed agreement with explicit unavailable states, null operating point, coverage, selective error, reference-total accepted-correct fractions and per-class/record reports. Existing H4/H6 holdouts exposed, not clinical risk. H7/H8 event candidates unchanged and always require review.
- Actual frozen H2/H4/H6/H7/H8 local preflight complete: XQRS/H4 score+agreement test coverage 53.06%, selective error 1.09%, correct/reference 52.02%; learned H2/H4 57.24%, 1.48%, 52.88%. Both correctly retain zero S/18 and F/6 reference centers. H6 triple agreement 60.00% coverage, 8.64% selective error. H7/H8 flags do not confirm events.
- 103 local tests discovered, 98 passed, 5 optional dependency tests skipped. H9 actual Colab run verified, all four hashes and archived report/decision/evidence reconstruction confirmed. [H9 review](M4_H9_REVIEW.md). [H9 protocol](M4_H9_PROTOCOL.md), `configs/m4_uncertainty.json`, `notebooks/09_uncertainty_pilot.ipynb`. H1 learned SQI integration, OOD, new independent data, H3, H4/H7/H8 improvements, research statistics/schema next; no clinical acceptance.


## M4 H10 statistics/internal structured output

- Freeze H7/H8/H9. Actual H9 review reproduction, source-domain partitions, native stable beat/candidate/tile IDs, per-method deterministic counts, available/referred/unknown denominators, adjacent RR proxies and 60s trends, candidate time fractions. JSON Schema + semantic invariants and CSV view; only observed actual cascade/continuous paths, no evaluation-only reference fields. Not full-record clinical report or FHIR/DICOM.
- Actual input preflight verified 104 scopes. MITDB test 3130/2967 observed XQRS/H2, 1654/1688 gated; 92/78 pattern candidates. AFDB selected test excerpts each 12h RR/waveform/fusion candidate 27045/19140/14505 s. No clinical acceptance or synchronized cross-dataset fusion.
- 119 tests, 114 passed and 5 skipped. H10 actual Colab run reviewed: 2/2 artifacts, 104 scope stats and exact CSV reproduction. [H10 review](M4_H10_REVIEW.md). [H10 protocol](M4_H10_PROTOCOL.md), `configs/m4_statistics.json`, `notebooks/10_statistics_export.ipynb`, `schemas/research_bundle_v0.1.json`. H3, H1/H5 synchronized integration, clinical HRV, full long-record/wearable independent testing and shared multitask training remain pending.


## Permanent workbench and H3 data audit

- One persistent user Drive Notebook `notebooks/ECG_Core_AI_WORKBENCH.ipynb`; registry-driven pulled task plan, historical records read-only, automatic completion/hash checks, explicit one-stage execution and best-effort lock. No authorization bypass; new runtime may require mount. All daily execution transitions to this entry; prior notebooks preserved.
- H3_DATA ready: new LUDB 1.0.1 manual lead-II source audit, 200 reported subjects/records, fixed 140/30/30 split, native 500 Hz, exact manual onset/peak/offset triples and explicit unmatched markers, no demographics or source diagnosis persisted. No real source retrieval or training yet; only synthetic/fake-reader tests. H3_TRAIN planned after actual data audit. [H3 protocol](M4_H3_DATA_PROTOCOL.md), [workbench](WORKBENCH.md).
- 135 local tests: 130 passed, 5 optional dependency skips. Actual live workbench pending. No clinical acceptance.

## H3_DATA actual review and H3_TRAIN release

- Actual cloud run `m4_h3_data_20261217T024916Z_3e940f05`: verified two artifacts, all 200 waveforms and annotation hashes, exact native coordinates, frozen 140/30/30 membership, 197 complete-triplet records, 29 unparsed markers in 3 records, 24 records with no P annotation. [Data review](M4_H3_DATA_REVIEW.md).
- H3_TRAIN ready, reviewed-data pinning, 138/29/30 eligible with 2/1/0 incomplete records excluded. Independent span/peak heads, class-specific masks and bounded canonical-transition proxy background only; whole-record native inference, validation loss checkpoint then validation macro-F1 threshold selection, single test pass. Native coordinate candidate export and one-to-one IoU matching with unknown candidates counted separately. [Training protocol](M4_H3_TRAIN_PROTOCOL.md). CPU, 12 epochs.
- Actual cached input and mask preflight passed. 142 tests discovered: 136 passed, 6 optional-dependency skips (PyTorch/WFDB unavailable locally); no neural training/inference run locally. Pending Colab H3_TRAIN and independent output review. No clinical acceptance, no PR/QT clinical measurement, no Holter/wearable external validation.


## H3_TRAIN actual review and H3_MEASURE release

- Actual cloud run `m4_h3_train_20261217T040432Z_b76748e5` complete; 5/5 artifact hashes, source target accounting, validation selection/history, all 59 record/class and aggregate scores independently reproduced from saved candidates. Neural inference not rerun locally. Test macro F1 89.15%, P/QRS/T F1 84.78/96.80/85.88%, 641/1460 unassessed candidates; 689 TP, 130 assessed FP, 31 FN. Frozen baselines, not clinical acceptance. [H3 training review](M4_H3_TRAIN_REVIEW.md).
- H3_MEASURE CPU: no training, no score tuning, frozen candidates, strict geometric QRS/P/T association with explicit unavailable state. Separate candidate export and retrospective evaluation, same exposed holdouts. Actual local preflight PR/QRS/QT correct-link reference coverage 0/198, 272/276, 0/246 test; PR/QT strict association baseline fails, no valid conditional errors. Require independent annotations and new holdout for improvement. [Interval audit protocol](M4_H3_MEASURE_PROTOCOL.md).
- 150 tests discovered: 144 pass, 6 optional PyTorch/WFDB skips; actual full frozen input preflight completed and local output hashes verified. Pending Colab H3_MEASURE archive/run review. No QTc, clinical diagnosis or product acceptance.


## H3_MEASURE actual review and H3_BATCH release

- Actual cloud run `m4_h3_measure_20261217T045756Z_d521bfcc` complete; 2/2 artifact hashes and all 59 record candidate and evaluation contents independently replayed exactly. PR/QT strict association failure confirmed; freeze. [H3_MEASURE review](M4_H3_MEASURE_REVIEW.md).
- H3_BATCH CPU six sequential sub-tasks under one workbench stage: source/observed XQRS audit, cycle-mask waveform model 30 epochs, signal-only XQRS-anchor model 30 epochs, validation-only 24-trial selection, retrospective/internal and 3-condition synthetic stress audit, fixed 29-record QTDB external sparse dual-lead reference evaluation (nominal ~7.25 hours, fixed lead index 0). Same old LUDB evaluation masks, independent external source not used in selection. Explicit stop-and-preserve intermediate checkpoints on failure. [Protocol](M4_H3_BATCH_PROTOCOL.md).
- Actual local cycle-mask preflight and original stored wave/interval metrics exact reproduction; 159 tests discovered, 153 pass, 6 optional WFDB/PyTorch skips. Mocked QTDB full-loop test passed; actual external retrieval and all neural training/inference pending Colab. No clinical acceptance, no product/wearable validation or precision claims for sparse annotations.

## H3_LONG_QRS release — frozen decoder and long-record comparison

- H3_BATCH now monitor-only; the new research stage requires a unique locally verified complete archive and rechecks its frozen source chain. This integrity dependency does not change the default independent-review gate or confer clinical acceptance.
- H3_LONG_QRS: nine validation-only guard trials, exposed internal regression, three synthetic stress comparisons, frozen 29-record sparse QTDB replay, 19 fixed complete INCART dense-reference comparisons (nominal 9.5 record-hours). No new weight optimization or external-driven selection. [Protocol](M4_H3_LONG_QRS_PROTOCOL.md). Actual Colab inference and result review pending.
- All excluded QRS candidates and unmatched anchors remain review evidence. Outputs remain on Drive.

- Local 173 tests discovered: 167 passed, 6 optional WFDB/PyTorch skips; fixed 19-record mock read/decode/export loop passed; real external inference remains pending.

## H3_LONG_QRS reference-boundary repair and recovery release

- The original external-reference coordinate check was too strict for a source annotation stream. Preserve the raw stream and use native half-open scoring scope; record boundary exclusions and order diagnostics, explicitly mark ambiguous in-range reference records unscorable.
- Recovery separately verifies completed task and record-prefix hashes and replays the record metrics before copying; original failed archive remains unchanged. Prior model, selection, tolerances and benchmark protocol are frozen. No new training or result-derived parameter changes.
- Local tests: 177 discovered, 171 passed, 6 optional dependency skips. Synthetic interrupted-run replay, remaining-record-only execution, out-of-range and ambiguous references and tamper blocking passed. Real remaining Colab inference pending.

## M5_LONG_CASCADE release

- H3 recovery archive remains monitor-only; new research stage verifies a unique complete archive, source configuration, frozen waveform identities and legacy H2/H4 checkpoint provenance. No prior task rerun.
- New stage makes same-record comparisons across XQRS, H2 neural localization and H3 guarded candidates, frozen H4 classification plus evaluation-only oracle, H8 coarse pattern proxy under two fixed gates, class counts and research review index. Previously exposed INCART scope, no new training or parameter tuning. [Protocol](M5_LONG_CASCADE_PROTOCOL.md).
- Local 181 tests discovered, 175 passed, 6 optional dependency skips. Actual Colab forward inference and cross-head results pending; no clinical acceptance.

## M6 context archive review and M7 release

- M6 actual cloud archive integrity and task completion reviewed privately. The context/template approach is worth retaining for research, but the external S false-positive problem and unavailable S review operating point prevent automatic promotion. No new private results, run identifiers, or weights in the public repository. Existing M6 monitor only.
- M7_SVDB_TRANSFER introduces bounded SVDB v1.0.0 research development: fixed 36/12/30 record proxies, new source audit and duplicate-clue screen, no reserved retrieval, frozen M5/M6 baseline, three 20-epoch transfer arms, development-only checkpoint/variant/gate selection, fixed native-XQRS cascade and H8 count/pattern proxy, post-selection old MITDB regression. Explicit limited reference scope, record proxy rather than verified subject identity; no independent validation or clinical acceptance. [Protocol](M7_SVDB_TRANSFER_PROTOCOL.md).
- Real SVDB retrieval/training pending Colab. Local tests cover fixed inventory, native masks, no annotation mask in detector feature inference, duplicate clues, support and review-state conservation. 202 local tests discovered: 194 passed, 8 optional-dependency skips (Torch/WFDB unavailable); no real SVDB retrieval, training or GPU inference locally.

## M7 private review and M8A alignment release

- M7 actual run completed and all declared artifact hashes verified; independently replayed the 12 development validation records' four candidate-stream reports from actual private caches. Cross-source improvement is research evidence, not independent patient or clinical validation; localization/classification alignment and S false positives remain significant.
- M8A_ALIGNMENT uses the same cached record-proxy development set, no reserve access. Four detector alternatives, 12-epoch H2 transfer and three 16-epoch detected-center H4 arms; model selection on full development cascade including misses, unmatched predictions, unknown scope and referral. No automatic promotion. Post-selection old MITDB regression only. [Protocol](M8A_ALIGNMENT_PROTOCOL.md).
- Real cached M7 12-record fast scoring and per-method summaries exactly reproduced. Real M8A GPU training and detector adaptation pending.
- Local suite: 206 discovered, 198 passed, 8 optional-dependency skips (PyTorch/WFDB unavailable locally). Actual cache metric replay exercised; real detector training and GPU forward paths remain to be tested in Colab.

## M8A private review and M8B sequence release

- M8A completed and was privately integrity-reviewed; the selected localization/classification chain remains a development-only research candidate. Same exposed development split; no automatic model promotion.
- M8B_SEQUENCE reuses fixed cached record-proxy SVDB development data; all 30 reserved records remain sealed. Three 20-epoch temporal experiments (event-only, joint residual H4/H8, probability-only joint ablation), strict pattern proxy/beat guardrails, source-scoped comparison separated from signal-only candidate evidence, retained and referred outputs for manual review. [Protocol](M8B_SEQUENCE_PROTOCOL.md).
- M8B GPU training pending; H1 quality, H3 delineation, H6/H7 rhythm episode validation and clinical acceptance are not established by this stage. 
