# Data dictionary — M0 v0.1

All source/reference coordinates are integers on the original recording's sample timeline. Windows are half-open [start, end). Times in seconds are derived from original sample rate; RR is in milliseconds. Input shape is [channel, sample] with physical mV, and lead names remain dataset-native. Unavailable measurements are null plus reason, not a fabricated zero.

| Entity | M0 contract | Future |
|---|---|---|
| recording/window | dataset, version, record_id, patient_group, source sample rate, source start/end, lead names, source/normalized units, finite signal | acquisition time, gaps, quality flags, device metadata |
| beat annotation | original sample, source_symbol, internal label | uncertainty, measurement, reviewer |
| QRS prediction | original sample | model score, lead agreement, version |
| metrics | TP, FP, FN, Se, PPV, F1, timing error, match tolerance | record/group confidence intervals, event and quality stratification |
| experiment | run_id, dataset scope, Git revision, package versions, result path and status | checkpoint, seed, split hash, rules version |

M0 reads contiguous, finite windows only; non-finite values are explicitly rejected, not silently interpolated. Resampling is a research-only utility for finite windows; XQRS baseline runs in native sampling coordinates. The conversion from source index to target index uses rational sampling-rate mapping with half-up rounding. Endpoints and window offsets are retained separately. Resampled analysis coordinates are not replacements for source annotations.

## M1 quality window (research v1)

Each row associates an original sample interval, record/subject/split, original units/lead, source consensus quality (1/2/3) and H1 class index (0/1/2) with a fixed 2,000-sample 250 Hz physical-mV window. All source intervals are 8 s at 1 kHz and 0-based half-open. Unlabelled/mixed/nonfinite samples are excluded, documented in sampling limitations; never filled with a clean class. Source annotation hashes, waveform artifact hash, split and sampling cap are saved in a dataset manifest, which is hashed again in the training run. Window probabilities are uncalibrated research scores, not standard clinical quality_intervals yet.

## M1b H2 record and scoring artifacts
Cached native ECG in physical mV (original 360Hz coordinates), 250Hz work ECG, source reference indices and coarse label, source scoring mask and working training mask, ±20ms target. Each record has patient group, split, native lead/unit, sample count, annotation digest and excluded reference/time counts. Half-open masks separate unknown source intervals; predictions decoded from fused work probabilities then rationally mapped to native coordinates. See [M1_H2_PROTOCOL.md](M1_H2_PROTOCOL.md).

## M2 H4 beat and embedding artifacts
Each beat row preserves record, patient group, split, lead, native sample and 360Hz rate, 250Hz center and half-open morphology interval, RR model features/masks, reference-centered flag and source mask fraction. Predictions contain six-class probabilities in fixed N/S/V/F/P/U order, with train-missing classes unavailable (zero probability); values are uncalibrated. Separate frozen XQRS/neural cascade scores include unmatched locations. H5 precursor stores 128-dimensional embedding arrays by split with aligned row index and SHA-256; no templates or clinical classification claimed yet.

## M2 H5 record-local template pilot
Template ID scoped by center source (oracle/XQRS/neural), feature method, record and first native member; immutable member source samples, patient group/lead/split, real representative native sample, optional median 200-work-sample physical-mV waveform and similarity. All observations represented, including isolated review units. requires_review=true and auto_relabel_allowed=false. Reference-class membership diagnostics in separate metrics (proxy only, unmatched/missed separately counted); no template label overrides H4.

## M3 H6 rhythm-window artifacts

Each row: record ID (patient-group proxy, unverified), split, native start/end sample, exact source rhythm token, two-class index, RR status. Record manifest: native lead/unit/rate, complete rhythm intervals, selected bounded blocks, eligible grid-window counts, rejected windows, accepted count. NPZ: 7500 physical-mV samples per window, nine RR features (seconds, Hz, dimensionless ratio and validity; zero placeholders when unavailable), int64 binary labels. Record groups fixed before training. Probabilities uncalibrated, window-level only; separate RR-only, waveform and fused scores; do not produce standard clinical events or AF burden from this dataset.

## M3 H7 continuous candidate artifacts

One native excerpt per inference file, record/split/index/lead/physical unit/rate/native range. Each 30s window preserves native coordinates, signal status, RR status, nine features (null when waveform unavailable), per-method uncalibrated AFIB score or null. Each 15s tile preserves covering window indices and per-method averaged score or null. Source reference intervals separate and used only for scoring. Event artifact per excerpt/method/rule: decoded state sequence; candidate IDs, native half-open ranges, tile-index range, review flag and censored edges; reference intervals clipped to excerpt, predicted fragments clipped to known reference only for scoring, IoU one-to-one matches and optional onset/offset errors. State/count conservation, per-reference availability and unsupported source time explicit. Excerpts are not full-record AF burden or clinical outputs.

## M3 H8 coarse pattern artifacts

Each observation retains native center, source/method-scoped beat ID, coarse class, uncalibrated score or null, explicit state/availability. Native valid intervals stored in reference artifact. Pattern candidate ID scoped by record/method/gate/type and start anchor; first and last evidence centers form half-open [first, last+1) span, not clinical onset/offset. Ordered member and ectopic beat IDs, counts, censor flags, requires_review, independent reference IDs. Shared evidence can occur across patterns; unique beat counts must use set of beat IDs, not sum memberships. Match records contain reference/candidate indices, exact evidence flag and anchor Jaccard; counts/coverage per method/gate/split/record/patient group; no clinical final status.


## M4 H9 uncertainty artifacts

`decisions_h4.json` groups split/method native-coordinate observations with stable H8 beat IDs, original and calibrated top scores, alternate observation/class, scope/availability, evaluation-only reference match/class and per-policy reasons/pass flags. `decisions_h6.json` groups pure 30-second AFDB native half-open windows and analogous fields. Reference mapping is retrospective scoring only. `event_review_h8.json` links existing argmax candidates to evidence IDs, extra review flags and evaluation-only proxy matches. `event_review_h7.json` links unchanged selected candidates to original tile index ranges and raw agreement/missing/censored flags. All rows preserve review-only status. `metrics.json` records calibration support, reliability bins, selected threshold/null, validation curves and test/validation denominators; `run_manifest.json` binds configuration and metrics hashes. No cross-dataset event linkage or clinical confidence.


## M4 H10 internal research output

`research_bundle.json` (`schemas/research_bundle_v0.1.json`): one scope per dataset/split/record/method/excerpt, native extent/lead/unit/rate, upstream run hashes, original observed beat IDs and H9 policy decisions or H7 native tiles; H8 event member beat IDs or H7 event tile IDs, never both. Source scope intervals are retrospective not learned SQI; task arrays null if not synchronized/available. Every scope/event review-only. Separate statistics counts, explicit fraction numerator/denominator/value (null at zero denominator), RR observed pair proxies, 60s trends, time and evidence conservation. `statistics.csv` flattened scalar view with metric/unit and numerator/denominator; `metrics.json` within-method summaries; manifest hashes. No evaluation-only reference classes/matches, oracle results, clinical HRV or standard clinical reports. See [H10 protocol](M4_H10_PROTOCOL.md).

## H3_TRAIN outputs
`predictions.json`: source identity, validation selection, native 500 Hz coordinates, split/record ID, candidate wave/onset_sample/peak_sample/offset_sample/end_sample_exclusive, segment_score and peak_score (uncalibrated), assessment_scope (reference_scoped or unassessed_unknown, evaluation-only metadata), requires_review=true, auto_confirm_allowed=false. Inclusive offset retained; range is half-open. Per-class record summaries and aggregate `metrics.json` report matched errors in ms, reference-scope event/sample counts and unknown candidate counts; null denotes undefined metric. `selection.json` records validation-only trials. Research artifacts, not clinical intervals or reports.

## H3_MEASURE outputs
`interval_candidates.json`: record/split/source rate, frozen wave coordinate evidence indices, predicted QRS anchor, per-measure candidate or unavailable state, reason, endpoint samples, raw coordinate difference in ms or null, linked_wave_id or null; always review-only. `evaluation.json`: separate retrospective reference availability/matching/coverage, rejection counts, unknown reference/unmatched anchors and conditional error summaries. `metrics.json` aggregates without per-record detail. No clinical report or QTc.

## H3_BATCH
`data_anchor_audit.json` retains source split/record and original/extended mask counts, native observed anchors. `task_progress.json` records per-stage time/status/hashes. Per-model best/last weights and history remain private, validation selector records trial objective and frozen champion. Internal evaluation/stress retain reference-scoped reports and candidate evidence. External QTDB audit records source group, lead/rate/units, native waveform hash, raw sparse annotations and optional parsed boundaries; external predictions preserve native and 500 Hz work coordinates; external evaluation annotated peak counts, conditional matched boundary errors and unmatched candidate unknown counts. Never silently interpret no marker as absence.

## H3_LONG_QRS
Guard dispositions reference original raw candidate index, native peak, observed anchor or null, primary/review-only state and reason. Raw candidate evidence and unmatched anchors remain traceable. INCART per-record artifacts retain native/work samples, raw beat references, lead, signal hash, observed anchors, raw and primary candidate evidence, 50/150 ms one-to-one metrics and review dispositions. Sparse QTDB replay links to archived candidates by hash, with unknown instead of FP counts. Internal and stress results retrospective.

## M5_LONG_CASCADE
Per-record private artifact: native record/lead/rate/extent and waveform hash; separate method-scoped detected centers/class probabilities or explicit crop-unavailable reason; fixed native matching location/class counts; coarse pattern candidates, reference-class proxy matching evidence and count statistics. Reference-centered oracle evaluation only. Review index excludes oracle, retains method, observed/classified/unavailable counts, fraction denominators and candidate artifact hash. Not a clinical report or validated burden.

## M7 SVDB transfer research

- split_manifest.json: predeclared public record inventory split; record-group proxy (not verified patient), reserved records explicitly unaccessed. source_audit.json + per-record private NPZ: source metadata and physical mV waveform, original native annotation sample/symbol/note, mapped six-class indices, assessment mask and provenance/hashes. source_progress.json persists completed retrieval ledger. Source masks are not H1 output.
- svdb_train/validation.npz: physical 200-sample 250 Hz crop, eight RR and thirteen context features, native 128 Hz center, coarse class, source record proxy; source labels used only for oracle fitting and diagnostics. Each validation prediction archive preserves native center/record/labels and six probabilities. Cascade NPZ per record: observed native centers, feature row indices, frozen M5/M6 and selected M7 probabilities and separate validation-referred flags. Detector features cannot use evaluation-only reference masks. All unavailable/unknown states distinct from normal.
- selection.json/metrics.json/review_digest.json: record-proxy development-only objective, exploratory review gate, QRS localization/beat classification/pattern-proxy/count metrics on scored reference scope, exposed MITDB oracle regression, explicit unknown-scope counts and limitations; no reserved performance, independent subject claim or clinical event/statistic.

## M8A localization/classifier alignment

- localization_comparison.json: class-specific native 50/150 ms reference/matched/conditional timing MAE, pooled QRS metrics and unknown-scope count; four detector streams, each private NPZ contains native centers, crop indices and six M7 scores. No relaxed-tolerance clinical acceptance.
- matched_train.npz: supervised matched detected center (not reference center), record proxy, waveform/RR/context signal-only features and matched source coarse class. Unmatched and unassessed exclusions separately counted. detected_validation.npz: observed feature rows with evaluation-only target index: -2 unknown scope, -1 scored unmatched, >=0 matched coarse class, and all reference class supports (including misses).
- Selected validation candidates stored separate from retrospective alignment and scoring; selected_cascade.json includes raw/review metrics, H8 beat-derived patterns and per-record count errors. Null gate = referred, not normal. No independent patient or clinical event claims. Private best/last weights, epoch histories, checksum-bound selection and review digest.
