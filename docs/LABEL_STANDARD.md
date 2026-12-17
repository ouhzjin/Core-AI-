# Label standard — M0 v0.1 (research)

Internal coarse labels: N=non-ectopic base class (includes some escape/conduction morphologies), S=supraventricular ectopic/premature, V=ventricular ectopic, F=ventricular-normal fusion, P=paced or pacing fusion, U=unclassifiable. Preserve original source symbol and do not infer a diagnosis from the coarse class.

MIT-BIH/WFDB explicit starting map:
| Internal | Source symbols | Notes |
|---|---|---|
| N | N, L, R, B, e, j, n | Normal/conduction/supraventricular escape base group; not synonymous with sinus rhythm |
| S | A, a, J, S | Atrial/junctional ectopy; not all necessarily PAC |
| V | V, r, E | Ventricular premature/escape; not all necessarily PVC |
| F | F | Fusion of ventricular and normal beats |
| P | /, f | Paced or paced-normal fusion |
| U | Q | Annotated unclassifiable beat |
| ignored for beat positioning | all other symbols | Keep tally; do not treat rhythm/quality/comment annotation as a beat or a negative label |

Reference: https://physionet.org/physiotools/wpg/wpg_36.htm

This is a project-local research mapping, not the AAMI EC57 five-class scoring mapping. Expand only with source-specific review; define the formal evaluation mapping separately before claiming EC57 results. Unclassified records outside the explicit map are not used as beat-classification targets by default.

Task availability masks are independent. M0 has reference beat coordinates and limited source beat labels; no manually reviewed dense quality/rhythm/delineation targets are asserted. A beat may occur during a rhythm event without either label replacing the other.

## M1 H1 — expert consensus quality labels

BUT QDB v1.0.0 consensus 1/2/3 maps to H1 targets 0/1/2 (visible waveforms / QRS discernible only / unreliable QRS). Source class 0, unlabelled, mixed-class or non-finite windows are excluded from supervised targets and never interpreted as normal. Source label, original interval and task provenance are preserved. QRS/morphology suitability is only a source-defined proxy; rhythm usability and specific noise types are unknown. See [M1 H1 protocol](M1_H1_PROTOCOL.md).

## M1b H2 reference labels
All explicitly recognized reference beat symbols feed positive QRS locations (including paced/unclassifiable beats); other annotation symbols are not positive locations. Explicit source nonbeat codes (rhythm/quality changes, non-conducted P-wave, comments) are distinct from ambiguous or unsupported annotations locally masked. VF/flutter scope and record edges excluded per protocol. No H1 prediction removes H2 references, and no beat diagnosis inferred. See [M1_H2_PROTOCOL.md](M1_H2_PROTOCOL.md).

## M2 H4 — project-local coarse beat targets
Use only explicit cached N/S/V/F/P/U labels from H2 source scope. A reference-present class absent in training is unavailable for prediction and counted as error if missed; do not relabel it U/N. No claim of AAMI EC57 scoring or fine PAC/PVC clinical subclasses. See [H4 protocol](M2_H4_PROTOCOL.md).

## M3 H6 — binary source rhythm pilot

AFDB .atr '+' marker '(AFIB' maps to AFIB=1 and '(N' maps to OTHER_RHYTHM_N=0 (source other rhythms, not heartbeat N and not synonymous with sinus rhythm). Before first marker, unknown tokens, AFL/J, boundaries/mixed windows and unsuitable signal excluded, never mapped to negative. Reference is source-native, intervals half-open, pure windows only; no event boundaries/AF burden or other rhythm recognition. See [H6 protocol](M3_H6_PROTOCOL.md).

## M3 H7 — AF candidate intervals

H7 predicted tiles are AF candidate / no AF candidate / unavailable (null), not confirmed clinical rhythms. Decode without reference; explicit native half-open interval candidate with requires_review=true and per-edge censoring. Reference '(AFIB' and '(N' scored only after prediction; AFL/J/unknown not negatives, their candidate time reported separately. Reference masks clip predicted events solely for evaluation. No events across excerpts or unavailable tiles. See [H7 protocol](M3_H7_PROTOCOL.md).

## M3 H8 — coarse pattern candidates

S/V_BIGEMINY and S/V_TRIGEMINY are observed periodic chains of coarse S/V and N (N not sinus); at least three identical ectopic anchors with one/two N between. S/V_PAIR, TRIPLET, RUN_4PLUS are observed maximal consecutive homogeneous coarse runs, not confirmed clinical arrhythmias. F/P/U/missing/gate/mask/long observed RR break adjacency; edge censor flags preserved. S/V include heterogeneous source ectopic/escape subtypes; do not infer PAC/PVC or VT/SVT. Reference derives same rules from annotated beat categories, not independently annotated events. See [H8 protocol](M3_H8_PROTOCOL.md).


## M4 H9 — uncertainty flags are not labels

`passes_research_gate` is a selective review comparator, not diagnosis, ground truth, confirmation, or safety guarantee. A null threshold means no validation operating point. Missing prediction or alternate evidence is explicitly referred, not relabeled N/negative; retrospective source-mask scope does not substitute for learned quality. All H7/H8 candidates remain `requires_review=true`, `auto_confirm_allowed=false` regardless of score.


## M4 H10 — statistics terminology

Observed center counts and class fractions are candidate statistics, not verified heartbeats or PAC/PVC burden. H7 no-candidate is not normal; unavailable time is never mapped to negative. Retrospective source-mask exclusion is not acquisition missingness or learned SQI. H8 spans are member evidence; review-only, never clinical event confirmation. Internal schema v0.1 not a clinical interoperability standard.


## H3_DATA LUDB landmarks

In version 1.0.1 channel-specific manual annotation, p/N/t denote P/QRS/T peak landmarks, not heartbeat class labels. Immediate ordered '(' + peak + ')' triplets provide exact native onset/peak/offset points; unmatched symbols preserved, not imputed or mapped to background. No automatic clinical measurements; data audit before labels/training.

## H3_TRAIN pilot supervision
Six channels in fixed order P/QRS/T span, P/QRS/T peak. Explicit triplets supervise inclusive source spans (half-open [onset,offset+1)), peak ±4 samples clipped to span. Only adjacent canonical P→QRS, QRS→T, T→P transitions permit bounded two-class background proxies. No inferred negative on missing annotation or unknown stretches. Unparsed records excluded, no relabeling. Predicted candidates and unknown scope never imply confirmed waves or diagnosis. [Protocol](M4_H3_TRAIN_PROTOCOL.md).

## H3_MEASURE
Geometric PR/QRS/QT coordinate candidates only, strict unique bounded P/T association around predicted QRS. No reference-based candidate filtering or inferred negative. Ambiguity/record edge yields explicit unavailable reason; evaluate against directly adjacent source landmarks with one-to-one QRS IoU and linked wave IoU. No clinical threshold, QTc or confirmation.

## H3_BATCH
Training-only additional class-specific background proxy across complete adjacent manual P-QRS-T cycles. Original narrower v1 masks retained for all LUDB comparisons; incomplete labels remain unknown. Observed XQRS anchors signal-only, never reference input. QTDB external .q1c reference sparse jointly viewed two leads, landmark boundaries optional; unmarked time and unsupported annotations not negatives. Baseline and champion measured by annotated fiducial recall and conditional landmark error only.
