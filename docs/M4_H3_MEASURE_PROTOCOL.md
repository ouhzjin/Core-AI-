# H3_MEASURE frozen coordinate interval association audit

This CPU stage does **not** train, tune thresholds, rerun neural inference or accept clinical measurements. Pin H3 reviewed source run/commit/metrics/manifest/prediction hashes; check every declared H3 artifact hash (weights are not loaded), source cache identity and membership. Use the frozen validation/test candidates in their native 500 Hz coordinate system. No access to reference labels, evaluation scope, confidence claims or source diagnoses in candidate association. No score thresholds added.

## Candidate-only geometry
- Every predicted QRS anchor retains its native onset/peak/offset and evidence ID. Reject edge-clipped/overlapping QRS anchors or anchors overlapping another wave. QRS duration proxy is offset minus onset.
- PR research coordinate difference = QRS onset minus preceding linked P onset; QT research coordinate difference = following linked T offset minus current QRS onset. Bounded gap between consecutive predicted QRS anchors; first PR/last QT unavailable. Require exactly one target wave intersecting gap, strictly contained with no boundary crossing and no conflicting T→P order in that gap. Ambiguity, unknown or missing wave: null + explicit reason. No physiological thresholds, QT correction, guessed wave, forced best-score selection or calibrated confidence. Only review candidates; all candidate flags forbid auto confirmation.
- These strict rules are an engineering diagnostic, not a proposed clinical interval API. Incorrect/missing QRS anchors can corrupt gaps. Do not suppress unassessed candidates based on reference scope at inference; flags in H3 predictions are evaluation-only. No patient-identifiable content on GitHub.

## Evaluation
Reference measurements constructed from manual QRS and directly adjacent manual P or T if present, with nonclipped edges and nonoverlap. Missing annotation is unknown, not absent. Match reference/predicted QRS anchors one-to-one by fixed IoU >= .5. PR/QT correct association additionally requires same-wave IoU >= .5 with correct linked reference wave. Record reference availability, emitted candidates, unmatched reference QRS, matched-but-unavailable, wrong link, correct link, emitted unknown-reference/unmatched-anchor and reason codes. Conditional MAE/median absolute error/bias only for correct links, null when no link. Coverage = correct link / available references, emission = emitted / predicted QRS. Report coverage with error; never treat rejected or unmatched candidates as correct. No retuning after this retrospective analysis of previously exposed H3 holdouts. A new independent reference set is required for validation of any improved association strategy.

## Actual local preflight from frozen cloud outputs (not an independent test)
| Test outcome | Correct link / eligible reference | Emitted / predicted QRS | Conditional MAE ms |
|---|---:|---:|---:|
| PR | 0/198 | 5/351 | null |
| QRS | 272/276 | 351/351 | 11.14 |
| QT | 0/246 | 2/351 | null |

PR: 302/351 QRS anchors have multiple P candidates in the bounded gap. QT: 250/351 conflicting wave order and 50 multiple linked T candidates. The five PR and two QT candidates are either linked to unmatched QRS or unknown reference, so **no** confirmed correct PR/QT linkage on test. This demonstrates failure of the strict association baseline, not absence of physiological P/T or proof of clinical inaccuracy of every unknown candidate. QRS emitted 79 unmatched anchors; matched QRS duration error does not cover those. Validation correct links PR 1/174, QRS 250/266, QT 0/239. Future work needs improved decoder/structure-aware training, independently annotated waveform/background coverage and long-record holdout. Do not tune using this test set.

## Colab
Same workbench cells ② and ③, next H3_MEASURE; output `interval_candidates.json` (pure candidates, no reference fields), `evaluation.json` (reference-based per-record audit), `metrics.json`, `run_manifest.json`. All outputs private in Drive; only source and aggregate protocol/review in GitHub.
