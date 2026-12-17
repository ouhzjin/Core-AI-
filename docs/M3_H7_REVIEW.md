# M3 H7 actual Colab result — reviewed 2026-12-17

Run `m3_h7_20261216T110221Z_6107858c`, code `c99f399319a1dfa75ed9aa51a225f72b46e372712a57ad568b1c9002df7a253c`. All 37 declared artifact SHA-256 hashes and metrics/run identity verified from actual private Drive files. Independently reconstructed all 24 fixed 1-hour excerpt ranges and labels against the frozen H6 source-manifest hash, 5,736 window-to-tile fusions and 5,760 tile outputs, all validation candidate-rule aggregates/selection and 12 event artifact files including match/score/record/fragment counts. Colab reports 0 max absolute probability difference and 0 threshold-decision differences on each H6 method for all 250 validation + 270 test windows. This is a frozen inference audit, not independently rerun neural inference locally.

| Split/method/rule | AF time F1 incl unavailable | Event F1 | Event TP/FP/FN | Known coverage |
|---|---:|---:|---:|---:|
| Validation RR fixed | 96.69% | 42.86% | 12/28/4 | 99.85% |
| Validation RR selected | 97.13% | 52.17% | 12/18/4 | 99.85% |
| Validation waveform fixed/selected | 61.08% | 12.66% | 5/58/11 | 100% |
| Validation fusion fixed/selected | 96.42% | 21.05% | 8/52/8 | 99.85% |
| Test RR fixed | 93.68% | 8.22% | 3/62/5 | 100% |
| Test RR selected | 94.04% | 23.53% | 6/37/2 | 100% |
| Test waveform fixed/selected | 69.64% | 6.45% | 3/82/5 | 100% |
| Test fusion fixed/selected | 66.47% | 1.83% | 1/100/7 | 100% |

Validation-only selected RR enter/exit 0.5/0.4, 2 consecutive entry tiles; waveform and fusion choose fixed 0.5. Test contains 8 reference AF fragments, all censored at excerpt/unsupported-source edges. No uncensored matched onset or offset in test for any method; MAE is null, NOT zero. Selected RR 43 candidate/scored events; 37 unmatched, of those 22 have zero AF overlap and 15 overlap AF but no qualifying match. Fixed RR 62 unmatched, 31 without AF overlap, 31 overlapping AF. RR selected reduces fragmentation and FP but still yields 43 fragments versus 8 reference fragments; time F1 masks event-level errors. Selected RR known-scope predicted AF time 27,044.584s vs 25,164.420s reference (difference +1,880.164s), not full-record burden. 100% test coverage means the limited availability gate accepted time, not clinical signal quality.

Freeze H7 output; retain RR as research comparator but no clinical event acceptance. Future H7 development requires reference-boundary-rich development data and independent full-record evaluation, optimize event-level objective/split/merge/abstention with development-only data and preserve gaps; no retrospective adjustment on this reviewed test. H8 can proceed separately on H2/H4, not AF labels from H7.
