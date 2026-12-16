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
