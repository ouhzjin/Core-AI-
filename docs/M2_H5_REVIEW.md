# M2 H5 actual Colab experiment — reviewed 2026-12-16

Research-only template pilot. Run `m2_h5_20261216T101829Z_e03cea9e`, Tesla T4, frozen code `4dfee82e6cdabd6deecba4a21663d483d802929c51066c06a967733a95bb9161`. Source artifacts remain in private Drive. Actual metrics, run manifest, all seven template files and H2/H4 inputs were reviewed. SHA-256 and membership/coordinate/representative/median-wave checks; independently reconstructed scores for 158 record-method evaluations. Rebuilt waveform clustering across all paths and oracle embedding grouping. Detected embedding neural inference was not independently rerun locally; Colab checkpoint reload and both frozen cascade predictions reported exact reproduction (256-row probe and both validation/test probability max abs error 0, no argmax changes). No weight/data committed.

## Frozen train-only selection

On 11,758 training reference beats, waveform similarity 0.90 produced 435 units, 61.77% reference-pair F1; normalized H4 embedding similarity 0.80 produced 397 units, 70.54% pair F1. Ranking reverses on test. Thresholds unchanged after reviewing test.

| Test path/method | Observations | Units | Reference-pair F1 | Majority purity | Repeated coverage |
|---|---:|---:|---:|---:|---:|
| Oracle waveform | 3145 | 152 | 64.19% | 99.30% | 97.30% |
| Oracle embedding | 3145 | 335 | 38.07% | 99.33% | 92.43% |
| XQRS waveform | 3117 | 161 | 64.15% | 99.26% | 97.37% |
| XQRS embedding | 3117 | 346 | 40.15% | 99.33% | 92.20% |
| Neural H2 waveform | 2949 | 200 | 50.55% | — | — |
| Neural H2 embedding | 2949 | 341 | 43.29% | — | — |

XQRS path: 3114 matched, 3 false detections, 31 reference misses. Waveform pair precision/recall 98.72%/47.51%; embedding 99.65%/25.14%. Neural path: 2901 matched, 48 false detections, 244 misses. Reference-class agreement is a proxy, not morphology ground truth. Under XQRS waveform grouping, mixed-reference units contain 16/18 S, 30 V, 3 F and 773 N; embedding 15/18 S, 28 V, 5 F and 423 N. Majority purity hides difficult minority classes. 19.36x versus 9.01x observation-to-unit ratios are mathematical compression only, not validated review-time benefit.

## Decision

Freeze all H5 results. Waveform comparator merits priority as record-local review grouping, not accepted clinical classification; retain embeddings for future research, no automatic relabel at all. XQRS remains the stronger first-pilot QRS comparator. H4 S/F recognition and V precision remain insufficient. No test-set threshold tuning, no clinical acceptance. Proceed to independent H6 rhythm (AFDB) without depending on H4/H5 labels or predictions.
