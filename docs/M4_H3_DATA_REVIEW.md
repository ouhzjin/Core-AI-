# H3_DATA actual run review — 2026-12-17
Source run: `m4_h3_data_20261217T024916Z_3e940f05` (LUDB 1.0.1). Verified complete manifest, metrics and both declared artifacts; source commit and deterministic split identity; all 200 native-rate lead II physical mV waveforms, record IDs and signal hashes; raw annotation hash, exact triplet parse and raw marker conservation for every record. No duplicate exact waveforms across records.

| Split | Raw records | Complete-triplet records | P | QRS | T | Unparsed markers |
|---|---:|---:|---:|---:|---:|---:|
| Train | 140 | 138 | 1029 | 1268 | 1150 | 26 |
| Validation | 30 | 29 | 174 | 273 | 246 | 3 |
| Test | 30 | 30 | 198 | 276 | 246 | 0 |
| Total | 200 | 197 | 1401 | 1817 | 1642 | 29 |

Wave counts include parsed triples in the three incomplete records. Those records remain in the archived source with explicit unparsed markers; exclude from the first training/evaluation scope. 24 records have no annotated P: not evidence of P absence. No overlapping source triplets in the 197 eligible records. Split membership frozen, no reassignment. Source data, raw references, weights and predictions stay in authorized Drive; only protocol and aggregate review committed. Static lead II, 10-second research source; no clinical validation.

Actual preflight of H3_TRAIN source pinning and label construction: 138/29/30 eligible, 2/1/0 excluded. Wave-specific supervised samples P/QRS/T are train 397774/313866/450748, validation 71075/61362/89218, test 78091/66684/94591. These include explicit positives and bounded canonical-transition background proxies; all other samples unknown. See [H3 training protocol](M4_H3_TRAIN_PROTOCOL.md).
