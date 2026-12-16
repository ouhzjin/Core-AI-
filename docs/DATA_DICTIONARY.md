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
