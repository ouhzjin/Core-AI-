# Initial data registry and reproducibility policy

| Dataset | Version/source | Research purpose | M0 status |
|---|---|---|---|
| MIT-BIH Arrhythmia | [1.0.0](https://physionet.org/content/mitdb/1.0.0/), DOI 10.13026/C2F305, ODC Attribution v1.0 | Native-rate QRS baseline, source beat symbol ingestion | First limited smoke set 100/105/119/200, each first 300 seconds. These are not an independent validation set. |
| MIT-BIH Noise Stress Test | [PhysioNet](https://physionet.org/content/nstdb/) | Quality/robustness | Pending |
| Icentia11k | [1.0](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) | Large continuous single-lead training | Pending license and subset pipeline |
| Long-Term AF | [PhysioNet](https://physionet.org/content/ltafdb/) | Long rhythm/event boundary | Pending |
| CPSC 2021 | [PhysioNet](https://physionet.org/content/cpsc2021/) | AF boundary | Pending |
| QTDB / LUDB | [QTDB](https://physionet.org/content/qtdb/) / [LUDB](https://physionet.org/content/ludb/) | P/QRS/T delineation | Pending |

MIT-BIH source reference: Moody GB, Mark RG, DOI 10.1109/51.932724 and PhysioNet source above. Use source-specific citation/license and record retrieval date in experiment artifacts. A dataset being available is not blanket permission for every commercial product use.

Patient split rule: MIT-BIH records 201 and 202 belong to the same individual; group those together. Do not mix derived records, same patients or overlapping source excerpts across train/validation/test. No patient split is claimed for the four-record M0 smoke. Future train/validation/test manifests are immutable after split, include hashes, and must be audited for duplicates.

M0 streams bounded public record windows in Colab, and saves summary results on Drive; no waveforms or private data are committed. Full Icentia11k downloading is explicitly out of scope. Source data on Drive is allowed only after the relevant license and applicable data governance review.

## M1 H1 approved public research source

[BUT QDB v1.0.0](https://physionet.org/content/butqdb/1.0.0/) — DOI 10.13026/kah4-0w24; CC BY 4.0; 18 ambulatory recording sessions, 15 subjects, 1kHz single lead; expert consensus quality. Fixed 9/3/3 subject split, first three record-ID digits are subject identifier; all repeats stay together. Read bounded labelled ranges only, ECG only, no demographic file or accelerometer requested. Status: actual first Colab retrieval/training reviewed; see [H1 review](M1_H1_REVIEW.md). Attribution and protocol: [M1_H1_PROTOCOL.md](M1_H1_PROTOCOL.md). Other datasets remain pending for H2 and external robustness.

## M1b H2 source
MIT-BIH 1.0.0 first 300s/native channel 0 for 47 of 48 public records; 207 excluded for this pilot, 201/202 grouped. Fixed 30/8/8 subject split; all exposed M0 records train only. No derived records mixed. See [M1_H2_PROTOCOL.md](M1_H2_PROTOCOL.md). First Colab experiment's actual cache/manifest hashes, mask coverage and frozen prediction scores independently verified (see [H2 review](M1_H2_REVIEW.md)). H4 reuses this frozen cache without downloading new data.

## M3 H6 approved bounded public research source

[MIT-BIH Atrial Fibrillation Database v1.0.0](https://physionet.org/content/afdb/1.0.0/), DOI 10.13026/C2MW2D, ODC Attribution v1.0. Source rhythm .atr; 25 records, 23 with signals. Exclude 00735/03665 annotation-only and 04043/08405/08434 known missing ECG blocks. Use 20 fixed record groups 12/4/4 (patient identity not verified). Source 250 Hz channel 0; pure aligned 30s windows; no .qrs/.qrsc labels, no mixed-dataset training or claims of overlap-free subjects. Actual H6 ingestion reviewed, 1,236 pure windows; H7 reuses fixed record groups and source annotations, adding 24 hours of contiguous excerpts. Actual H7 24-hour excerpt run reviewed; H7 not independent external evidence. [H6 protocol](M3_H6_PROTOCOL.md).

H8 reuses existing MIT-BIH 1.0.0 H2/H4 cache with original patient split and source mask; reference patterns derived from coarse beat annotations, not physician event annotations. No new corpus or training. Local actual-input preflight done.


## M4 H9 frozen-output scope

No new dataset. Reuse exact frozen MIT-BIH H2/H4 and AFDB H6/H7 artifacts, and H8 coarse pattern proxies; metrics hash pins in `configs/m4_uncertainty.json`. Separate datasets and record identities; validation-only calibration and gate choice, previously exposed test splits for descriptive evaluation. No wearable external validation or independent OOD claim.


## M4 H10 frozen export scope

No corpus addition; H10 uses exact H7/H8/H9 archives and previous exposed holdouts, separates MIT-BIH bounded prefixes and AFDB bounded continuous excerpts. Source annotation mask used only for retrospective statistics, not claimed as synchronized learned quality output. No novel independent or wearable validation.


## H3_DATA approved bounded research source

[LUDB v1.0.1](https://physionet.org/content/ludb/1.0.1/), DOI 10.13026/eegm-h675, ODC Attribution v1.0. Source README reports 200 ten-second 500 Hz 12-lead recordings from 200 subjects; read only lead II and .ii manual landmarks, native coordinates, fixed 140/30/30 source-record/subject split. Keep raw markers/unmatched, not negatives. No merged datasets, no diagnostic labels/demographics persisted; static recordings not wearable/long-term validation. Actual Colab retrieval and 200 waveform/annotation hashes independently verified; H3_TRAIN pinned to this source run, 138/29/30 usable records, 3 excluded for unparsed markers. [Data review](M4_H3_DATA_REVIEW.md). [Protocol](M4_H3_DATA_PROTOCOL.md).

## H3_BATCH external QTDB
[QTDB v1.0.0](https://physionet.org/content/qtdb/1.0.0/) DOI 10.13026/C24K53, ODC Attribution 1.0; fixed 29 records from the original source provenance groups ST-change, supraventricular, normal-sinus (not MITDB arrhythmia excerpts, not sudden-death estimated gain). Fixed first lead, native 250 Hz, manually edited .q1c sparse landmark references formed from both leads, no training or validation selection on this source. Individual patient cross-database independence not established. Actual retrieval pending Colab. [Batch protocol](M4_H3_BATCH_PROTOCOL.md).

## H3_LONG_QRS INCART source
[INCART v1.0.0](https://physionet.org/content/incartdb/1.0.0/), DOI 10.13026/C2V88N, ODC Attribution v1.0. Fixed 19 half-hour excerpts; selected native lead II (257 Hz), dense .atr beat references. 75 excerpts originate from 32 Holter recordings, so no individual independence claimed; fiducials based on all leads, timing may be imperfect. No selection on external output. Retrieval pending Colab. [Protocol](M4_H3_LONG_QRS_PROTOCOL.md).

M5_LONG_CASCADE reuses the exact previously exposed H3 INCART record scope and verified waveform hashes, fixed lead and native coordinate system; no new dataset or patient-independence claim, no selection on this corpus.

## M7 bounded new-source research

- [MIT-BIH Supraventricular Arrhythmia Database (SVDB) v1.0.0](https://physionet.org/content/svdb/1.0.0/), DOI 10.13026/C2V30W, Open Data Commons Attribution License v1.0. Cite Greenwald SD (MIT PhD thesis, 1990) and PhysioNet as instructed by the source. Public RECORDS inventory 78 half-hour recordings; predeclared 36 train / 12 development validation / 30 reserved, lead index 0, native 128 Hz verified at actual retrieval. User starts this particular research scope explicitly through the workbench. The patient identity and cross-corpus subject overlap are unverified; record IDs are only grouping proxies. Screen duplicate waveform/long RR signatures before fitting, block on clues; no reserved retrieval or independent validation claims. No new raw source or private result belongs in GitHub. See [M7 protocol](M7_SVDB_TRANSFER_PROTOCOL.md). Icentia11k remains pending separate license and purpose review.
