# Project state — M0 verified, M1a reviewed, M1b H2 ready for Colab

**Date:** 2026-12-16  
**Current milestone:** M1b — independent learned H2 QRS localization. H1 pilot reviewed, not clinically finalized.  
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
 
## M1b H2 gate

| Item | State |
|---|---|
| Reviewed H1 feasibility and limitations | passed for research progression, not operational gate |
| MIT-BIH fixed source and group-aware separation | configured, 47 records / 46 subjects; 30/8/8 groups, M0 exposed records train only |
| Native coordinate data, label mask and cache | implemented and mocked-source tested; live Colab acquisition pending |
| Learned dense QRS model and threshold selection | implemented; validation only selection at 50 ms |
| XQRS native-rate comparator, 50/150 ms record metrics | implemented and deterministic tests verified |
| Colab notebook | 03_qrs_train.ipynb ready |
| H2 GPU training, held-out metrics, model artifacts | pending actual Colab execution |
| H1 fusion, external validation, remaining heads / clinical use | pending |

Local checks: 40 tests discovered; 38 passed; 2 Torch forward/backward tests skipped (local Torch unavailable, Colab runs them). Notebook source cells and Python modules compiled. Mock data is not proof of actual source ingestion or training performance.

Next: Run M1b notebook with GPU, audit data coverage and held-out H2 vs XQRS at both tolerances. See [M1_H2_PROTOCOL.md](M1_H2_PROTOCOL.md). No H1 prediction gating, final fusion or clinical deployment.
