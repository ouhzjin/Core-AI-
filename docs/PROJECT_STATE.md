# Project state — M0 verified, M1a H1 ready for Colab

**Date:** 2026-12-16  
**Current milestone:** M1a — H1 quality data + independent quality-head pilot; original M1 also includes H2 QRS learning, not yet implemented.  
**Clinical status:** research prototype only; no validated clinical performance or clinical deployment.

## M0 actual cloud execution

- Canonical starting code: c4bf99a662292428a9e573e05a936709356e834eb92cfcc827618bb3248b1e8e.
- 2026-12-16 M0 environment report (04:10 UTC): Tesla T4, CUDA available, Python 3.13.18, Torch 2.14.1+cu130, WFDB 4.3.1; one synthetic optimizer step finite, 30,030 parameters. Not physiological model training.
- M0 public smoke (04:11 UTC): four MIT-BIH records 100/105/119/200, first 300 seconds each, native 360 Hz MLII, 150 ms match tolerance, XQRS baseline; 1546 TP, 1 FP, 1 FN, F1 99.935%, no run errors. Selected pilot only, not independent clinical validation or a trained model.
- Colab/Gemini import-path fix synced to main in 020c4e8a4921de21fa3877d19a5a02aad623b2cdda348d700ee8cbcce6ca80d3, verified 19 source cells equal to saved Drive notebook. M0_START_HERE current source preserves fix and omits saved cell outputs. No historical rewrite.
- M0 gate: actual reports and plot verified in Drive. GitHub stores source only going forward; outputs in the private project Drive.

## M1a H1 gate

| Item | State |
|---|---|
| BUT QDB 1.0.0 source and label semantics | source documentation/CSV/header checked; CC BY 4.0 attribution retained |
| Patient split | explicit 9 train / 3 validation / 3 test subject IDs; repeats grouped; data inventory pending |
| Bounded acquisition and hashed manifest | implemented; mocked-source test passes; actual network acquisition pending Colab |
| Traditional SQI baseline and H1 CNN | implemented; H1 shares M0 encoder architecture, independently trained head |
| Epoch checkpoint / resume / validation-only selection | implemented; actual GPU run and resume verification pending |
| Quality metrics | unit tested, including poor-quality false acceptance, absent labels and patient grouping |
| Colab notebook | 02_quality_train.ipynb ready, requires GPU runtime and Drive mount |
| H1 actual trained weights, validation, test results | **pending Colab execution** |
| H2 learned QRS, downstream modules and clinical validation | pending, not part of M1a |

See M1_H1_PROTOCOL.md for data, sampling, limits and evaluation.
Local deterministic tests: 28 discovered, 27 passed, 1 Torch forward/backward skipped (local PyTorch unavailable). Python and notebook source compilation checked. Mock-source preparation uses synthetic data only; does not establish actual PhysioNet accessibility or real-model performance.

## Next

Run 02_quality_train.ipynb on Colab; review dataset manifest, H1 vs SQI metrics, subgroup coverage and false accept/reject examples. No expansion to H2 or joint optimization until the quality pilot has an honest reviewed result. Do not interpret H1 window quality as clinical diagnosis or validated downstream rhythm usability.
