# Project state — M0 research infrastructure

**Date:** 2026-12-16
**Current milestone:** M0 — repository, data contracts, Colab entrypoints, bounded public-data smoke checks
**Clinical status:** research prototype only; no validated clinical performance, classification, or clinical deployment.

| Item | State |
|---|---|
| Development plan | committed, preserved |
| Cloud project storage | Google Drive root + notebooks/datasets/checkpoints/models/experiments/evaluation/reports/exports folders prepared |
| Python package foundation | implemented for source data contracts, MIT-BIH mapping, sample-rate mapping, research QRS matching |
| Tests | deterministic local core tests passed; exact test count and command below |
| QRS baseline | WFDB XQRS wrapper and bounded 4-record public smoke runner implemented; live PhysioNet evaluation pending Colab runtime |
| Multi-head prototype | untrained shape contract (quality/QRS/beat/embedding/rhythm); synthetic optimization check prepared for Colab; not trained on physiological data |
| Google Colab | 00 and 01 modular entrypoints plus M0_START_HERE one-click entrypoint prepared; user Drive mount and runtime execution must be verified before declaring pass |
| Dataset patient-level split | design rules documented; no training split or independent evaluation created yet |
| Training M1+ | pending; not started |

Verified local checks: `python -m unittest discover -s tests -v` (14 deterministic tests, all pass); `python -m compileall -q ecg_core scripts tests` (pass). Local environment lacks WFDB/PyTorch, so actual data acquisition and GPU validation are intentionally pending Colab. Do not treat these as model-quality tests.

## M0 gate

- [x] Source code, versioned configs and data contracts.
- [x] Deterministic unit checks for labels, sample coordinates, missing data, matching and aggregation.
- [ ] Execute 00 in Colab, confirm GPU/CPU and synthetic loss/gradient, store environment JSON.
- [ ] Execute 01 in Colab, verify four source windows, timing/labels, XQRS results, saved JSON and plot.
- [ ] Review smoke output before creating a patient-group split and training H1/H2.

## Next

After both notebooks are verified, implement M1 quality annotations and noise feature baseline, a labelled QRS segmentation learner, protocol-defined cross-dataset separation, and resume-capable training. Formal event definitions and statistics schemas must be clinically reviewed as planned. P/T delineation and rare rhythm tasks remain deferred.
