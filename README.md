# Core-AI-
ECG

## Core-AI | Holter and wearable ECG research platform

This repository implements a versioned multi-head ECG research pipeline. It is an early research prototype, not a clinical diagnostic device.

- [Detailed development plan](docs/PROJECT_PLAN.md)
- [Current project state](docs/PROJECT_STATE.md)
- [Data dictionary](docs/DATA_DICTIONARY.md)
- [Label standard](docs/LABEL_STANDARD.md)
- [Data registry](docs/DATASET_REGISTRY.md)

### Google Colab: M0

**Recommended:** [M0 one-click startup](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/M0_START_HERE.ipynb) combines both workflows below in a single Colab runtime. Authorize Drive and select Run all; monitor environment.json and smoke_report.json.

1. Open [00: Environment and synthetic multi-head smoke test](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/00_environment.ipynb).
2. Authorize Google Drive mounting (same account that owns the private research folder `MyDrive/ECG-Core-AI`). Set the runtime to GPU if available; CPU is sufficient for an initial wiring smoke.
3. Run all cells. The notebook clones the current GitHub source, runs unit checks and one optimization step on **synthetic** inputs, and saves a versioned environment report to Drive.
4. Continue with [01: Public MIT-BIH data and XQRS baseline smoke](https://colab.research.google.com/github/ouhzjin/Core-AI-/blob/main/notebooks/01_prepare_data.ipynb). It streams at most four public records, 300 seconds per record, and saves an isolated research smoke report and a small illustration.
5. Results are research infrastructure checks only, not an independent test split or evidence of clinical accuracy. No full dataset training begins automatically.

### Local deterministic checks

```sh
python -m pip install -e ".[research]"
python -m unittest discover -s tests -v
python -m ecg_core.evaluation.smoke --config configs/m0.json --output-root /path/to/research/evaluation
```

The public-data download requires network access to PhysioNet and approved usage. PyTorch/CUDA training is optional and handled separately in Colab. Do not publish data or weights, patient information, model credentials, or training outputs into this public repository. Keep the currently documented research project state updated after verified runs.
