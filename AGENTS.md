# Core-AI project operating rules

- Read docs/PROJECT_PLAN.md, docs/PROJECT_STATE.md, docs/LABEL_STANDARD.md, docs/DATA_DICTIONARY.md and docs/DATASET_REGISTRY.md before changing algorithm/data behavior.
- Keep the GitHub repository as the canonical source of code, notebooks, configs, and development state. Google Drive contains authorized research inputs and generated artifacts, not canonical source.
- Preserve original sampling coordinates, sample rate, lead identity, physical units, missing-data flags, and data provenance; window ranges are half-open. Never reinterpret missing labels as negatives.
- Use explicit patient-group splits; for MIT-BIH records 201 and 202 share the same group. Identify overlaps and derivatives across datasets before training. The M0 smoke set is infrastructure only, not a validation/test split.
- Keep code and notebook outputs separate; save experiment manifests with commit, dependency versions, dataset/split IDs, seed, reference scope, and rules/model version.
- The repository is public. Never commit patient-identifiable data, proprietary data, access tokens, credentials, raw records, model weights, or generated experiments. Use only approved public research data at M0.
- No autonomous medical diagnosis or deployment. No claims of clinical accuracy based on synthetic tensors, cherry-picked records, or infrastructure smoke tests.
- Add reproducible unit tests for changed modules. Run `python -m unittest discover -s tests -v`; update project state honestly and record limitations.
- Prefer atomic, non-destructive commits to main when explicitly authorized. Do not overwrite existing user files or publish data from Drive.
