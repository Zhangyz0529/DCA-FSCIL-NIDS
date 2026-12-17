# DCA: false-alarm instability in few-shot class-incremental intrusion detection

This local research package collects DCA empirical-study code and derived tables. It is a **review candidate**, not a published repository or a fully reproducible original-data release. Distribution permission for the derived results, historical project code and third-party components is not established. No raw packets, original sample IDs, checkpoints, drawing scripts, or figures are included.

## Contents

- `src/dca_core/`: independent, small implementations for verifying finite-rank thresholds, alarms, offline integer-FP handling, 16 event states and violation rates. These are new verification implementations, not the original training code.
- `historical/`: selected original scripts kept unmodified, including base training, dual tower, incremental heads, historical evaluation, and the AIR draw-1 correction. See `docs/HISTORICAL_SOURCE_MANIFEST.csv` for paths and original SHA-256. Scripts may require original manifests, checkpoints, data arrays, companion code and the original directory layout; this package does not claim they run end to end.
- `data/`: feature dictionaries and label summaries; `configs/experiment.json` is an explanatory summary.
- `results/`: sanitized derived data, including stagewise classification, decision, operating points, reference sensitivity, order controls and tables available for drawing. Some values are at configuration level, not independent replicates. Exact paper Figure 1–9/S1–S8 input mapping cannot be confirmed without the inaccessible final LaTeX/figure project. No plotting code is provided.
- `docs/DATA_TRANSFORMS.csv`: dropped columns for most result tables. IDs, source paths and hashes were removed from exported tables, and remaining local paths were replaced. This is a basic sanitation pass, not a guarantee of anonymization or permission to release.

## Run the included checks

Requires Python, NumPy and pandas; the local verification environment used NumPy 1.26.4 and pandas 2.3.3. From this directory:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/verify_release.py
```

The second command recomputes final-stage seed blocks from the packaged 16,200 sensitivity rows and checks the 4,500 augmented operating rows and historical audit summary. It does **not** re-run model inference, independently check the 1,752 old predictions, or recreate data populations.

## Scientific scope

The 96 extra D3 operation records and 20 offline integer-FP diagnostics use exploratory replay with the original D3 trigger bypassed. Offline integer-FP diagnostics use evaluation normal labels and are not deployable calibrators. Reference budgets above 1,024 expand historical access; calibration and model selection are adaptively reused. Existing development samples are not independent capture-level confirmation. See `docs/LIMITATIONS.md`.

## Licensing and sharing

No license or author identity is asserted in this local draft. Original dataset, third-party implementation and derived-data redistribution rights must be verified by the rights holders before any public or reviewer distribution. Historical code is retained for local inspection; original raw datasets and restricted identifiers are not bundled. Do not interpret the presence of a table as approval to publish it.
