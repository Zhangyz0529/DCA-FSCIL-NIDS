# Results mapping

- `classification/R03_COMPLETE_STAGEWISE_METRICS.csv`: 3,600 stagewise model records.
- `classification/R02_CONFUSION_MATRIX_COUNTS.csv`: 62,100 integer cells; per-configuration counts, not pooled independent samples.
- `decision/R05_SCORE_DECOMPOSITION_RAW.csv`: 9,120 four-condition scores; `R06_ALARM_TRANSITION_COUNTS.csv` contains original integer transition counts.
- `security/R07_EXACT_PER_ATTACK_COUNTS.csv`: 22,364 historical class records. `R08_MATCHED_INTEGER_FP_RESULTS.csv` is offline only.
- `controls/R09_ORDER_INVARIANCE_RAW.csv` and `R10_FULL_DATA_DIAGNOSTIC_RAW.csv`: 18 order controls and 42 relaxed-label controls; access and capacity differ from five-shot experiments.
- `sensitivity/reference_sensitivity_rows.csv`: 16,200 reference sensitivity rows; final-stage seed blocks are independently recomputed by scripts/verify_release.py.
- `sensitivity/full_stage_operations_augmented.csv`: 4,500 rows including 96 gate-bypassed exploratory replay rows; `missing_20_integer_FP_diagnostic.csv` is separate.
- `figure_tables/`: numerical tables from the earlier figure revision, **not verified as the final submitted versions**. No drawing code is supplied.

Refer to DATA_TRANSFORMS.csv for removed columns. Historial source hashes in HISTORICAL_SOURCE_MANIFEST.csv bind copied scripts, not the sanitized tables to every executed run.
