# Scope and known gaps

1. The separate manuscript/figure project was not available in this workspace; paper version and exact final table and figure bindings are not confirmed. Tables in results/figure_tables derive from the available older figure-revision package; sensitivity tables derive from the later local analysis.
2. Historical sources have their original imports and tree assumptions. They may require code not included, unavailable raw captures, per-run configuration manifests, feature caches and checkpoints. They are preserved as evidence, not advertised as an end-to-end reproduction environment.
3. AIR: `historical/DCA_v3_P9_staged_v1/acceptance/run_air_pair_correction.py` applies the draw-0 projection and base gamma to the 32 affected draw-1 runs. `run_screen.py` alone produces historical uncorrected outcomes for affected runs. Correction requires the original saved states and cohort manifests, which are not included.
4. CIC draw-1 uses the historical class-indexed fixed seed; USTC/ISCX draw-1 original generator has not been fully traced. Original support IDs are not included.
5. CIC features inherit 77 upstream CSV values; upstream formulas are not reconstructed. The USTC/ISCX 25-feature definitions derive from the source and sampled packet replay.
6. Derived-data table filters remove obvious identifiers and source paths, but cannot establish release authority, anonymity or compliance with third-party licenses. Current-data audits and historical dependencies may carry additional licensing restrictions.
7. Independent final testing is blocked by the data-source exposure audit. All supplied operational results are exploratory development analyses; no causal or unconditional FPR guarantee follows.
8. The Python dependency versions are the current local verification environment, not proof of historical training environment. GPU performance and complete raw-data preparation are not verified here.
