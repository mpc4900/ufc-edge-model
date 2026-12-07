# How to modify the project

- **Change a label or color.** Edit the specific `page_heading` call in
  `ui/dashboard.py`, `ui/study.py`, or `ui/operations.py`. The page accent
  uses `.streamlit/config.toml` and `ui/shared.py`. Rerun the browser journey
  if a label is used in its selectors.
- **Display another field.** Join the stable `bout_id` data in
  `historical_event`, then include the named column in the selected table or
  evidence ZIP. Give the displayed unit and preserve missing values.
- **Add a feature.** Confirm its information time in the source record. Add
  the pooled counts or earlier-bout inputs in `data.py` and `features.py`.
  Declare it in `FEATURE_INFO` if it is a signed fighter difference, or
  `CONTEXT_FEATURES` if it is shared. Update the feature schema version and
  dictionary evidence. Check future-append and swap tests and build a new run.
- **Change hyperparameters or add a comparator.** Add a small setting grid to
  `models.SETTINGS` and its named estimator to `models.estimator_for`. Keep
  `predict` compatible with the input schema and the shared final-test
  cohort. Rerun on a new configuration and compare development-stage log loss
  before final-test performance.
- **Explore thresholds or fees.** Use Historical Results → Decision ledger.
  The scenario changes eligibility, share size, and hypothetical cash return.
  Export the filtered ledger and sum settled dollars and outlay. A separately
  persisted change uses a copy of `research/reference_config.json` and
  `python research_cli.py --config new-config.json run`.
- **Refresh archive and cutoff.** Collect into `work/new_snapshot`; run
  research against that separate ID. A cutoff change starts in
  `data.date_cutoff`. Recollect both token histories afterward, verify quote
  age and bucket offsets, and rebuild features, partitions and fitted assets
  against the new inputs. Compare eligible counts and per-bout timestamps.
- **Diagnose missing data.** Search Data & Downloads by fighter or exact
  market ID. Inspect matched date, original outcome label, quote times and
  reason. Then check prior history and feature status in Fight Analysis.
  For an incompatible artifact, use the dependency versions and hashes in the
  saved manifest. Restore the verified files or rebuild a distinct run.
