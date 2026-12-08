# Requirements and artifact index

| Requirement | Evidence |
| --- | --- |
| Running research website and clear startup | `app.py`, six `ui` views, README and browser journey. Local address verified. |
| Real inference, historic and current modes | Checksummed `models.joblib`, `model_cards.json`, and `predictions.csv.gz`. Current inference uses official UFC schedules and its own artifact. |
| Correct event, fight, model and scenario controls | `ui/dashboard.py`, `ui/study.py`, browser event/ledger downloads and tests. |
| Archived timing, source identity and audit | [Data Used](../research/data_used/), [Data Sources and Research Method](../research/DATA_SOURCES_AND_METHOD.md), `combined_market_prices.csv.gz`, `splits.csv.gz`, and `data_dictionary.csv`. |
| Per-fight provenance and teaching path | Fight Analysis evidence ZIP, `docs/WORKED_EXAMPLE.md` and `docs/worked_example.json`. |
| Reproducible model and paper study | CLI, reference artifacts, calibration and robustness tables, settled ledger, test suite and executed notebook. |
| Long-running, stale, missing and failure states | Operator jobs, snapshot and artifact validation, live refresh fallback and unsupported-settlement evidence. |
| Downloads and sharing folder | Data & Downloads plus the submission ZIP. `docs/SUBMISSION.md` includes draft check-ins and Editor sharing steps. |
| Academic question, testable hypothesis, mechanism | Notebook introduction and slide 1, both authors included. |
| Sources, sample and summary visual | Slide 2 matched-bout funnel, audit counts and notebook source checks. |
| Model and variables | Slide 3 compared three learned models and the market on one common test. |
| Estimate, uncertainty, assessment and next step | Slide 4 and locked results from the same saved run. |
| Colab notebook starts Data, Method and Reflection | Seven executed code cells recreate the study. Bundle includes all frozen inputs and the worked example. |
| Exact named original December 2 count audit | Pending the original `UFC_Polymarket_Matthew_Oliver.zip`. The public snapshot has its own identity and counts. |
| Hosted or Docker verification | Local app checked. Hosting access and a local Docker/Podman runtime were unavailable for verification. |
