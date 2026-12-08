# Code walkthrough

Start with `python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501`.
It loads the reference pointer, hashes the run files, checks model
compatibility and opens [the local application](http://127.0.0.1:8501).
[Data Used](../research/data_used/) links to the packaged inputs.
Saved models and results live in `research/runs`.
Use the project README to install the Python 3.12 environment.

| File | Main path |
| --- | --- |
| `app.py` | Chooses a completed run, loads data/model resources, and dispatches the six views. |
| `ufc_research/sources.py` | `collect_inventory`, `collect_histories`, and `validate_snapshot` pull, cache, preserve, and check input files. |
| `ufc_research/data.py` | `read_bouts` cleans UFCStats, `match_markets` aligns outcomes, and `eligible_point`/ `attach_prices` verify the two quote histories. |
| `ufc_research/features.py` | `build_features` reconstructs exact earlier-bout state, and `earlier_bouts` lists the source rows. |
| `ufc_research/models.py` | `create_splits`, `development_blocks`, `fit_models`, `fit_current`, `predict` and `explain_prediction` fit and use dated artifacts. |
| `ufc_research/finance.py` | `select_positions` sees only forecast-time inputs. `settle_positions` later joins evidenced payouts. Metrics calculate net ROI and card-cluster uncertainty. |
| `ufc_research/runs.py` | `prepare_data` → `generate_predictions` → `evaluate` writes an atomic completed run, with a local job report and checksums. |
| `ufc_research/live.py` | `upcoming_cards` → `forecast_upcoming` → `refresh_prices` queries official matchup and order-book evidence. |
| `ufc_research/exports.py` | `fight_evidence` packages the selected vector, model math and both fighters' earlier bouts. `reproduction_bundle` packages verified inputs. |
| `research_cli.py` | Exposes source validation, collection, matching, features, splits, current forecasts, run and export commands. |

## Website paths

- Select an event and model in `ui/dashboard.event_page`. The event rows come
  from the run's UFCStats card and `historical_event` joins the saved
  predictions. `comparison` picks the side and selects that fighter's market
  comparator before computing the gap.
- Refresh Current / Upcoming. `live.read_card` reconfirms the card and its
  earliest official start. `live.refresh_prices` re-queries Gamma and each
  exact outcome book. The original successful retrieval remains visible on
  failure, and the age/failure gate suspends gaps from cached asks.
- Open a fight. `fight_page` loads the stored feature row and model artifact,
  runs `explain_prediction`, checks it against the saved result, and opens
  `earlier_bouts` or `fight_evidence` on request. Historical links preserve
  the bout, event, run and model. A current deep link needs a live session.
- Historical Results loads the stored tables. `ledger_view` filters or
  uses `study_ledger` to recalculate positions in a separate scenario.
  `cash_math` also powers the small per-fight sandbox.
- The Data page reads the selected artifact path; the event and ledger
  CSVs use the currently visible filtered rows. Archive bytes are prepared
  on explicit request.

## Evidence and recovery

The run directory includes UFCStats results, exact features, split assignments,
historical predictions, model cards, the ledger, score and calibration tables,
robustness and manifests. The source snapshot contains compressed exact API
responses with request IDs. `docs/WORKED_EXAMPLE.md` traces a single case.

Snapshot validation checks file hashes and refuses incompatible data. If the
locked assets are missing, retrieve the submission package or run the local
CLI after retrieving the intact frozen inputs. A failed live request can be
retried from the event page. A failed or interrupted persistent job can be
rerun with the same settings from Run Analysis. Its status lives outside
completed run directories. Saved artifacts and model resources are cached by
manifest hash. Per-session inputs and live quotes live in Streamlit session
state. Research calculations and current refreshes do not automatically
write paper positions.
