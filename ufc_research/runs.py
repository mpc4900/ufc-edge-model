"""Reproduce the offline study and publish individual completed runs atomically."""

import fcntl
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ufc_research.data import attach_prices, inventory, match_markets, read_bouts
from ufc_research.features import FEATURES, FEATURE_INFO, FEATURE_VERSION, build_features
from ufc_research.finance import (DECISION_INPUTS, concentration, forecast_metrics, market_resolutions,
                                  return_metrics, select_positions, settle_positions)
from ufc_research.models import SETTINGS, create_splits, development_blocks, fit_current, fit_models, predict
from ufc_research.sources import ROOT, SNAPSHOT, digest, file_hash, utc_now, validate_snapshot

CONFIG = ROOT / "research" / "reference_config.json"
REFERENCE = ROOT / "research" / "runs"
OPERATIONS = ROOT / "work"
HYPOTHESIS = (
    "We test the hypothesis that Polymarket's UFC prices already reflect publicly available fighter statistics, "
    "so a model using only information known before each fight cannot consistently earn positive "
    "out-of-sample profits after trading costs."
)
ENGINE_FILES = ("sources.py", "data.py", "features.py", "models.py", "finance.py", "runs.py")
TABLES = {
    "bouts": "ufc_bouts.csv.gz", "data": "bout_analysis.csv.gz", "features": "features.csv.gz",
    "audit": "combined_market_prices.csv.gz", "splits": "splits.csv.gz", "predictions": "predictions.csv.gz",
    "ledger": "ledger.csv", "scores": "forecast_scores.csv", "calibration": "calibration.csv",
    "robustness": "robustness.csv", "thresholds": "threshold_development.csv", "dictionary": "data_dictionary.csv",
}


def configuration(path=CONFIG):
    config = json.loads(path.read_text())
    dates = [config[key] for key in ("start_date", "calibration_start", "selection_start", "test_start", "test_end")]
    if sorted(set(dates)) != dates or any(len(date) != 10 for date in dates):
        raise ValueError("INVALID_CUTOFF: chronological dates must be distinct ISO dates")
    if not (0 < config["strict_quote_age_hours"] <= config["quote_age_hours"] <= 168
            and 0 < config["cash_budget"] and 0 <= config["cost_per_share"] < 1
            and config["min_prior_bouts_each"] >= 1 and config["bootstrap_replicates"] >= 1000):
        raise ValueError("INVALID_CONFIG: check the history, quote age, cash and inference settings")
    return config


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def package_versions():
    return {name: importlib.metadata.version(name) for name in
            ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "requests")}


def code_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def input_identity(snapshot_manifest, config):
    sources = {name: file_hash(Path(__file__).with_name(name)) for name in ENGINE_FILES}
    sources["model_engine.py"] = file_hash(ROOT / "model_engine.py")
    config_hash = digest(json.dumps(config, sort_keys=True).encode())
    identity = {"snapshot_id": snapshot_manifest["snapshot_id"], "config_hash": config_hash,
                "engine_sources": sources, "dependency_versions": package_versions(), "feature_version": FEATURE_VERSION}
    return "ufc-" + digest(json.dumps(identity, sort_keys=True).encode())[:14], identity


def prepare_data(snapshot, config, progress=lambda *_: None):
    """Join source records and build chronological features with exact per-bout identity."""
    bouts, fighters, count_ufc = read_bouts(snapshot)
    markets, count_market = inventory(snapshot)
    matched = match_markets(markets, bouts)
    progress("Match market outcomes to UFCStats", int(matched["status"].eq("verified").sum()))
    audit, canonical, count_prices = attach_prices(snapshot, matched, config["quote_age_hours"])
    features = build_features(bouts, fighters, min_prior=config["min_prior_bouts_each"])
    progress("Build features from earlier bouts", len(features))

    columns = ["bout_id", "market_id", "market_url", "question", "rules", "condition_id", "gamma_event_id",
               "token_a", "token_b", "label_a", "label_b", "payout_a", "payout_b", "price_a", "price_b",
               "quote_status", "price_basis", "date_evidence", "gamma_raw_id", "schema_version"]
    quote_evidence = [f"{key}_{side}" for side in ("a", "b")
                      for key in ("age_hours", "observed", "fetched", "resolution_seconds", "quote_raw_id", "quote_status")]
    for column in columns + quote_evidence:
        if column not in canonical:
            canonical[column] = np.nan
    metadata = [key for key in bouts.columns if key not in {"cutoff_utc"} and not key.startswith(("a_", "b_"))]
    data = bouts[metadata].merge(features, on="bout_id", validate="one_to_one")
    data = data.merge(canonical[columns + quote_evidence], on="bout_id", how="left", validate="one_to_one")
    data["quote_status"] = data["quote_status"].fillna("no verified market")
    pair_sum = data["price_a"] + data["price_b"]
    data["market_probability_a"] = data["price_a"] / pair_sum
    count_features = {"all_eligible_feature_bouts": int(data["feature_status"].eq("eligible").sum()),
                      "market_bouts_with_eligible_features": int((data["market_id"].notna() &
                                                                 data["feature_status"].eq("eligible")).sum()),
                      "paired_price_bouts_with_eligible_features": int((data["market_probability_a"].notna() &
                                                                       data["feature_status"].eq("eligible")).sum())}
    return bouts, data, features, audit, {**count_ufc, **count_market, **count_prices, **count_features}


def generate_predictions(data, splits, models, run_id):
    """Predict every feature-eligible selection and test bout, regardless of price or outcome."""
    info = ["bout_id", "event_id", "fight_date", "event", "bout_url", "weight_class", "fighter_a", "fighter_b",
            "cutoff_utc", "feature_id", "y", "price_a", "price_b", "market_probability_a", "market_id", "token_a",
            "token_b", "quote_status", "observed_a", "observed_b", "age_hours_a", "age_hours_b", "quote_raw_id_a",
            "quote_raw_id_b", "price_basis"]
    indexed = data.merge(splits[["bout_id", "partition"]], on="bout_id", validate="one_to_one")
    targets = indexed[indexed["feature_status"].eq("eligible") & indexed["partition"].isin(["selection", "test"])]
    all_models = []
    for model_type, model in models.items():
        raw, p = predict(model, targets[FEATURES])
        result = targets[info + ["partition"]].copy()
        result["model_type"] = model_type
        result["model_id"] = model["model_id"]
        result["prediction_id"] = run_id + "/" + result["bout_id"] + "/" + model_type
        result["run_id"] = run_id
        result["mode"] = "HISTORICAL_OOS"
        result["raw_probability_a"], result["probability_a"], result["probability_b"] = raw, p, 1 - p
        result["common_test"] = (result["partition"].eq("test") & result["y"].notna() &
                                 result["market_probability_a"].notna())
        all_models.append(result)
    benchmark = all_models[0][all_models[0]["common_test"]].copy()
    benchmark["model_type"] = "market"
    benchmark["model_id"] = "polymarket-paired-normalized"
    benchmark["prediction_id"] = run_id + "/" + benchmark["bout_id"] + "/market"
    benchmark["raw_probability_a"] = benchmark["probability_a"] = benchmark["market_probability_a"]
    benchmark["probability_b"] = 1 - benchmark["probability_a"]
    return pd.concat([benchmark, *all_models], ignore_index=True)


def study_ledger(predictions, data, primary, partition, threshold, cost, budget, quote_age=None):
    opportunities = predictions[predictions["model_type"].eq(primary) & predictions["partition"].eq(partition)
                                & predictions["market_id"].notna()].copy()
    if quote_age is not None:
        too_old = opportunities[["age_hours_a", "age_hours_b"]].gt(quote_age).any(axis=1)
        opportunities.loc[too_old, "quote_status"] = "outside scenario quote age"
    decisions = select_positions(opportunities[DECISION_INPUTS], threshold, cost, budget)
    return settle_positions(decisions, market_resolutions(data))


def evaluate(data, predictions, primary, config):
    """Freeze the threshold by development coverage before evaluating test P&L."""
    costs = config["cost_per_share"]
    budget = config["cash_budget"]
    thresholds = []
    for threshold in config["threshold_candidates"]:
        ledger = study_ledger(predictions, data, primary, "selection", threshold, costs, budget)
        selected = ledger[ledger["decision"].eq("POSITION")]
        thresholds.append({"threshold": threshold, "positions": len(selected),
                           "cards": selected["event_id"].nunique(), "paired_candidates": int(ledger["entry_price"].notna().sum())})
    feasible = [row["threshold"] for row in thresholds if row["positions"] >= config["min_development_positions"]
                and row["cards"] >= config["min_development_cards"]]
    threshold = min(feasible, default=min(config["threshold_candidates"]))
    ledger = study_ledger(predictions, data, primary, "test", threshold, costs, budget)
    results = return_metrics(ledger, config)
    results.update(concentration(ledger))
    results["eligible_paired"] = int(ledger["entry_price"].notna().sum())
    robustness = []
    for cost in config["cost_grid"]:
        scenario = study_ledger(predictions, data, primary, "test", threshold, cost, budget)
        robustness.append({"scenario": f"flat friction ${cost:.2f}/share",
                           **return_metrics(scenario, config, inference=False)})
    strict = config["strict_quote_age_hours"]
    scenario = study_ledger(predictions, data, primary, "test", threshold, costs, budget, quote_age=strict)
    robustness.append({"scenario": f"both quote ages <= {strict}h", **return_metrics(scenario, config, inference=False)})
    for year, frame in ledger.groupby(ledger["fight_date"].str[:4]):
        robustness.append({"scenario": f"calendar year {year}", **return_metrics(frame, config, inference=False)})
    scores, cal = forecast_metrics(predictions, config)
    protocol = {"primary_model": primary, "threshold": threshold, "development_coverage_met": bool(feasible),
                "threshold_rule": "Smallest preset net EV threshold with the required development position and card coverage. "
                                  "Use the lowest preset if none meet coverage; report that fallback.",
                "test": "H0: expected net return <= 0. H1: expected net return > 0.",
                "alpha": config["alpha"], "quote_basis": "Paired v2 indicative histories; normalized pair for forecasting only",
                "cost_basis": "Assumed flat entry friction per share; no exit fee; fixed cash budget includes friction."}
    return ledger, results, protocol, scores, cal, pd.DataFrame(robustness), pd.DataFrame(thresholds)


def data_dictionary():
    rows = [{"variable": f"{key}_diff", "meaning": label + " (fighter A minus fighter B)", "units": units,
             "source": "UFCStats tape" if key in {"age", "reach", "height"} else "UFCStats prior bouts",
             "availability": "Tape retrieved retrospectively" if key in {"age", "reach", "height"} else
                             "Prior results available strictly before cutoff",
             "predictive_use": "Allowed", "missing": "One or both fighter values absent; signed input set to 0, missing flag on"}
            for key, (label, units) in FEATURE_INFO.items()]
    more_fields = [
        ("rounds_context", "Scheduled rounds inferred from published round format", "rounds", "UFCStats", "Scheduled", "Allowed", "Training median and flag"),
        ("weight_limit_context", "Standard division weight limit", "lb", "UFCStats", "Scheduled", "Allowed", "Catchweight/open/unknown use training median and flag"),
        ("cutoff_utc", "Prediction information limit", "UTC", "UFCStats date", "Prior UTC midnight", "Timing only", "Invalid"),
        ("y", "1 when fighter A wins and 0 when B wins", "indicator", "UFCStats results", "Post-event", "Training label or evaluation", "Draw or no contest"),
        ("price_a / price_b", "Observed native outcome-token indicative prices", "USD/share", "Polymarket v2", "Pre-cutoff eligible interval", "Benchmark and strategy only", "No accepted observation"),
        ("market_probability_a", "Price A divided by the two-price sum", "fraction", "Polymarket v2", "Both prices eligible", "Benchmark only", "Paired prices missing"),
        ("payout_a / payout_b", "Terminal resolution pointer, checked against UFC result", "USD/share", "Polymarket Gamma", "Post-event", "Settlement only", "Unverified settlement"),
        ("net_profit", "Shares times payout less purchase price, minus entry and exit fees", "USD", "Simulation", "Post-event", "Evaluation only", "Pass or unsupported settlement"),
        ("raw_id / request_id", "SHA-256 request key linking normalized rows to exact source", "text", "Snapshot requests", "At retrieval", "Provenance only", "No associated request"),
    ]
    rows.extend(dict(zip(rows[0], fields)) for fields in more_fields)
    return pd.DataFrame(rows)


def reproduce(snapshot, config, run_id, progress=lambda *_: None):
    """Run the same stages the notebook exposes individually; no persisted writes."""
    bouts, data, features, audit, counts = prepare_data(snapshot, config, progress)
    splits = create_splits(data, config)
    blocks = development_blocks(data, splits)
    progress("Prepare chronological folds", sum(map(len, blocks.values())))
    models, cards, primary, settings = fit_models(blocks, config, run_id)
    for key, block in blocks.items():
        splits[f"used_{key}"] = splits["bout_id"].isin(block["bout_id"])
    progress("Fit and calibrate historical models", len(models))
    predictions = generate_predictions(data, splits, models, run_id)
    ledger, economic, protocol, scores, calibration, robustness, thresholds = evaluate(data, predictions, primary, config)
    if scores.empty:
        raise ValueError("INSUFFICIENT_HISTORY: no common market/model test cohort")
    progress("Score predictions and settle paper decisions", len(ledger))
    current, current_card = fit_current(data, config, primary, settings[primary], run_id)
    held_out = predictions[predictions["model_type"].eq(primary) & predictions["common_test"]]
    for card in cards.values():
        card["common_test_bouts"] = len(held_out)
        card["common_test_dates"] = [held_out["fight_date"].min(), held_out["fight_date"].max()]
    metrics = {"counts": counts, "split_counts": {part: len(frame) for part, frame in blocks.items()},
               "economic": economic, "protocol": protocol,
               "test": {"all_eligible_forecasts": int((predictions["model_type"].eq(primary) &
                                                      predictions["partition"].eq("test")).sum()),
                        "common_bouts": len(held_out), "common_cards": held_out["event_id"].nunique(),
                        "first": held_out["fight_date"].min(), "last": held_out["fight_date"].max()}}
    tables = dict(bouts=bouts, data=data, features=features, audit=audit, splits=splits,
                  predictions=predictions, ledger=ledger, scores=scores, calibration=calibration,
                  robustness=robustness, thresholds=thresholds, dictionary=data_dictionary())
    return tables, metrics, models, cards, current, current_card


def run_research(snapshot, config, run_root=REFERENCE, jobs=OPERATIONS / "jobs", mode="EXPLORATORY", report=None):
    """Validate, calculate and atomically finalize a run. An identical job is reusable.

    Advisory locks apply on the single local host. Job status survives a
    restart; an interrupted attempt is restarted from the frozen inputs.
    """
    validated = validate_snapshot(snapshot)
    run_id, identity = input_identity(validated, config)
    destination = run_root / run_id
    jobs.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(parents=True, exist_ok=True)
    job_path = jobs / (run_id + ".json")
    with (jobs / (run_id + ".lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"JOB_RUNNING: {run_id}; inspect {job_path.name}") from error
        if destination.is_dir():
            verify_artifacts(destination)
            return destination
        started = utc_now()
        clock_start = time.monotonic()
        previous = json.loads(job_path.read_text()) if job_path.is_file() else {}
        interrupted = previous.get("status") == "running"
        stages = []

        def progress(stage, count=None, status="running", error=None):
            elapsed = round(time.monotonic() - clock_start, 2)
            stages.append({"stage": stage, "count": count, "elapsed_seconds": elapsed})
            record = {"job_id": run_id, "status": status, "started_utc": started, "updated_utc": utc_now(),
                      "elapsed_seconds": elapsed, "config": config, "stages": stages, "error": error,
                      "previous_attempt_interrupted": interrupted}
            temporary = job_path.with_suffix(".tmp")
            write_json(temporary, record)
            os.replace(temporary, job_path)
            if report:
                report(stage, count, elapsed)

        progress("Validate source snapshot", len(validated["files"]))
        try:
            with tempfile.TemporaryDirectory(prefix=".staging-", dir=run_root) as location:
                staging = Path(location)
                tables, metrics, models, cards, current, current_card = reproduce(snapshot, config, run_id, progress)
                for name, table in tables.items():
                    filename = TABLES[name]
                    compression = {"method": "gzip", "mtime": 0} if filename.endswith(".gz") else None
                    table.to_csv(staging / filename, index=False, compression=compression)
                write_json(staging / "metrics.json", metrics)
                write_json(staging / "config.json", config)
                training = {"historical": models, "current": current}
                joblib.dump(training, staging / "models.joblib", compress=3)
                write_json(staging / "model_cards.json", {"historical": cards, "current": current_card})
                manifest = {**identity, "run_id": run_id, "mode": mode, "state": "succeeded",
                            "started_utc": started, "completed_utc": utc_now(), "code_commit": code_commit(),
                            "python_version": platform.python_version(), "split_id": file_hash(staging / TABLES["splits"]),
                            "artifact_hashes": {path.name: file_hash(path) for path in sorted(staging.iterdir())}}
                write_json(staging / "manifest.json", manifest)
                verify_artifacts(staging)
                os.replace(staging, destination)
            progress("Validated and committed completed artifacts", len(tables) + 5, status="succeeded")
        except Exception as error:
            progress("Run failed", status="failed", error=f"{type(error).__name__}: {error}")
            raise
    return destination


def verify_artifacts(folder):
    """Check every artifact before the run can be used or reused."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["state"] != "succeeded":
        raise ValueError("INCOMPATIBLE_ARTIFACT: run is incomplete")
    for filename, expected in manifest["artifact_hashes"].items():
        if Path(filename).name != filename or file_hash(folder / filename) != expected:
            raise ValueError(f"INCOMPATIBLE_ARTIFACT: {filename} checksum differs")
    return manifest


def load_run(folder, tables=TABLES):
    manifest = verify_artifacts(folder)
    data = {name: read_table(folder / TABLES[name]) for name in tables}
    for key in ("config", "metrics", "model_cards"):
        data[key] = json.loads((folder / f"{key}.json").read_text())
    data["manifest"] = manifest
    return data


def read_table(path):
    string_keys = ("bout_id", "event_id", "fighter_a_id", "fighter_b_id", "market_id", "gamma_event_id",
                   "token_a", "token_b", "selected_token", "a_latest_bout_id", "b_latest_bout_id")
    return pd.read_csv(path, dtype={key: str for key in string_keys}, low_memory=False, float_precision="round_trip")


def load_models(folder, manifest):
    if manifest["dependency_versions"]["scikit-learn"] != package_versions()["scikit-learn"]:
        raise ValueError("INCOMPATIBLE_ARTIFACT: install the manifest's scikit-learn version")
    path = folder / "models.joblib"
    if file_hash(path) != manifest["artifact_hashes"][path.name]:
        raise ValueError("INCOMPATIBLE_ARTIFACT: model checksum differs")
    return joblib.load(path)
