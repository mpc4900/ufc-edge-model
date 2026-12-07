"""Tune pre-fight UFC regressions in chronological folds and score the saved test."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss

from ufc_research.extended_features import CAREER, MATCHUP, OPPOSITION, build_extended_features
from ufc_research.factor_study import fit_ridge, predict_logit, score_predictions
from ufc_research.features import SIGNED_FEATURES
from ufc_research.finance import (DECISION_INPUTS, cluster_ratio, market_resolutions, return_metrics, select_positions,
                                  settle_positions)
from ufc_research.runs import REFERENCE, load_run, package_versions
from ufc_research.sources import digest, file_hash

BASE = tuple(SIGNED_FEATURES)
ORIGINAL_INPUTS = "Original inputs"
FEATURE_GROUPS = {
    ORIGINAL_INPUTS: BASE,
    "Opponent quality": BASE + tuple(OPPOSITION),
    "Career timing": BASE + tuple(CAREER),
    "Recent form and matchup": BASE + tuple(MATCHUP),
    "All additions": BASE + tuple(OPPOSITION) + tuple(CAREER) + tuple(MATCHUP),
}
REGULARIZATION = (.01, .1, 1.0)
WINDOWS = (8, 16, None)
FOLD_YEARS = 4
REFERENCE_MODEL = "Reference logistic regression"
MARKET = "Polymarket"
STATS = "Tuned stats regression"
MARKET_CALIBRATED = "Recalibrated Polymarket"
HYBRID = "Market blend candidate"


def upgrade_identity(run):
    """Tie derived predictions to the archived input and the code that fits them."""
    folder = Path(__file__).parent
    code = {name: file_hash(folder / name) for name in
            ("model_upgrade.py", "extended_features.py", "factor_study.py")}
    manifest = run["manifest"]
    hashes = manifest["artifact_hashes"]
    inputs = {"reference_run": manifest["run_id"], "snapshot": manifest["snapshot_id"], "code": code,
              "packages": package_versions(), "archive_files": {filename: hashes[filename] for filename in
                  ("ufc_bouts.csv.gz", "bout_analysis.csv.gz", "predictions.csv.gz", "config.json")}}
    return {"experiment_id": "upgrade-" + digest(json.dumps(inputs, sort_keys=True).encode())[:12], **inputs}


def training_rows(data, cutoff, years):
    eligible = data["available_at"].lt(cutoff)
    if years is not None:
        first = (pd.Timestamp(cutoff) - pd.DateOffset(years=years)).date().isoformat()
        eligible &= data["fight_date"].ge(first)
    return data.loc[eligible]


def rolling_models(data, test_start, test_cutoff, feature_groups=FEATURE_GROUPS):
    """Select feature group, training horizon and shrinkage by pooled validation log loss."""
    end_year = pd.Timestamp(test_start).year
    folds = []
    for year in range(end_year - FOLD_YEARS, end_year):
        validation = data.loc[data["fight_date"].str.startswith(str(year)) & data["available_at"].lt(test_cutoff)]
        if not validation.empty:
            cutoff = validation["cutoff_utc"].min()
            folds.append((year, validation, {years: training_rows(data, cutoff, years) for years in WINDOWS}))
    if len(folds) < 2:
        raise ValueError("The upgrade needs at least two populated pre-test validation years.")
    earlier = pd.concat([rows for _, rows, _ in folds])
    candidates, predictions = [], []
    for group, terms in feature_groups.items():
        for years in WINDOWS:
            for regularization in REGULARIZATION:
                fold_predictions = []
                card = {"group": group, "training_years": years or 0, "regularization": regularization}
                for year, validation, train in folds:
                    fit = fit_ridge(train[years], terms, regularization)
                    probability = predict_logit(fit, terms, 1.0, validation)
                    fold_predictions.append(probability)
                    card[str(year)] = log_loss(validation["y"], probability, labels=[0, 1])
                forecast = np.concatenate(fold_predictions)
                card["log_loss"] = log_loss(earlier["y"], forecast, labels=[0, 1])
                candidates.append(card)
                predictions.append(forecast)
    ranked = pd.DataFrame(candidates).sort_values("log_loss", kind="stable")
    earlier = earlier.assign(stats_probability=predictions[ranked.index[0]])
    return ranked, earlier


def market_probability(market, stats, slope, weight):
    """Blend the two pre-fight log odds, with a temperature fitted only on earlier quotes."""
    market_score = logit(np.clip(market, 1e-6, 1 - 1e-6))
    if weight == 0:
        return expit(slope * market_score)
    stats_score = logit(np.clip(stats, 1e-6, 1 - 1e-6))
    return expit(slope * ((1 - weight) * market_score + weight * stats_score))


def choose_market_models(earlier):
    """Limit the search because there are few earlier paired Polymarket prices."""
    quoted = earlier.dropna(subset=["market_probability_a"])
    if len(quoted) < 20 or quoted["y"].nunique() < 2:
        return (1.0, 0.0), (1.0, 0.0), len(quoted), pd.DataFrame()
    rows = []
    for slope in (1.0, .8, 1.2):
        for weight in (0.0, .15, .30, .50):
            probability = market_probability(quoted["market_probability_a"], quoted["stats_probability"], slope, weight)
            rows.append({"slope": slope, "stats_weight": weight,
                         "log_loss": log_loss(quoted["y"], probability, labels=[0, 1])})
    grid = pd.DataFrame(rows).sort_values("log_loss", kind="stable")
    market = grid.loc[grid["stats_weight"].eq(0)].iloc[0]
    hybrid = grid.iloc[0]
    return (market["slope"], 0.0), (hybrid["slope"], hybrid["stats_weight"]), len(quoted), grid


def paired_losses(common, models, config):
    """Use the same fights for every comparison and bootstrap paired differences by card."""
    y = common["y"].to_numpy(dtype=int)
    log_losses, is_correct = {}, {}
    for model in models:
        probability = common[model].to_numpy()
        log_losses[model] = -np.log(np.clip(np.where(y == 1, probability, 1 - probability), 1e-15, 1))
        is_correct[model] = ((probability >= 0.5) == y).astype(float)
    pairs = [(STATS, REFERENCE_MODEL), (STATS, ORIGINAL_INPUTS), (STATS, MARKET),
             (HYBRID, MARKET), (HYBRID, MARKET_CALIBRATED)]
    rows = []
    for candidate, benchmark in pairs:
        difference = log_losses[candidate] - log_losses[benchmark]
        result = cluster_ratio(common["event_id"], difference, np.ones(len(y)),
                               config["seed"], config["bootstrap_replicates"])
        accuracy = cluster_ratio(common["event_id"], is_correct[candidate] - is_correct[benchmark], np.ones(len(y)),
                                 config["seed"], config["bootstrap_replicates"])
        rows.append({"model": candidate, "benchmark": benchmark, "log_loss_change": result["estimate"],
                     "ci_low": result["ci_low"], "ci_high": result["ci_high"], "accuracy_change": accuracy["estimate"],
                     "accuracy_ci_low": accuracy["ci_low"], "accuracy_ci_high": accuracy["ci_high"]})
    return pd.DataFrame(rows)


def as_forecasts(reference, probabilities, experiment_id, variant):
    model_id = f"{experiment_id}/{variant}"
    return reference.assign(probability_a=probabilities, raw_probability_a=probabilities, probability_b=1 - probabilities,
                            model_type=variant, model_id=model_id,
                            prediction_id=model_id + "/" + reference["bout_id"])


def fixed_rule_returns(forecasts, run):
    """Replay the published cash, costs and EV threshold against the same settlements."""
    config = run["config"]
    threshold = run["metrics"]["protocol"]["threshold"]
    resolutions = market_resolutions(run["data"])
    rows = []
    for model, forecast in forecasts.items():
        opportunities = forecast.loc[forecast["market_id"].notna(), DECISION_INPUTS]
        decisions = select_positions(opportunities, threshold, config["cost_per_share"], config["cash_budget"])
        result = return_metrics(settle_positions(decisions, resolutions), config, inference=False)
        rows.append({"model": model, **result})
    return pd.DataFrame(rows)


def run_model_upgrade(run):
    """Fit the upgrade on the frozen archive and return predictions, evidence and scores."""
    config, data = run["config"], run["data"]
    identity = upgrade_identity(run)
    reference = run["predictions"].loc[
        run["predictions"]["model_type"].eq("logistic") & run["predictions"]["partition"].eq("test")
    ].copy()
    test_cutoff = data.loc[data["fight_date"].ge(config["test_start"]), "cutoff_utc"].min()
    eligible = data["feature_status"].eq("eligible") & data["y"].notna() & data["fight_date"].ge(config["start_date"])
    training = eligible & data["available_at"].lt(test_cutoff)
    study_rows = data.loc[training | data["bout_id"].isin(reference["bout_id"])]
    extended = build_extended_features(run["bouts"], study_rows)
    earlier = extended.loc[extended["available_at"].lt(test_cutoff)].sort_values(["fight_date", "bout_id"])
    search, validation = rolling_models(earlier, config["test_start"], test_cutoff)
    market_settings, hybrid_settings, quote_count, market_search = choose_market_models(validation)
    inputs = extended.set_index("bout_id").loc[reference["bout_id"]]
    market = reference["market_probability_a"].to_numpy()
    selected = search.iloc[0]
    by_group = search.drop_duplicates("group")
    stats_by_group, coefficients = {}, {}
    trained = {}
    for choice in by_group.itertuples(index=False):
        terms = FEATURE_GROUPS[choice.group]
        train = training_rows(earlier, test_cutoff, choice.training_years or None)
        fit = fit_ridge(train, terms, choice.regularization)
        stats_by_group[choice.group] = predict_logit(fit, terms, 1.0, inputs)
        weights = fit.named_steps["logisticregression"].coef_[0]
        scales = fit.named_steps["standardscaler"].scale_
        coefficients[choice.group] = pd.DataFrame({"factor": terms, "log_odds_per_std": weights, "scale": scales})
        trained[choice.group] = len(train), train["fight_date"].min(), train["fight_date"].max()

    stats = stats_by_group[selected["group"]]
    hybrid = market_probability(market, stats, *hybrid_settings)
    probabilities = {
        STATS: stats, REFERENCE_MODEL: reference["probability_a"].to_numpy(), MARKET: market,
        MARKET_CALIBRATED: market_probability(market, stats, *market_settings), HYBRID: hybrid,
    }
    test = reference[["bout_id", "event_id", "fight_date", "cutoff_utc", "fighter_a", "fighter_b", "y",
                      "feature_id", "quote_raw_id_a", "quote_raw_id_b", "observed_a", "observed_b", "common_test"]].copy()
    test["experiment_id"] = identity["experiment_id"]
    for model, probability in (probabilities | stats_by_group).items():
        test[model] = probability
    common = test.loc[test["common_test"]]
    if common.empty:
        raise ValueError("No decisive test fights have both the reference forecast and paired Polymarket prices.")
    scores = pd.DataFrame([
        {"sample": label, "model": model, **score_predictions(rows["y"].to_numpy(dtype=int), rows[model].to_numpy())}
        for label, rows in [("All dates", common), *list(common.groupby(common["fight_date"].str[:4]))]
        for model in probabilities
    ])
    group_scores = pd.DataFrame([
        {"group": name, **score_predictions(common["y"].to_numpy(dtype=int), common[name].to_numpy())}
        for name in stats_by_group
    ])
    forecasts = {STATS: as_forecasts(reference, stats, identity["experiment_id"], "tuned-stats"),
                 HYBRID: as_forecasts(reference, hybrid, identity["experiment_id"], "market-plus-stats")}
    return {
        "identity": identity, "selected": selected.to_dict(), "scores": scores, "group_scores": group_scores,
        "search": search, "training": trained, "development_fights": len(validation), "quoted_development": quote_count,
        "market_settings": market_settings, "hybrid_settings": hybrid_settings, "market_search": market_search,
        "test": test, "paired_losses": paired_losses(common, [*probabilities, ORIGINAL_INPUTS], config),
        "coefficients": coefficients,
        "inputs": inputs[list(FEATURE_GROUPS["All additions"])].reset_index(),
        "forecasts": forecasts, "returns": fixed_rule_returns({REFERENCE_MODEL: reference, **forecasts}, run),
    }


if __name__ == "__main__":
    reference_id = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    result = run_model_upgrade(load_run(REFERENCE / reference_id, ["bouts", "data", "predictions"]))
    print(result["identity"]["experiment_id"], result["selected"])
    print(result["scores"].to_string(index=False))
    print(result["paired_losses"].to_string(index=False))
    print(result["returns"][["model", "settled", "net_profit", "estimate"]].to_string(index=False))
