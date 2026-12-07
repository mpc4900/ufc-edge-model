"""Test verified fight history and paper strategies on the same quoted bouts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ufc_research.extended_features import build_extended_features
from ufc_research.factor_study import fit_ridge, predict_logit, score_predictions
from ufc_research.finance import cluster_ratio, market_resolutions, return_metrics, settle_positions
from ufc_research.model_upgrade import (FEATURE_GROUPS, MARKET, REFERENCE_MODEL, STATS, as_forecasts,
                                       market_probability, rolling_models, run_model_upgrade, training_rows)
from ufc_research.prefight_context import (NOTICES, RECORDS, RECORD_TERMS, SOURCE_RELEASE, SOURCE_SHA256,
                                          VENUE_TERMS, context_features, fight_week_sources)
from ufc_research.runs import REFERENCE, load_run
from ufc_research.sizing import select_replay_positions, size_decisions
from ufc_research.sources import digest, file_hash

CONTEXT = "Context regression"
BLEND = "75% market blend"
COIN = "Fair coin"
STAT_WEIGHT = .25


def context_identity(upgrade):
    """Record the frozen source extract and both study implementations."""
    hashes = {path.name: file_hash(path) for path in (
        RECORDS, NOTICES, Path(__file__), Path(__file__).with_name("prefight_context.py"),
        Path(__file__).with_name("sizing.py"), Path(__file__).with_name("finance.py"),
    )}
    manifest = {"prior_experiment": upgrade["identity"], "record_source": SOURCE_RELEASE,
                "source_sha256": SOURCE_SHA256, "files": hashes}
    return {"experiment_id": "context-" + digest(json.dumps(manifest, sort_keys=True).encode())[:12], **manifest}


def paper_comparison(forecasts, run, common):
    """Use fixed settings and the same quotes across forecasts and staking rules."""
    config = run["config"]
    threshold = run["metrics"]["protocol"]["threshold"]
    cost, budget = config["cost_per_share"], config["cash_budget"]
    resolutions = market_resolutions(run["data"])
    strategies = [
        (REFERENCE_MODEL, "Flat stake"),
        (STATS, "Flat stake"),
        (CONTEXT, "Flat stake"),
        (CONTEXT, "EV-weighted"),
        (CONTEXT, "Fractional Kelly"),
        (BLEND, "Flat stake"),
        (BLEND, "Fractional Kelly"),
    ]
    rows, ledgers = [], []
    for forecast, staking in strategies:
        opportunities = forecasts[forecast].loc[forecasts[forecast]["bout_id"].isin(common["bout_id"])]
        decisions = select_replay_positions(opportunities, threshold, cost, budget, 0.0)
        if staking != "Flat stake":
            decisions = size_decisions(decisions, staking, 10000, budget, .25, .02, .20)
        ledger = settle_positions(decisions, resolutions)
        rows.append({"forecast": forecast, "strategy": staking, **return_metrics(ledger, config)})
        ledgers.append(ledger.assign(forecast=forecast, strategy=staking))
    benchmarks = common[["bout_id", "event_id", "price_a", "price_b", MARKET]].merge(
        resolutions, on="bout_id", validate="one_to_one"
    )
    benchmarks = benchmarks.loc[benchmarks["resolution_status"].eq("verified")].copy()
    for side in ("a", "b"):
        benchmarks[f"pnl_{side}"] = budget * (benchmarks[f"payout_{side}"].div(benchmarks[f"price_{side}"] + cost) - 1)
    benchmarks["market_favorite_pnl"] = benchmarks["pnl_a"].where(benchmarks[MARKET].ge(.5), benchmarks["pnl_b"])
    benchmarks["coin_expected_pnl"] = (benchmarks["pnl_a"] + benchmarks["pnl_b"]) / 2
    for name, rule, field in ((MARKET, "Flat on favorite", "market_favorite_pnl"),
                              (COIN, "Flat on random side (expected)", "coin_expected_pnl")):
        pnl = benchmarks[field]
        cash = np.full(len(pnl), budget)
        roi = cluster_ratio(benchmarks["event_id"], pnl, cash, config["seed"], config["bootstrap_replicates"])
        rows.append({"forecast": name, "strategy": rule, "settled": len(pnl), "initial_cash_outlay": cash.sum(),
                     "net_profit": pnl.sum(), **roi})
    return pd.DataFrame(rows), pd.concat(ledgers, ignore_index=True), benchmarks


def compare_to_market(fights, config):
    """Paired comparisons use the same fights and resample full event cards."""
    y = fights["y"].to_numpy(dtype=int)
    market = fights[MARKET].to_numpy()
    market_correct = (market >= .5) == y
    market_loss = -np.log(np.clip(np.where(y == 1, market, 1 - market), 1e-15, 1))
    denominators = np.ones(len(fights))
    rows = []
    for model in (CONTEXT, BLEND):
        probability = fights[model].to_numpy()
        correctness = (((probability >= .5) == y).astype(float) - market_correct)
        loss = -np.log(np.clip(np.where(y == 1, probability, 1 - probability), 1e-15, 1))
        for metric, difference in (("Winner accuracy", correctness), ("Log loss", loss - market_loss)):
            interval = cluster_ratio(fights["event_id"], difference, denominators,
                                     config["seed"], config["bootstrap_replicates"])
            rows.append({"forecast": model, "metric": metric, **interval})
    return pd.DataFrame(rows)


def run_context_study(run, upgrade):
    """Fit additions on earlier fights and compare forecasts on the frozen 2025–2026 test."""
    config, data = run["config"], run["data"]
    manifest = context_identity(upgrade)
    records = pd.read_csv(RECORDS, dtype={"fighter_id": str, "sherdog_fighter": str})
    notices = fight_week_sources(run["bouts"])
    ref = run["predictions"].loc[run["predictions"]["model_type"].eq("logistic")
                                 & run["predictions"]["partition"].eq("test")].copy()
    cutoff = data.loc[data["fight_date"].ge(config["test_start"]), "cutoff_utc"].min()
    earlier = data["y"].notna() & data["feature_status"].eq("eligible") & data["available_at"].lt(cutoff)
    earlier &= data["fight_date"].ge(config["start_date"])
    study = data.loc[earlier | data["bout_id"].isin(ref["bout_id"])]
    study = context_features(run["bouts"], build_extended_features(run["bouts"], study), records)
    history = study.loc[study["available_at"].lt(cutoff)].sort_values(["fight_date", "bout_id"])
    before = FEATURE_GROUPS[upgrade["selected"]["group"]]
    groups = {"Pre-UFC record": before + tuple(RECORD_TERMS),
              "Venue history": before + tuple(VENUE_TERMS),
              "Pre-UFC record + venue": before + tuple(RECORD_TERMS) + tuple(VENUE_TERMS)}
    search, validation = rolling_models(history, config["test_start"], cutoff, groups)
    selected = search.iloc[0]
    inputs = study.set_index("bout_id").loc[ref["bout_id"]]
    options, weights = {}, None
    for row in search.drop_duplicates("group").itertuples(index=False):
        factors = groups[row.group]
        train = training_rows(history, cutoff, row.training_years or None)
        fit = fit_ridge(train, factors, row.regularization)
        options[row.group] = predict_logit(fit, factors, 1, inputs)
        if row.group == selected["group"]:
            weights = pd.DataFrame({"factor": factors, "weight": fit["logisticregression"].coef_[0],
                                    "scale": fit["standardscaler"].scale_})
    forecast = options[selected["group"]]
    blend = market_probability(ref["market_probability_a"].to_numpy(), forecast, 1.0, STAT_WEIGHT)
    prior = upgrade["forecasts"][STATS].set_index("bout_id").loc[ref["bout_id"], "probability_a"].to_numpy()
    columns = ["bout_id", "event_id", "fight_date", "cutoff_utc", "fighter_a", "fighter_b", "y", "price_a", "price_b",
               "observed_a", "observed_b", "quote_raw_id_a", "quote_raw_id_b", "common_test"]
    comparison = ref[columns].assign(**{REFERENCE_MODEL: ref["probability_a"], STATS: prior, CONTEXT: forecast,
                                         MARKET: ref["market_probability_a"], BLEND: blend, COIN: .5})
    common = comparison.loc[comparison["common_test"]].copy()
    if common.empty:
        raise ValueError("The context study needs shared test bouts with paired Polymarket prices.")
    test_outcomes = common["y"].to_numpy(dtype=int)
    summary = []
    alternatives = pd.DataFrame(options, index=ref.index).loc[ref["common_test"]]
    for name, probabilities in (common[[REFERENCE_MODEL, STATS, CONTEXT, MARKET, BLEND, COIN]]).items():
        metrics = score_predictions(test_outcomes, probabilities.to_numpy())
        if name == COIN:
            metrics.update(accuracy=.5, correct=len(common) / 2)
        summary.append({"forecast": name, **metrics})
    group_scores = pd.DataFrame([
        {"group": name, **score_predictions(test_outcomes, probability.to_numpy())} for name, probability in alternatives.items()
    ])
    forecasts = {REFERENCE_MODEL: ref, STATS: upgrade["forecasts"][STATS],
                 CONTEXT: as_forecasts(ref, forecast, manifest["experiment_id"], "stats-context"),
                 BLEND: as_forecasts(ref, blend, manifest["experiment_id"], "market-shrink")}
    paper, ledger, benchmarks = paper_comparison(forecasts, run, common)
    matched = inputs.loc[common["bout_id"]]
    coverage = {term: int(matched[list(terms)].notna().all(axis=1).sum()) for term, terms in (
        ("pre_UFC", RECORD_TERMS), ("venue", VENUE_TERMS),
    )}
    return {
        "identity": manifest, "selected": selected.to_dict(), "validation_fights": len(validation),
        "comparison": comparison, "scores": pd.DataFrame(summary), "search": search, "groups": group_scores,
        "paired_market": compare_to_market(common, config),
        "base_validation": upgrade["selected"]["log_loss"], "forecasts": forecasts,
        "weights": weights, "input_rows": inputs.reset_index(), "coverage": coverage,
        "history_fighters": records["fighter_id"].nunique(), "history_results": len(records),
        "notices": notices, "paper": paper, "ledger": ledger, "benchmarks": benchmarks,
    }


if __name__ == "__main__":
    ref = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    run = load_run(REFERENCE / ref, ["bouts", "data", "predictions"])
    result = run_context_study(run, run_model_upgrade(run))
    print(result["identity"]["experiment_id"], result["selected"], result["coverage"])
    print(result["scores"].to_string(index=False))
    print(result["groups"].to_string(index=False))
    print(result["paper"][["forecast", "strategy", "settled", "net_profit", "estimate", "ci_low", "ci_high"]].to_string(index=False))
