import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from ufc_research.extended_features import CAREER, MATCHUP, OPPOSITION, build_extended_features
from ufc_research.factor_study import FEATURE_SETS, fit_logit, predict_logit, run_factor_study
from ufc_research.model_upgrade import MARKET, ORIGINAL_INPUTS, REFERENCE_MODEL, STATS, run_model_upgrade
from ufc_research.runs import REFERENCE, load_run
from ufc_research.sizing import replay_sizing, select_replay_positions, size_decisions


@pytest.fixture(scope="module")
def reference():
    ref = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    return load_run(REFERENCE / ref, ["bouts", "data", "predictions", "ledger"])


def test_fractional_kelly_calculation_and_proportional_card_cap():
    decisions = pd.DataFrame({
        "decision": ["POSITION", "POSITION", "PASS"], "event_id": ["a", "a", "a"],
        "entry_price": [.48, .28, .48], "cost_per_share": [.02] * 3,
        "edge_after_cost": [.10, .10, .01], "decision_id": ["1", "2", "3"],
        "decision_reason": ["above", "above", "below"],
    })
    result = size_decisions(decisions, "Fractional Kelly", 10000, 100, .25, .06, .06)
    assert np.allclose(result["requested_budget"], [500, 250 / .7, 0])
    assert np.isclose(result["budget"].sum(), 600)
    assert np.isclose(result.at[0, "budget"] / result.at[1, "budget"], 1.4)
    assert result.at[2, "budget"] == 0


def test_win_probability_floor_screens_the_highest_ev_side_before_sizing():
    forecasts = pd.DataFrame({
        "prediction_id": ["1", "2", "3", "4"], "bout_id": ["a", "b", "c", "d"],
        "probability_a": [.10, .90, .15, .10], "price_a": [.02, .98, .07, .08],
        "price_b": [.84, .02, .95, .95],
    }).assign(event_id="card", fight_date="2026-01-01", fighter_a="A", fighter_b="B", token_a="a", token_b="b",
              quote_status="paired", partition="test", market_id="market")

    original = select_replay_positions(forecasts, .03, .02, 100, 0)
    assert original["decision"].tolist() == ["POSITION", "POSITION", "POSITION", "PASS"]
    assert original.loc[0, "edge_after_cost"] == pytest.approx(.06)
    at_floor = select_replay_positions(forecasts, .03, .02, 100, .10)
    assert at_floor["decision"].equals(original["decision"])

    guarded = select_replay_positions(forecasts, .03, .02, 100, .15)
    assert guarded["decision"].tolist() == ["PASS", "PASS", "POSITION", "PASS"]
    assert guarded["probability_floor_blocked"].tolist() == [True, True, False, False]
    assert guarded["selected_side"].tolist() == ["a", "b", "a", "a"]
    assert guarded.loc[0, "decision_reason"] == "model win chance below the minimum"
    assert guarded.loc[3, "decision_reason"] == original.loc[3, "decision_reason"]
    assert guarded.loc[:1, "budget"].eq(0).all()


def test_default_flat_sizing_reproduces_reference_ledger(reference):
    protocol = reference["metrics"]["protocol"]
    settings = dict(capital=10000, flat_stake=100, fraction=.25, fight_limit=.02, card_limit=.20,
                    threshold=protocol["threshold"], entry_cost=reference["config"]["cost_per_share"])
    forecasts = reference["predictions"].loc[reference["predictions"]["model_type"].eq(protocol["primary_model"])]
    summary, ledger, _ = replay_sizing(forecasts, reference["data"], reference["config"], **settings)
    baseline = summary.set_index("sizing_rule").loc["Flat stake"]
    expected = reference["metrics"]["economic"]
    assert baseline["net_profit"] == pytest.approx(expected["net_profit"])
    assert baseline["settled"] == expected["settled"]
    assert baseline["estimate"] == pytest.approx(expected["estimate"])

    stakes = ledger.loc[ledger["decision"].eq("POSITION")]
    assert stakes.groupby(["sizing_rule", "event_id"])["budget"].sum().max() <= 2000 + 1e-8
    assert stakes["budget"].max() <= 200 + 1e-8
    assert stakes.groupby("sizing_rule")["bout_id"].apply(frozenset).nunique() == 1
    assert summary.set_index("sizing_rule").loc["EV-weighted", "net_profit"] > baseline["net_profit"]

    guarded_summary, guarded_ledger, _ = replay_sizing(
        forecasts, reference["data"], reference["config"], **settings, minimum_win_probability=.20,
    )
    skipped = guarded_ledger.loc[guarded_ledger["probability_floor_blocked"]]
    assert skipped.groupby("sizing_rule")["bout_id"].apply(frozenset).nunique() == 1
    assert set(skipped["selected_fighter"]) == {"Ozzy Diaz", "Eric McConico"}
    assert skipped["settlement_status"].eq("pass").all()
    guarded_flat = guarded_summary.set_index("sizing_rule").loc["Flat stake"]
    assert guarded_flat["settled"] == baseline["settled"] - 2
    assert guarded_flat["net_profit"] == pytest.approx(baseline["net_profit"] + 200)

    none, _, _ = replay_sizing(forecasts, reference["data"], reference["config"], **(settings | {"threshold": 1.0}))
    assert none["settled"].eq(0).all()
    assert none["estimate"].isna().all()


def test_factor_selection_does_not_see_final_winners(reference):
    report = run_factor_study(reference)
    changed = reference["predictions"].copy()
    changed.loc[changed["partition"].eq("test"), "y"] = 1 - changed["y"]
    changed_data = reference["data"].copy()
    test_data = changed_data["fight_date"].ge(reference["config"]["test_start"])
    changed_data.loc[test_data, "y"] = 1 - changed_data.loc[test_data, "y"]
    different_test = run_factor_study(reference | {"predictions": changed, "data": changed_data})
    assert report["selected"] == different_test["selected"] == "Combined"
    assert report["scores"]["fights"].eq(698).all()
    assert np.allclose(report["forecasts"]["probability_a"], different_test["forecasts"]["probability_a"])
    assert not np.allclose(report["scores"]["accuracy"], different_test["scores"]["accuracy"])


def test_report_logistic_complements_a_reversed_matchup(reference):
    terms = FEATURE_SETS["Report factors"]
    frame = reference["data"].loc[reference["data"]["y"].notna()].iloc[:55].copy()
    pipe, slope = fit_logit(frame.iloc[:40], frame.iloc[40:], terms)
    swapped = frame.assign(**{term: -frame[term] for term in terms})
    assert np.allclose(predict_logit(pipe, terms, slope, frame) + predict_logit(pipe, terms, slope, swapped), 1)


def test_new_factors_use_strict_cutoffs_and_reverse_with_the_fighters(reference):
    bout_id = reference["predictions"].loc[reference["predictions"]["common_test"], "bout_id"].iloc[0]
    target = reference["data"].loc[reference["data"]["bout_id"].eq(bout_id)]
    archive = reference["bouts"]
    features = list(OPPOSITION | CAREER | MATCHUP)
    original = build_extended_features(archive, target)[features]

    modified = archive.copy()
    same_fight = modified["bout_id"].eq(bout_id)
    modified.loc[same_fight, "available_at"] = target["cutoff_utc"].iloc[0]
    modified.loc[same_fight, "y"] = 1 - modified.loc[same_fight, "y"]
    modified.loc[same_fight, "a_sig_landed"] = 999
    assert np.allclose(original, build_extended_features(modified, target)[features], equal_nan=True)

    reversed_tape = {col: target[("b_" if col.startswith("a_") else "a_") + col[2:]]
                     for col in target if col.startswith(("a_", "b_"))}
    reversed_fighters = target.assign(**reversed_tape, fighter_a_id=target["fighter_b_id"], fighter_b_id=target["fighter_a_id"])
    assert np.allclose(original, -build_extended_features(archive, reversed_fighters)[features], equal_nan=True)


def test_tuned_regression_reconstructs_frozen_forecasts_and_uses_a_common_cohort(reference):
    result = run_model_upgrade(reference)
    assert len(result["search"]) == 45
    assert result["selected"]["group"] == "Opponent quality"
    full = result["scores"].loc[result["scores"]["sample"].eq("All dates")].set_index("model")
    assert full["fights"].eq(698).all()
    assert full.loc[STATS, "correct"] == 450
    assert full.loc[REFERENCE_MODEL, "correct"] == 442
    assert full.loc[MARKET, "correct"] == 475
    matched = result["paired_losses"].set_index("benchmark").loc[ORIGINAL_INPUTS]
    assert matched["accuracy_change"] == pytest.approx(1 / 698)
    assert result["training"][result["selected"]["group"]][2] < reference["config"]["test_start"]
    assert result["hybrid_settings"][1] == 0
    table = result["test"].merge(result["inputs"], on="bout_id")
    fitted = result["coefficients"][result["selected"]["group"]].set_index("factor")
    contributions = table[list(fitted.index)].fillna(0) * fitted["log_odds_per_std"] / fitted["scale"]
    assert np.allclose(expit(contributions.sum(axis=1)), table[STATS])
    original = result["returns"].set_index("model").loc[REFERENCE_MODEL]
    assert original["net_profit"] == pytest.approx(reference["metrics"]["economic"]["net_profit"])
