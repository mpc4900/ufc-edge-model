import json

import numpy as np
import pandas as pd
import pytest

from ufc_research.factor_study import FEATURE_SETS, fit_logit, predict_logit, run_factor_study
from ufc_research.runs import REFERENCE, load_run
from ufc_research.sizing import replay_sizing, size_decisions


@pytest.fixture(scope="module")
def reference():
    ref = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    return load_run(REFERENCE / ref, ["data", "predictions", "ledger"])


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
