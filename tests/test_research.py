import json
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from ufc_research import data, exports, features, finance, models, runs, sources


@pytest.fixture(scope="module")
def saved():
    key = json.loads((runs.REFERENCE / "reference.json").read_text())["run_id"]
    folder = runs.REFERENCE / key
    run = runs.load_run(folder)
    return run, runs.load_models(folder, run["manifest"])


def test_identity_reverse_and_rematch():
    assert data.outcome_order(["Lopes", "Silva"], ["Jean Silva", "Diego Lopes"],
                              "If Jean Silva or Diego Lopes is declared the winner.") == (1, 0)
    assert data.outcome_order(["Lopes", "Silva"], ["Jean Silva", "Diego Lopes"], "Lopes vs Silva") is None
    bouts = pd.DataFrame([
        {"event": "UFC 1", "fight_date": "2025-01-10", "bout_id": "old", "event_id": "first",
         "fighter_a": "Chris Green", "fighter_b": "John White", "cutoff_utc": "2025-01-09"},
        {"event": "UFC 2", "fight_date": "2025-09-10", "bout_id": "new", "event_id": "second",
         "fighter_a": "Chris Green", "fighter_b": "John White", "cutoff_utc": "2025-09-09"},
    ])
    market = {"question": "John White vs. Chris Green", "outcomes": ["John White", "Chris Green"],
              "clobTokenIds": ["41", "42"], "sportsMarketType": "moneyline"}
    raw = {"yes": ({"id": 5, "eventDate": "2025-09-10"}, market, "raw"),
           "bad": ({"id": 6, "eventDate": "2025-03-10"}, market, "raw")}
    matched = data.match_markets(raw, bouts).set_index("market_id")
    assert matched.loc["yes", "bout_id"] == "new"
    assert matched.loc["yes", "token_a"] == "42"
    assert matched.loc["bad", "status"] == "review"


def test_price_interval_and_markers():
    cutoff = 2_000_000
    points = [
        {"timestamp": cutoff - 360, "resolution_seconds": 600, "price": 0.89},
        {"timestamp": cutoff - 3600, "resolution_seconds": 60, "price": 1.0},
        {"timestamp": cutoff + 1, "resolution_seconds": 0, "price": 0.25},
        {"timestamp": cutoff - 7200, "resolution_seconds": 3600, "price": 0.55},
        {"timestamp": cutoff - 4 * 86400, "resolution_seconds": 0, "price": 0.42},
    ]
    assert data.eligible_point({"data": points}, cutoff, 24)["price"] == 0.55
    assert data.eligible_point({"data": points}, cutoff, 1) is None


def test_accounting_fixture_void_and_missing_roi():
    win = finance.cash_math(0.60, 0.52, 0.01, 100, 1)
    loss = finance.cash_math(0.60, 0.52, 0.01, 100, 0)
    half = finance.cash_math(0.60, 0.52, 0.01, 100, 0.5)
    assert win["gross_gap_pp"] == pytest.approx(8)
    assert win["expected_net_per_share"] == pytest.approx(0.07)
    assert win["shares"] == pytest.approx(100 / 0.53)
    assert win["net_profit"] == pytest.approx(88.679245283)
    assert loss["net_profit"] == pytest.approx(-100)
    assert half["net_profit"] == pytest.approx(100 / 0.53 * (0.5 - 0.53))
    assert win["expected_return"] == pytest.approx(0.1320754717)
    assert finance.cluster_ratio([], [], [], 42, 1000)["estimate"] is None


def test_splits_cutoffs_symmetry_and_timing(saved):
    run, artifacts = saved
    splits = run["splits"]
    assert splits["bout_id"].is_unique
    assert splits.groupby("event_id").partition.nunique().max() == 1
    for part, later in [("train", "calibration"), ("calibration", "selection"), ("selection", "test")]:
        assert splits.loc[splits[f"used_{part}"], "available_at"].max() < splits.loc[
            splits["partition"].eq(later), "cutoff_utc"].min()
    assert artifacts["current"]["model_id"] != artifacts["historical"]["logistic"]["model_id"]
    assert artifacts["current"]["mode"] == "CURRENT_FORECAST"
    frame = run["data"][features.FEATURES].iloc[-12:]
    for model in artifacts["historical"].values():
        raw, p = models.predict(model, frame)
        assert np.isfinite(raw).all() and ((0 < p) & (p < 1)).all()
        np.testing.assert_allclose(p + models.predict(model, models.swap_inputs(frame))[1], 1, atol=1e-12)
        with pytest.raises(ValueError, match="INCOMPATIBLE_ARTIFACT"):
            models.predict(model, frame[features.FEATURES[::-1]])


def test_future_append_and_target_result_have_no_effect(saved):
    run, _ = saved
    target = run["bouts"].tail(1)
    latest = run["bouts"].iloc[:-1].copy().fillna({"fighter_a_id": "", "fighter_b_id": ""})
    fighters = data.load_fighters(sources.SNAPSHOT)
    first = features.build_features(latest, fighters, target)
    changed = target.assign(y=1 - target["y"])
    later = target.assign(bout_id="later", available_at="2030-01-01T00:00:00+00:00", y=0)
    second = features.build_features(pd.concat([latest, later], ignore_index=True), fighters, changed)
    pd.testing.assert_frame_equal(first, second)
    for side in ("a", "b"):
        assert first[f"{side}_latest_available_at"].iloc[0] < first["cutoff_utc"].iloc[0]


def test_saved_ledger_reconciles_and_evidence_reproduces(saved):
    run, artifacts = saved
    metrics = run["metrics"]
    economic = metrics["economic"]
    model = metrics["protocol"]["primary_model"]
    ledger = run["ledger"]
    settled = ledger[ledger["settlement_status"].eq("settled")]
    assert settled["net_profit"].sum() == pytest.approx(economic["net_profit"])
    assert settled["initial_cash_outlay"].sum() == pytest.approx(economic["initial_cash_outlay"])
    assert (settled["net_profit"].sum() / settled["initial_cash_outlay"].sum()) == pytest.approx(economic["estimate"])
    assert np.allclose(settled["gross_profit"] - settled["entry_fees"] - settled["exit_fees"], settled["net_profit"])
    published = run["predictions"].query("common_test and model_type == @model").sort_values(["fight_date","bout_id"])
    assert len(published) == metrics["test"]["common_bouts"]
    forecast = published.iloc[0]
    row = run["data"].set_index("bout_id", drop=False).loc[forecast["bout_id"]].to_dict()
    row.update(forecast.to_dict())
    explanation = models.explain_prediction(artifacts["historical"][model], row)
    assert explanation["calibrated_probability_a"] == pytest.approx(forecast["probability_a"])
    report = exports.fight_evidence(row, run["bouts"], run["config"], run["manifest"], sources.SNAPSHOT, explanation)
    with ZipFile(BytesIO(report)) as evidence:
        stored = json.loads(evidence.read("fight.json"))
        assert stored["prediction_id"] == forecast["prediction_id"]
        response = json.loads(evidence.read("quote_requests.json"))
        assert {item["request_id"] for item in response} == {row["quote_raw_id_a"], row["quote_raw_id_b"]}


def test_selection_cannot_look_ahead_and_keeps_original_token(saved):
    run, _ = saved
    pre = run["predictions"].query("common_test and model_type == 'logistic'").head(4)
    frame = pre[finance.DECISION_INPUTS]
    decisions = finance.select_positions(frame, 0.0, 0.01, 100)
    assert set(decisions["selected_token"]) <= set(frame["token_a"]) | set(frame["token_b"])
    with pytest.raises(ValueError):
        finance.select_positions(frame.assign(y=1), 0.0, 0.01, 100)
    resolutions = finance.market_resolutions(run["data"])
    one = finance.settle_positions(decisions, resolutions)
    reversed_payout = resolutions.assign(payout_a=resolutions["payout_b"], payout_b=resolutions["payout_a"])
    two = finance.settle_positions(decisions, reversed_payout)
    pd.testing.assert_series_equal(one["selected_token"], two["selected_token"])
    pd.testing.assert_series_equal(one["decision"], two["decision"])


def test_job_failure_leaves_completed_reference_and_records_status(saved, tmp_path, monkeypatch):
    run, _ = saved
    folder = runs.REFERENCE / run["manifest"]["run_id"]
    checksum = sources.file_hash(folder / "manifest.json")
    def fail(*_):
        raise ValueError("controlled missing source field")
    monkeypatch.setattr(runs, "reproduce", fail)
    config = run["config"] | {"name": "controlled failed case"}
    local, jobs = tmp_path / "new_runs", tmp_path / "jobs"
    with pytest.raises(ValueError, match="controlled missing source field"):
        runs.run_research(sources.SNAPSHOT, config, run_root=local, jobs=jobs)
    assert not list(local.glob("ufc-*"))
    report = json.loads(next(jobs.glob("*.json")).read_text())
    assert report["status"] == "failed"
    assert sources.file_hash(folder / "manifest.json") == checksum


def test_duplicate_completed_run_is_reused(saved, monkeypatch):
    run, _ = saved
    def duplicate(*_):
        raise AssertionError("completed reference should not refit")
    monkeypatch.setattr(runs, "reproduce", duplicate)
    path = runs.run_research(sources.SNAPSHOT, run["config"], run_root=runs.REFERENCE)
    assert path.name == run["manifest"]["run_id"]
