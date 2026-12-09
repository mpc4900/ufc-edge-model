"""Exercise real Streamlit widget callbacks with an injected network failure."""

from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import app as dashboard
from ufc_research.features import FEATURES
from ufc_research.sources import ROOT


def test_live_failure_preserves_successful_quotes_and_isolates_sessions():
    now = pd.Timestamp("2026-12-07T05:25:00Z")
    card = {"event_id": "ufc-335", "event": "UFC 335", "event_url": "https://www.ufc.com/event/ufc-335",
            "fight_date": "2026-12-12", "scheduled_start": "2026-12-12T22:00:00Z",
            "schedule_fetched_at": now.isoformat(), "bouts": []}
    forecast = pd.DataFrame([{"bout_id": "official-bout", "fighter_a": "Charles Oliveira", "fighter_b": "Diego Lopes",
                              "probability_a": 0.61, "probability_b": 0.39, "official_status": "", "feature_status": "eligible"}])
    book = pd.DataFrame([{"bout_id": "official-bout", "ask_a": 0.58, "ask_b": 0.44,
                          "status_a": "available", "status_b": "available",
                          "observed_a": now.isoformat(), "observed_b": now.isoformat()}])
    app = AppTest.from_string("from app import main\nmain()", default_timeout=35)
    app.query_params["mode"] = "current"
    second = AppTest.from_string("from app import main\nmain()", default_timeout=35)
    with (patch.object(dashboard, "now_utc", return_value=now),
          patch.object(dashboard, "current_cards", return_value=[card]),
          patch.object(dashboard.live, "forecast_upcoming", return_value=forecast),
          patch.object(dashboard.live, "read_card", return_value=card),
          patch.object(dashboard.live, "refresh_prices", side_effect=[(book, now.isoformat()),
                                                                    ValueError("SOURCE_UNAVAILABLE (503)")])):
        app.run()
        next(button for button in app.button if button.label == "Refresh market prices").click().run()
        assert not app.exception
        assert "Last successful retrieval" in " ".join(c.value for c in app.caption)
        fresh = next(element.proto.body for element in app.get("html") if "Fight card and results" in element.proto.body)
        assert "58.0%" in fresh and "cached / stale" not in fresh
        next(button for button in app.button if button.label == "Refresh market prices").click().run()
        assert not app.exception
        assert "SOURCE_UNAVAILABLE (503)" in app.warning[0].value
        stale = next(element.proto.body for element in app.get("html") if "Fight card and results" in element.proto.body)
        assert "58.0%" in stale and "cached / stale quote" in stale
        suspended = dashboard.comparison(forecast.merge(book, on="bout_id"), current=True, force_stale=True)
        assert pd.isna(suspended["edge_pp"].iloc[0])
        second.run()
        assert not second.exception
        assert next(radio.value for radio in second.radio if radio.label == "Event group") == "Historical"



def test_historical_card_shows_main_event_and_draw_without_changing_forecasts():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=35)
    app.query_params.update({"page": "events", "event": "402ea3b5ee233852"})
    app.run()
    assert not app.exception
    hero = next(element.proto.body for element in app.get("html") if 'aria-label="Main event"' in element.proto.body)
    assert "Ciryl Gane" in hero and "Josh Hokit" in hero and "Unanimous decision" in hero
    assert "60.8%" in hero and "63.5%" in hero
    card = next(element.proto.body for element in app.get("html") if "Fight card and results" in element.proto.body)
    assert card.index("Ciryl Gane") < card.index("Kayla Harrison")
    assert "Lost</span> Josh Hokit" in card
    assert "Draw" in card and "Uros Medic" in card
    assert "Pick lost" in card and "-$100.00" in card


def test_legacy_paper_ledger_matches_old_workbook_headline():
    from app import earlier_backtest

    result = earlier_backtest(ROOT)
    assert result["positions"] == 9 and result["events"] == 1
    assert round(result["net"], 2) == 3304.59
    assert result["stake"] == 1796
    assert result["forecast_fights"] == 835


def test_calibration_bands_count_the_fighter_picked_on_each_side():
    from app import calibration_diagnostic

    data = pd.DataFrame({"model_type": ["logistic"] * 4, "common_test": [True, True, True, False],
                         "probability_a": [.61, .37, .64, .63],
                         "raw_probability_a": [.55, .40, .67, .54], "y": [1, 0, 0, 1]})
    bands, brier = calibration_diagnostic(data, "logistic")
    assert len(bands) == 1 and bands.iloc[0]["fights"] == 3 and bands.iloc[0]["wins"] == 2
    assert round(brier["probability_a"], 4) == round((.39**2 + .37**2 + .64**2) / 3, 4)



def test_card_pnl_is_the_whole_card_even_with_a_fight_filter():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=35)
    app.query_params.update({"page": "events", "event": "402ea3b5ee233852"})
    app.run()
    def total():
        return next(element.proto.body for element in app.get("html") if "Full card paper profit and loss" in element.proto.body)
    original = total()
    assert "9 of 9 positions settled" in original
    assert "$900.00 in settled stakes" in original and "-$92.70" in original
    next(radio for radio in app.radio if radio.label == "Show").set_value("Missing data").run()
    assert not app.exception and total() == original


def test_backtest_shows_the_full_result_and_both_years():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=35)
    app.query_params["page"] = "results"
    app.run()
    assert not app.exception

    assert {metric.label: metric.value for metric in app.metric} == {
        "Full backtest": "-$1,308.81",
        "2025 through Dec 13": "-$3,288.14",
        "2026 through Nov 21": "+$1,979.33",
    }
    assert any("-$2,229.66" in item.value for item in app.markdown)
    chart_period = app.get("button_group")[0]
    assert chart_period.value == "Full backtest"
    chart_period.set_value("2026").run()
    assert not app.exception
    assert any("2026-01-24 through 2026-11-21" in item.value for item in app.caption)
    assert any("+$1,979.33" in item.value and "+$1,408.15" in item.value for item in app.markdown)


def test_factor_slides_cover_the_model_inputs_and_open_direct_links():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=35)
    app.query_params["page"] = "factors"
    app.run()
    assert not app.exception
    selector = next(widget for widget in app.selectbox if widget.label == "Jump to a factor")
    assert set(selector.options) >= {"Opponent-adjusted rating", "Prior UFC bouts", "Division weight limit"}
    assert len(selector.options) == len(FEATURES) + 2
    assert app.header[0].value == "Opponent-adjusted rating"
    next(widget for widget in app.button if widget.label == "Next factor →").click().run()
    assert not app.exception
    assert app.header[0].value == "Prior UFC bouts"
    assert any("Why we chose it" in item.value for item in app.markdown)

    linked = AppTest.from_file(ROOT / "app.py", default_timeout=35)
    linked.query_params.update({"page": "factors", "factor": "stake_experience"})
    linked.run()
    assert not linked.exception
    assert linked.header[0].value == "Experience-weighted stakes"
