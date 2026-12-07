"""Exercise real Streamlit widget callbacks with an injected network failure."""

from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from ui import dashboard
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
    app = AppTest.from_file(ROOT / "app.py", default_timeout=35)
    app.query_params["mode"] = "current"
    second = AppTest.from_file(ROOT / "app.py", default_timeout=35)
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
        fresh = app.dataframe[0].value
        assert fresh["Edge"].iloc[0] == "+3.0 pp"
        next(button for button in app.button if button.label == "Refresh market prices").click().run()
        assert not app.exception
        assert "SOURCE_UNAVAILABLE (503)" in app.warning[0].value
        stale = app.dataframe[0].value
        assert stale["Polymarket %"].iloc[0] == "58.0%"
        assert stale["Edge"].iloc[0] == "—"
        assert "cached / stale quote" in stale["Status"].iloc[0]
        second.run()
        assert not second.exception
        assert next(radio.value for radio in second.radio if radio.label == "Event group") == "Historical"
