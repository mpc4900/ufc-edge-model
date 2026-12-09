"""Replay the 20 paper backtests on the saved, out-of-sample forecasts."""

import argparse
import json

from ufc_research import runs
from ufc_research.finance import return_metrics
from ufc_research.sizing import EXPERIENCE_RULE, replay_sizing


BACKTESTS = (
    ("Backtest 1 - Full period, flat stakes", {}),
    ("Backtest 2 - Full period, experience-weighted stakes", {"rule": EXPERIENCE_RULE}),
    ("Backtest 3 - 2025, flat stakes", {"year": "2025"}),
    ("Backtest 4 - 2025, experience-weighted stakes", {"year": "2025", "rule": EXPERIENCE_RULE}),
    ("Backtest 5 - 2026, flat stakes", {"year": "2026"}),
    ("Backtest 6 - 2026, experience-weighted stakes", {"year": "2026", "rule": EXPERIENCE_RULE}),
    ("Backtest 7 - No entry cost", {"cost": 0.00}),
    ("Backtest 8 - One cent per share", {"cost": 0.01}),
    ("Backtest 9 - Four cents per share", {"cost": 0.04}),
    ("Backtest 10 - Quotes no more than 12 hours old", {"strict_quotes": True}),
    ("Backtest 11 - Expected-value-weighted stakes", {"rule": "EV-weighted"}),
    ("Backtest 12 - Quarter Kelly stakes", {"rule": "Fractional Kelly"}),
    ("Backtest 13 - Gradient boosting", {"model": "boosting"}),
    ("Backtest 14 - Random forest", {"model": "forest"}),
    ("Backtest 15 - Minimum win chance of 10%", {"win_floor": 0.10}),
    ("Backtest 16 - Minimum win chance of 15%", {"win_floor": 0.15}),
    ("Backtest 17 - Minimum win chance of 20%", {"win_floor": 0.20}),
    ("Backtest 18 - Minimum win chance of 25%", {"win_floor": 0.25}),
    ("Backtest 19 - Minimum win chance of 30%", {"win_floor": 0.30}),
    ("Backtest 20 - Minimum win chance of 40%", {"win_floor": 0.40}),
)


def replay(run, *, rule="Flat stake", year=None, cost=None, strict_quotes=False, model=None, win_floor=0.0):
    """Settle the saved predictions under one set of entry and stake rules."""
    config = run["config"]
    protocol = run["metrics"]["protocol"]
    model = model or protocol["primary_model"]
    threshold = protocol["threshold"]
    cost = config["cost_per_share"] if cost is None else cost
    stake = config["cash_budget"]
    predictions = run["predictions"]
    bouts = run["data"]

    if strict_quotes:
        ledger = runs.study_ledger(
            predictions, bouts, model, "test", threshold, cost, stake,
            quote_age=config["strict_quote_age_hours"],
        )
    else:
        forecasts = predictions.loc[predictions["model_type"].eq(model)]
        _, ledger, _ = replay_sizing(
            forecasts, bouts, config, flat_stake=stake, threshold=threshold,
            entry_cost=cost, minimum_win_probability=win_floor, rules=(rule,),
        )

    if year:
        ledger = ledger.loc[ledger["fight_date"].str.startswith(year)]
    return return_metrics(ledger, config, inference=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("number", type=int, choices=range(1, len(BACKTESTS) + 1), nargs="?",
                        help="Run a single backtest by number. The default runs all 20.")
    options = parser.parse_args()

    pointer = json.loads((runs.REFERENCE / "reference.json").read_text())
    run = runs.load_run(runs.REFERENCE / pointer["run_id"], ["data", "predictions"])
    selected = BACKTESTS[options.number - 1:options.number] if options.number else BACKTESTS
    print(f"Saved run {pointer['run_id']}")
    print(f"{'Paper backtest':59} {'Settled':>7} {'Net P&L':>13} {'Return':>9}")
    for name, settings in selected:
        result = replay(run, **settings)
        print(f"{name:59} {result['settled']:>7,} {result['net_profit']:>13,.2f} {result['estimate']:>9.2%}")


if __name__ == "__main__":
    main()
