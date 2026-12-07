"""Exploratory position sizing on the saved pre-fight opportunities."""

import numpy as np
import pandas as pd

from ufc_research.finance import DECISION_INPUTS, market_resolutions, return_metrics, select_positions, settle_positions

EXPERIENCE_RULE = "Experience-weighted"
SIZING_RULES = ("Flat stake", EXPERIENCE_RULE, "EV-weighted", "Fractional Kelly")
EXPERIENCE_FIGHTS_CAP = 10
EV_ANCHOR = 0.10
DEFAULT_WIN_FLOOR = 0.15


def select_replay_positions(predictions, threshold, entry_cost, flat_stake, minimum_win_probability):
    """Apply the win-probability floor to the original pick before using any outcomes."""
    if not 0 <= minimum_win_probability <= 1:
        raise ValueError("Minimum win probability must be between 0 and 1")
    test = predictions.loc[predictions["partition"].eq("test") & predictions["market_id"].notna(), DECISION_INPUTS]
    selected = select_positions(test, threshold, entry_cost, flat_stake)
    # The probability for fighter B comes from 1 - p(A), so allow for rounding at the floor.
    blocked = selected["decision"].eq("POSITION") & selected["selected_probability"].add(1e-12).lt(
        minimum_win_probability
    )
    selected["minimum_win_probability"] = minimum_win_probability
    selected["probability_floor_blocked"] = blocked
    selected.loc[blocked, "decision"] = "PASS"
    selected.loc[blocked, "decision_reason"] = "model win chance below the minimum"
    selected.loc[blocked, "budget"] = 0.0
    if minimum_win_probability:
        selected["decision_id"] += f"/win-floor-{minimum_win_probability:g}"
    return selected


def size_decisions(decisions, rule, capital, flat_stake, fraction, fight_limit, card_limit):
    """Size pre-settlement decisions and scale simultaneously within each card."""
    if rule not in SIZING_RULES or not (capital > 0 and flat_stake > 0 and 0 < fraction <= 1
                                      and 0 < fight_limit <= card_limit <= 1):
        raise ValueError("Invalid sizing rule or risk limits")
    result = decisions.copy()
    allowed = result["decision"].eq("POSITION")
    all_in = result["entry_price"] + result["cost_per_share"]
    expected_value = result["edge_after_cost"]
    if rule == "Flat stake":
        requested = pd.Series(flat_stake, index=result.index)
    elif rule == EXPERIENCE_RULE:
        # A matchup is only as well documented as the fighter with fewer recorded bouts.
        counts = result[["a_stat_bouts", "b_stat_bouts"]].fillna(0).clip(lower=0)
        result["experience_bouts"] = counts.min(axis=1)
        result["experience_multiplier"] = .5 + result["experience_bouts"].clip(upper=EXPERIENCE_FIGHTS_CAP).div(
            EXPERIENCE_FIGHTS_CAP
        )
        requested = flat_stake * result["experience_multiplier"]
    elif rule == "EV-weighted":
        requested = flat_stake * expected_value / EV_ANCHOR
    else:
        # Binary contract bought for c including cost: f* = (p - c) / (1 - c).
        full_kelly = expected_value.div((1 - all_in).where(all_in.lt(1)))
        requested = capital * fraction * full_kelly
    proposed = requested.where(allowed, 0).fillna(0).clip(lower=0, upper=capital * fight_limit)
    card_total = proposed.groupby(result["event_id"]).transform("sum")
    card_scale = (capital * card_limit / card_total.where(card_total.gt(0))).fillna(1).clip(upper=1)
    budget = proposed * card_scale
    result["requested_budget"] = requested.where(allowed, 0).fillna(0).clip(lower=0)
    result["budget"] = budget
    result["card_scale"] = card_scale
    result["sizing_rule"] = rule
    result["decision_id"] = result["decision_id"] + "/" + rule.lower().replace(" ", "-")
    zero = allowed & budget.le(0)
    result.loc[zero, "decision"] = "PASS"
    result.loc[zero, "decision_reason"] = "sizing rule allocated no stake"
    return result


def replay_sizing(predictions, data, config, *, flat_stake, threshold, entry_cost, capital=10000,
                  fraction=.25, fight_limit=.02, card_limit=.20, minimum_win_probability=0.0, rules=SIZING_RULES):
    """Run the requested sizing rules on identical forecasts, prices and settlements."""
    selected = select_replay_positions(predictions, threshold, entry_cost, flat_stake, minimum_win_probability)
    if EXPERIENCE_RULE in rules:
        counts = data.reindex(columns=["bout_id", "a_stat_bouts", "b_stat_bouts"])
        selected = selected.merge(counts, on="bout_id", how="left", validate="one_to_one")
    resolutions = market_resolutions(data)
    results, ledgers, series = [], [], []
    for rule in rules:
        decisions = size_decisions(selected, rule, capital, flat_stake, fraction, fight_limit, card_limit)
        ledger = settle_positions(decisions, resolutions)
        summary = return_metrics(ledger, config, inference=False)
        dates = ledger.groupby("fight_date", sort=True)["net_profit"].sum().cumsum()
        path = np.r_[0.0, dates.to_numpy()]
        drawdown = (np.maximum.accumulate(path) - path).max()
        results.append({"sizing_rule": rule, **summary, "max_cash_drawdown": drawdown})
        ledgers.append(ledger)
        series.append(pd.DataFrame({"date": dates.index, "cumulative_pnl": dates.values, "rule": rule}))
    return pd.DataFrame(results), pd.concat(ledgers, ignore_index=True), pd.concat(series, ignore_index=True)
