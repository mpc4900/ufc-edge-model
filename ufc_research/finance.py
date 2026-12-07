"""Price comparisons, fixed-budget settlement and event-cluster inference."""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


def cash_math(model_probability, entry_price, cost_per_share, cash_budget, payout_per_share=None):
    """Account for a $1 contract. Prices and flat entry friction are dollars/share.

    The budget includes friction at entry. Fractional payouts are actual
    dollars/share (some 50-50 resolutions pay $0.50). No exit fee is modeled.
    Returns illustrative or settled dollars without rounding and performs no I/O.
    """
    values = (model_probability, entry_price, cost_per_share, cash_budget)
    if not all(np.isfinite(values)) or not (0 <= model_probability <= 1 and 0 < entry_price < 1
                                            and 0 <= cost_per_share < 1 and cash_budget > 0):
        raise ValueError("Invalid probability, price, assumed cost, or budget")
    if payout_per_share is not None and not 0 <= payout_per_share <= 1:
        raise ValueError("Unsupported payout per share")
    all_in_entry = entry_price + cost_per_share
    shares = cash_budget / all_in_entry
    entry_cost = shares * entry_price
    entry_fees = shares * cost_per_share
    initial_cash = entry_cost + entry_fees
    net_value = model_probability - all_in_entry
    gross_profit = shares * (payout_per_share - entry_price) if payout_per_share is not None else None
    return {"gross_gap_pp": 100 * (model_probability - entry_price), "expected_net_per_share": net_value,
            "all_in_entry": all_in_entry, "shares": shares, "entry_cost": entry_cost, "entry_fees": entry_fees,
            "exit_fees": 0.0, "initial_cash_outlay": initial_cash,
            "expected_return": net_value / all_in_entry, "gross_profit": gross_profit,
            "net_profit": gross_profit - entry_fees if gross_profit is not None else None}


def select_positions(opportunities, threshold, cost_per_share, cash_budget):
    """Select at most one token using forecasts and available pre-cutoff prices only.

    Input columns MUST omit outcomes and settlements. The larger after-cost
    expected dollar value per share wins; equality goes to A. Each pass is kept.
    """
    columns = ["prediction_id", "bout_id", "event_id", "fight_date", "fighter_a", "fighter_b",
               "probability_a", "price_a", "price_b", "token_a", "token_b", "quote_status"]
    if set(opportunities.columns) != set(columns):
        raise ValueError("Position selection requires only declared pre-cutoff columns")
    result = opportunities[columns].copy()
    valid = result["probability_a"].between(0, 1) & result["price_a"].between(0, 1, inclusive="neither")
    valid &= result["price_b"].between(0, 1, inclusive="neither") & result["quote_status"].eq("paired")
    result["edge_a"] = result["probability_a"] - result["price_a"] - cost_per_share
    result["edge_b"] = 1 - result["probability_a"] - result["price_b"] - cost_per_share
    take_a = result["edge_a"].ge(result["edge_b"])
    result["selected_side"] = np.where(valid, np.where(take_a, "a", "b"), "")
    result["selected_fighter"] = np.where(valid, np.where(take_a, result["fighter_a"], result["fighter_b"]), "")
    result["selected_token"] = np.where(valid, np.where(take_a, result["token_a"], result["token_b"]), "")
    result["selected_probability"] = np.where(valid, np.where(take_a, result["probability_a"], 1 - result["probability_a"]), np.nan)
    result["entry_price"] = np.where(valid, np.where(take_a, result["price_a"], result["price_b"]), np.nan)
    result["edge_after_cost"] = np.where(valid, np.where(take_a, result["edge_a"], result["edge_b"]), np.nan)
    result["decision"] = np.where(valid & result["edge_after_cost"].ge(threshold), "POSITION", "PASS")
    result["decision_reason"] = np.select(
        [~valid, result["decision"].eq("POSITION")],
        ["missing forecast or paired prices", "net expected value meets the threshold"],
        default="net expected value below the threshold",
    )
    result["budget"] = cash_budget
    result["threshold"] = threshold
    result["cost_per_share"] = cost_per_share
    result["decision_id"] = result["prediction_id"] + f"/{threshold:g}/{cost_per_share:g}/{cash_budget:g}"
    return result


DECISION_INPUTS = ["prediction_id", "bout_id", "event_id", "fight_date", "fighter_a", "fighter_b",
                   "probability_a", "price_a", "price_b", "token_a", "token_b", "quote_status"]


def settle_positions(decisions, resolutions):
    """Join the later result after selection; keep unsupported payouts visibly unresolved."""
    ledger = decisions.merge(resolutions[["bout_id", "market_id", "payout_a", "payout_b", "resolution_status"]],
                             on="bout_id", how="left", validate="one_to_one")
    calculated = []
    for row in ledger.itertuples(index=False):
        if row.decision != "POSITION":
            calculated.append({"settlement_status": "pass"})
            continue
        payout = row.payout_a if row.selected_side == "a" else row.payout_b
        settled = row.resolution_status == "verified" and pd.notna(payout)
        values = cash_math(row.selected_probability, row.entry_price, row.cost_per_share, row.budget,
                           payout_per_share=float(payout) if settled else None)
        values.update(payout_per_share=float(payout) if settled else np.nan,
                      settlement_status="settled" if settled else "unsupported settlement",
                      evidence_class="indicative price with assumed flat entry friction")
        calculated.append(values)
    columns = ["gross_gap_pp", "expected_net_per_share", "all_in_entry", "shares", "entry_cost", "entry_fees",
               "exit_fees", "initial_cash_outlay", "expected_return", "gross_profit", "net_profit",
               "payout_per_share", "settlement_status", "evidence_class"]
    return pd.concat([ledger.reset_index(drop=True), pd.DataFrame(calculated, columns=columns).astype(
        {key: "float64" for key in columns if key not in {"settlement_status", "evidence_class"}}
    )], axis=1)


def market_resolutions(dataset):
    """Verify archived terminal Gamma payouts separately against the UFCStats result.

    Named decisive outcomes must pay the independently recorded winner. A draw
    or no contest needs an explicit description rule and observed 50-50 prices.
    The historical source does not independently verify older reversals/voids.
    """
    resolution = dataset[["bout_id", "market_id", "payout_a", "payout_b"]].copy()
    for col in ("payout_a", "payout_b"):
        resolution[col] = pd.to_numeric(resolution[col], errors="coerce")
    decisive = dataset["y"].isin([0, 1]) & resolution["payout_a"].eq(dataset["y"])
    decisive &= resolution["payout_b"].eq(1 - dataset["y"])
    rule = dataset["rules"].fillna("").str.contains(r"50\s*[-–]\s*50", regex=True)
    fractional = dataset["result_status"].isin(["draw", "no contest"]) & rule
    fractional &= resolution["payout_a"].eq(0.5) & resolution["payout_b"].eq(0.5)
    resolution["resolution_status"] = np.where(decisive | fractional, "verified", "unsupported")
    return resolution


def cluster_ratio(groups, numerators, denominators, seed, replicates):
    """Bootstrap whole UFC cards and recalculate a ratio on each draw.

    Returns percentile bounds, SE and a one-sided centered-bootstrap p-value
    evaluated at the zero null boundary. Missing denominator yields undefined ROI.
    """
    data = pd.DataFrame({"group": groups, "numerator": numerators, "denominator": denominators})
    grouped = data.groupby("group", sort=True)[["numerator", "denominator"]].sum().to_numpy(dtype=float)
    clusters = len(grouped)
    denominator = grouped[:, 1].sum()
    result = {"estimate": float(grouped[:, 0].sum() / denominator) if denominator else None,
              "se": None, "ci_low": None, "ci_high": None, "one_sided_p": None, "clusters": clusters}
    if clusters < 2 or denominator <= 0:
        return result
    rng = np.random.default_rng(seed)
    draw_indices = rng.integers(0, clusters, size=(replicates, clusters))
    totals = grouped[draw_indices].sum(axis=1)
    eligible_totals = totals[totals[:, 1] > 0]
    values = eligible_totals[:, 0] / eligible_totals[:, 1]
    if len(values) < 2:
        return result
    result.update(se=float(values.std(ddof=1)), ci_low=float(np.quantile(values, 0.025)),
                  ci_high=float(np.quantile(values, 0.975)),
                  one_sided_p=float((1 + np.sum(values - result["estimate"] >= result["estimate"])) / (1 + len(values))))
    return result


def return_metrics(ledger, config, inference=True):
    """Reconcile dollars and ROI from settled positions, with zero-cash events kept in resampling."""
    settled = ledger[ledger["settlement_status"].eq("settled")]
    position_count = int(ledger["decision"].eq("POSITION").sum())
    total = float(settled["initial_cash_outlay"].sum())
    net = float(settled["net_profit"].sum())
    result = {"opportunities": len(ledger), "positions": position_count, "settled": len(settled),
              "unsupported_settlement": position_count - len(settled), "active_cards": int(settled["event_id"].nunique()),
              "gross_profit": float(settled["gross_profit"].sum()), "entry_fees": float(settled["entry_fees"].sum()),
              "exit_fees": float(settled["exit_fees"].sum()), "net_profit": net, "initial_cash_outlay": total,
              "estimate": net / total if total > 0 else None}
    if inference:
        settled_mask = ledger["settlement_status"].eq("settled")
        safe = ledger[ledger["entry_price"].notna() & ~ledger["settlement_status"].eq("unsupported settlement")]
        result.update(cluster_ratio(safe["event_id"], safe["net_profit"].where(settled_mask, 0).fillna(0),
                                    safe["initial_cash_outlay"].where(settled_mask, 0).fillna(0),
                                    config["seed"], config["bootstrap_replicates"]))
    return result


def forecast_metrics(predictions, config):
    """Evaluate the same decisive test bouts for each model and the price proxy."""
    common = predictions[predictions["common_test"]].copy()
    scores = []
    calibration = []
    for model, frame in common.groupby("model_type", sort=False):
        y = frame["y"].astype(int)
        market = frame["market_probability_a"]
        p = frame["probability_a"]
        diff = (y - market) ** 2 - (y - p) ** 2
        inference = cluster_ratio(frame["event_id"], diff, np.ones(len(frame)),
                                  config["seed"], config["bootstrap_replicates"])
        scores.append({"model_type": model, "n": len(frame), "events": frame["event_id"].nunique(),
                       "brier": float(((y - p) ** 2).mean()), "log_loss": float(log_loss(y, p, labels=[0, 1])),
                       "accuracy": float((p.ge(0.5) == y).mean()), "brier_improvement": inference["estimate"],
                       "improvement_se": inference["se"], "improvement_low": inference["ci_low"],
                       "improvement_high": inference["ci_high"]})
        bins = np.minimum(np.floor(p * 10).astype(int), 9)
        for n, group in frame.assign(bin=bins).groupby("bin"):
            calibration.append({"model_type": model, "bin": int(n), "n": len(group),
                                "mean_probability": float(group["probability_a"].mean()),
                                "observed_win_rate": float(group["y"].mean())})
    return pd.DataFrame(scores), pd.DataFrame(calibration)


def concentration(ledger):
    """Measure dependence on a few outcomes using settled fixed-stake cash P&L."""
    settled = ledger[ledger["settlement_status"].eq("settled")]
    positive = settled.loc[settled["net_profit"].gt(0), "net_profit"]
    negative = settled.loc[settled["net_profit"].lt(0), "net_profit"]
    event_pnl = settled.groupby("event_id")["net_profit"].sum()
    return {"top_3_share_of_gains": float(positive.nlargest(3).sum() / positive.sum()) if len(positive) else None,
            "bottom_3_share_of_losses": float(negative.nsmallest(3).sum() / negative.sum()) if len(negative) else None,
            "largest_event_gain": float(event_pnl.max()) if len(event_pnl) else None,
            "largest_event_loss": float(event_pnl.min()) if len(event_pnl) else None}
