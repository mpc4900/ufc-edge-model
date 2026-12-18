"""Write the student-facing notebook from shared research-engine stages."""

from pathlib import Path
from textwrap import dedent

import nbformat as nb

STEM = "Cohen Matthew Cherwin Oliver Project"


def markdown(text):
    return nb.v4.new_markdown_cell(dedent(text).strip())


def code(text):
    return nb.v4.new_code_cell(dedent(text).strip())


cells = [
    markdown("""
    ## Data
    We combine the published UFCStats bout archive (via a GitHub mirror pinned to revision 35c0f22)
    with Polymarket Gamma contract metadata and both outcome tokens' Data API v2 price histories.
    We check dated matchups, exact outcome orientation, chronology, duplicate bout IDs, quote
    bucket bounds, missing fighter histories, and the reconciliation from raw inventory to test.
    The UFC-tag search can miss contracts and includes other promotions. Tape data came from a
    later extraction, and historical order-book depth and fees are largely unavailable.
    """),
    markdown("""
    ## Method
    Fit regularized logistic regression, shallow gradient boosting, and random forest to mirrored
    UFCStats differences and shared card context. Choose modest settings on earlier chronological
    folds, calibrate on a later segment, choose the primary model by development log loss, then
    compare on the common final-test sample. Omitted factors such as injuries and training camps
    can affect predictions. The price-coverage filter creates selection bias. Date-only sport
    results and binned market observations introduce timing and measurement error. We handle
    chronology conservatively, keep missing records visible, and compare alternative quote ages
    and assumed costs. No official trading execution is inferred.
    """),
    markdown("""
    ## Reflection
    - **Collecting.** UFCStats put a browser check in front of our data download, and the
      December 2 archive was unavailable. We rebuilt the sample from a pinned mirror.
      Next time, we'd save a dated copy of each source response and its checksum as we collect it.
    - **Importing.** Some contracts listed only a surname, and some UFCStats cards appeared
      twice under different names. We checked both fighters, the card date, and the outcome
      IDs. We'd start with a match log that records why we accepted or excluded each contract.
    - **Analyzing.** To calculate a paper return, we had to track the forecast, entry price,
      assumed cost, and verified payout separately. Next time, we'd collect time-stamped asks,
      available size, and fees as the markets trade and reserve later cards to test any
      changes to the staking rule.
    - **Presenting.** The winner forecasts and the paper returns use different counts because
      the model can pass on a fight. We'd show the fight and position counts beside each
      result and put the favorite-versus-underdog comparison next to the flat-stake return.
    """),
    markdown("""
    # Can public UFC fighter statistics beat Polymarket prices?
    **Matthew Cohen and Oliver Cherwin**

    Quantitative Methods and Data Analysis in Finance · American University · Fall 2026

    We test the hypothesis that Polymarket's UFC prices already reflect publicly available fighter
    statistics, so a model using only information known before each fight cannot consistently
    earn positive out-of-sample profits after trading costs.

    A fan might pay a premium to back a favored athlete. A disciplined counterparty could buy the
    other outcome at better terms, while informed participants or market makers may correct the
    imbalance before we observe the price. These data cannot identify specific counterparties or
    infer fandom from prices. Trading volume could be related to efficiency in either direction.
    """),
    markdown("""
    ## Setup and the frozen reference
    **Local:** clone or download the GitHub project. Install the pinned `research-requirements.txt`
    and run this notebook from the project root or its deliverables folder.
    Use Python 3.12 and Matplotlib 3.11.2.

    **Colab:** select a Python 3.12 CPU runtime and run the setup cell.
    It downloads the `final` GitHub tag and installs the pinned libraries.
    The analysis uses the bundled historical data.
    """),
    code("""
    import importlib.metadata
    import json
    import os
    from pathlib import Path
    import subprocess
    import sys
    try:
        from google import colab
    except ImportError:
        colab = None

    if colab is not None:
        project = Path("/content/ufc_edge_research_final")
        if not project.exists():
            subprocess.run([
                "git", "clone", "--depth", "1", "--branch", "final",
                "https://github.com/mpc4900/ufc-edge-model.git", str(project),
            ], check=True)
        os.chdir(project)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", "research-requirements.txt",
             "matplotlib==3.11.2"],
            check=True,
        )
    else:
        here = Path.cwd()
        project = next((folder for folder in (here, *here.parents)
                        if (folder / "research" / "runs" / "reference.json").is_file()), None)
        if project is None:
            raise FileNotFoundError("Run from the downloaded GitHub project directory.")

    sys.path.insert(0, str(project))
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display
    from ufc_research import sources, runs, models, features, finance, sizing

    config = runs.configuration(project / "research" / "reference_config.json")
    snapshot_path = project / "research" / "public_snapshot"
    snapshot = sources.validate_snapshot(snapshot_path)
    run_id = json.loads((project / "research" / "runs" / "reference.json").read_text())["run_id"]
    reference_path = project / "research" / "runs" / run_id
    reference = runs.load_run(reference_path, ["scores", "ledger", "predictions"])
    print(f"Python {sys.version.split()[0]} | snapshot {snapshot['snapshot_id']} | reference {run_id}")
    display(pd.Series(runs.package_versions(), name="Versions used in this execution"))
    """),
    markdown("""
    ## 1. Inventory, matching and pre-fight features
    The transaction dataset concerns one distinct UFCStats bout at the shared cutoff, not one row per token
    or model. Named tokens map to known athletes on a verified card date. Older short labels need both
    full names in the contract. The two v2 prices must have completed observation intervals by the
    forecast cutoff. Endpoint histories serve a chart price, so this is evidence about prices, not fills.

    The date-only cutoff is 00:00 UTC the day before the published UFCStats date. Earlier bouts become
    available conservatively at date + 2 days (UTC), and must fall strictly before that cutoff.
    Static measurements may have been recorded retrospectively. Recent form, Elo, striking, takedowns,
    submitted attempts and control come from earlier fights. UFC debutants are withheld.
    """),
    code("""
    bouts, analysis, feature_rows, audit, counts = runs.prepare_data(snapshot_path, config)
    display(pd.Series(counts, name="Count").to_frame())
    assert bouts.bout_id.is_unique and feature_rows.bout_id.is_unique
    for side in ("a", "b"):
        available = feature_rows[f"{side}_latest_available_at"]
        assert (available.eq("") | available.lt(feature_rows["cutoff_utc"])).all()

    comparison_rows = analysis[analysis.market_probability_a.notna() & analysis.feature_status.eq("eligible")]
    print("Paired prices and valid inputs:", len(comparison_rows), "distinct bouts")
    display(comparison_rows[["market_probability_a", "a_experience", "b_experience",
                             "age_hours_a", "age_hours_b", "missing_feature_count"]].describe().round(2))
    display(audit.groupby(["status", "reason"]).size().sort_values(ascending=False).head(12))
    """),
    markdown("""
    ## 2. Chronological model comparison
    Earlier score-only bouts can train each classifier. Each parameter grid is evaluated on two
    earlier folds. The selected estimators are fit on the training partition. A later half-year
    estimates the logistic calibration slope, then another half-year selects the primary model
    by log loss. These settings precede the final-test evaluation in this reconstruction.
    Eligible labels must be available before the next stage's first cutoff.
    """),
    code("""
    split = models.create_splits(analysis, config)
    blocks = models.development_blocks(analysis, split)
    display(pd.DataFrame([
        {"stage": name, "bouts used": len(frame), "first": frame.fight_date.min(),
         "last": frame.fight_date.max(), "last available label": frame.available_at.max()}
        for name, frame in blocks.items()
    ]))
    fitted, cards, primary, settings = models.fit_models(blocks, config, run_id)
    display(pd.DataFrame([
        {"model": card["label"], "setting": card["selected_setting"],
         "calibration slope": card["calibration_slope"], "development log loss": card["selection_log_loss"]}
        for card in cards.values()
    ]).round(4))
    print("Primary model:", cards[primary]["label"])
    """),
    markdown("""
    ## 3. Forecast accuracy, calibration and uncertainty
    Compare the same decisive test bouts. Normalize the paired quotes so their probabilities
    sum to one. Brier score and log loss reward good probabilities. The paired Brier improvement
    is the market's squared error minus the model's squared error. The bootstrap resamples whole
    UFC cards, keeping dependencies within cards, with a fixed seed.
    """),
    code("""
    predictions = runs.generate_predictions(analysis, split, fitted, run_id)
    scores, calibration_bins = finance.forecast_metrics(predictions, config)
    display(scores.round(4))
    assert scores["n"].nunique() == 1 and scores["events"].nunique() == 1
    np.testing.assert_allclose(scores["brier"], reference["scores"]["brier"], atol=1e-9)

    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    for idx, (model_name, bins) in enumerate(calibration_bins.groupby("model_type", sort=False)):
        label = models.MODEL_LABELS.get(model_name, "Polymarket")
        ax.plot(bins.mean_probability, bins.observed_win_rate, marker="o", label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean forecast in bin", ylabel="Observed win rate")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    plt.show()
    display(calibration_bins.pivot(index="bin", columns="model_type", values="n").fillna(0).astype(int))
    """),
    markdown("""
    ## 4. Simulated returns and inference

    The null is expected net ROI at or below zero. The alternative is positive net ROI, with a
    one-sided 5% test. Preset thresholds are compared only for coverage on the development
    sample. Each position uses a fixed cash budget including a flat assumed friction per share.
    Among eligible observations, choose at most one token using the larger value of model
    probability minus token price minus assumed cost. Pass when the value is under the threshold.

    Shares = budget / (indicative price + assumed cost per share).
    Gross P&L = shares × (settlement − entry price).
    Net P&L = gross P&L − transaction costs.
    Aggregate ROI divides summed net P&L by summed entry cash including entry cost. Payouts
    are evaluated later. Unsupported payouts stay visibly listed and are outside settled ROI.
    """),
    code("""
    ledger, economic, protocol, checked_scores, _, robustness, development = runs.evaluate(
        analysis, predictions, primary, config
    )
    display(development)
    display(pd.Series(economic, name="Primary cash-return results").to_frame())
    settled = ledger[ledger.settlement_status.eq("settled")].copy()
    net = settled.net_profit.sum()
    denominator = settled.initial_cash_outlay.sum()
    assert np.isclose(net / denominator, economic["estimate"])
    assert np.isclose(economic["estimate"], reference["metrics"]["economic"]["estimate"], atol=1e-9)
    assert np.isclose(settled.entry_fees.sum(), economic["entry_fees"], atol=1e-9)
    assert len(settled) == reference["metrics"]["economic"]["settled"]

    daily = settled.groupby("fight_date").net_profit.sum().cumsum()
    fig, ax = plt.subplots(figsize=(7.0, 3.7))
    ax.plot(pd.to_datetime(daily.index), daily.values, color="#a62227", lw=2)
    ax.axhline(0, color="gray", lw=0.7)
    ax.set(ylabel="Cumulative fixed-budget cash P&L (USD)", xlabel="UFC card date")
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.show()
    print(f"After assumed costs, settled ROI was {economic['estimate']:.2%} "
          f"(SE {economic['se']:.2%}, 95% interval {economic['ci_low']:.2%} to "
          f"{economic['ci_high']:.2%}; one-sided p = {economic['one_sided_p']:.3f}).")
    """),
    markdown("""
    ### Market favorite benchmark

    The favorite is the fighter with the higher pre-fight Polymarket price. At an equal
    price, the benchmark buys side A, as on the website. Model positions in tied markets
    appear separately. The table compares the original flat-stake model with buying the
    favorite on exactly the same fights where the model placed a bet and the payout was
    verified. Both rules use the same cash budget and assumed friction. Positions with
    unsupported payouts are counted as selections and excluded from cash returns.

    We also apply the website's rule of buying the favorite on every verified fight in
    the common forecast test. The model can pass on those fights, so the number of
    settled bets and the cash committed can differ in that comparison.
    """),
    code("""
    def favorite_paper_profit(fights):
        favorite_a = fights.price_a.ge(fights.price_b)
        price = fights.price_a.where(favorite_a, fights.price_b)
        payout = fights.payout_a.where(favorite_a, fights.payout_b)
        all_in_price = price + config["cost_per_share"]
        return config["cash_budget"] * (payout / all_in_price - 1)

    positions = ledger.loc[ledger.decision.eq("POSITION")].copy()
    favorite_a = positions.price_a.ge(positions.price_b)
    chose_favorite = positions.selected_side.eq("a").eq(favorite_a)
    positions["Model backed"] = np.select(
        [positions.price_a.eq(positions.price_b), chose_favorite],
        ["Tied market", "Favorite"], default="Underdog",
    )
    settled_mask = positions.settlement_status.eq("settled")
    positions.loc[settled_mask, "favorite_pnl"] = favorite_paper_profit(positions.loc[settled_mask])

    def compare_positions(label, group):
        paid = group.loc[group.settlement_status.eq("settled")]
        cash = paid.initial_cash_outlay.sum()
        model_profit = paid.net_profit.sum()
        favorite_profit = paid.favorite_pnl.sum()
        return {
            "Model backed": label,
            "Positions": len(group),
            "Settled": len(paid),
            "Cash per strategy ($)": cash,
            "Model P&L ($)": model_profit,
            "Favorite P&L ($)": favorite_profit,
            "Model ROI (%)": 100 * model_profit / cash if cash else None,
            "Favorite ROI (%)": 100 * favorite_profit / cash if cash else None,
        }

    side_breakdown = [compare_positions(side, rows) for side, rows in positions.groupby("Model backed")]
    total = compare_positions("All model positions", positions)
    display(pd.DataFrame([*side_breakdown, total]).set_index("Model backed").round(2))
    assert total["Positions"] == economic["positions"] and total["Settled"] == economic["settled"]
    assert np.isclose(total["Model P&L ($)"], economic["net_profit"])
    assert positions.loc[settled_mask, "favorite_pnl"].notna().all()

    underdogs = positions["Model backed"].eq("Underdog").sum()
    print(f"The model backed {underdogs} underdogs in {len(positions)} positions "
          f"({underdogs / len(positions):.1%}).")

    common = predictions.loc[predictions.model_type.eq(primary) & predictions.common_test]
    payouts = finance.market_resolutions(analysis)[["bout_id", "payout_a", "payout_b", "resolution_status"]]
    common = common.merge(payouts, on="bout_id", validate="one_to_one")
    common = common.loc[common.resolution_status.eq("verified")]
    market_profit = favorite_paper_profit(common).sum()
    market_cash = len(common) * config["cash_budget"]
    common_model = ledger.loc[ledger.bout_id.isin(common.bout_id)]
    common_returns = finance.return_metrics(common_model, config, inference=False)
    print(f"Across {len(common)} verified common test fights, buying the favorite returned "
          f"{market_profit / market_cash:.2%} on ${market_cash:,.0f}. The model settled "
          f"{common_returns['settled']} bets and returned {common_returns['estimate']:.2%} "
          f"on ${common_returns['initial_cash_outlay']:,.0f}.")
    """),
    markdown("""
    ### Experience-weighted stakes by year
    We saved the flat-stake strategy as the primary test before adding experience-weighted
    stakes and minimum win-probability floors. Both changes reuse the same held-out fights.
    The results from those changes are exploratory. A later holdout would give us a fresh
    test of either rule.

    This replay uses the original model's picks, prices and cost assumptions.
    Take the smaller of the two fighters' prior UFC bout counts with recorded statistics.
    The stake starts at half the base amount and rises by one tenth of the base amount
    per bout, through ten bouts. The full test and both calendar years are shown together.
    """),
    code("""
    original_forecasts = predictions[predictions.model_type.eq(primary)]
    _, sizing_ledger, _ = sizing.replay_sizing(
        original_forecasts, analysis, config, flat_stake=config["cash_budget"],
        threshold=protocol["threshold"], entry_cost=config["cost_per_share"],
        rules=("Flat stake", sizing.EXPERIENCE_RULE),
    )
    results_by_period = {}
    for rule, entries in sizing_ledger.groupby("sizing_rule"):
        years = entries.groupby(entries.fight_date.str[:4])
        periods = {"Full backtest": entries, **dict(iter(years))}
        results_by_period[rule] = {}
        for label, period in periods.items():
            results_by_period[rule][label] = {
                "first": period.fight_date.min(), "last": period.fight_date.max(),
                **finance.return_metrics(period, config),
            }
    comparison = pd.DataFrame([
        {"Rule": rule, "Period": label, "Settled bets": result["settled"],
         "Cash committed": result["initial_cash_outlay"], "Net P&L": result["net_profit"],
         "ROI": result["estimate"], "Card-bootstrap SE": result["se"]}
        for rule, periods in results_by_period.items() for label, result in periods.items()
    ])
    display(comparison.round(4))
    assert np.isclose(results_by_period["Flat stake"]["Full backtest"]["net_profit"], economic["net_profit"])
    """),
    markdown("""
    ## 5. Robustness and limitations
    The friction grid changes the eligible side and whether the rule buys. The tighter quote policy
    changes which records can be used. Year-by-year outcomes describe time variation and are not
    separately confirmatory tests. The bootstrap resamples the observed cards and recomputes the
    aggregate ratio. Its one-sided p-value uses the bootstrap distribution centered at the reference
    point estimate to approximate variation under the zero null boundary.
    """),
    code("""
    display(robustness[["scenario", "positions", "settled", "net_profit", "estimate"]].round(4))
    example = json.loads((project / "docs" / "worked_example.json").read_text())
    row = example["bout"]
    lookup = predictions[predictions.prediction_id.eq(row["prediction_id"])].iloc[0]
    assert np.isclose(lookup.probability_a, row["probability_a"], atol=1e-9)
    print(row["fighter_a"], "vs", row["fighter_b"], "|", row["cutoff_utc"])
    print("Pick gap (points):", round(example["pick_gap_pp"], 4), "| paper decision:", example["decision"]["decision"])
    display(ledger[ledger.bout_id.eq(row["bout_id"])][
        ["selected_fighter", "entry_price", "cost_per_share", "decision", "decision_reason", "settlement_status"]
    ])
    """),
    markdown("""
    The v2 price observations suggest the market was more accurate on this sample, and the
    strategy did not show evidence of positive net returns under the stated conditions.
    The uncertainty interval is wide enough to include both losses and gains. We cannot
    establish execution at these prices, identify a causal fan-demand effect, or generalize
    our result to all UFC markets. A prospective test storing both venue timestamps and available
    size, plus historical taker-fee evidence, would address the most consequential gaps.
    """),
    markdown("""
    ## Reproduction and exports
    The bundled reference pointer, manifests, data dictionary, explicit split fields, source JSONL,
    feature rows, model cards, predictions and decisions permit row-by-row verification. Output
    below goes to a separate local folder. If downloaded from the site, the financial summary
    matches the reference run to within 1e-9 for proportions on the tested environment.

    [UFCStats](https://ufcstats.com/statistics/events/completed?page=all) ·
    [Pinned extraction](https://github.com/Greco1899/scrape_ufc_stats/tree/35c0f2295ca3988d81a88d09fb6a0946b1b3e5f1) ·
    [Polymarket Data API v2](https://data-api.polymarket.com/v2/docs)
    """),
    code("""
    output = project / "work" / "notebook_outputs"
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "reproduced_forecast_scores.csv", index=False)
    ledger.to_csv(output / "reproduced_ledger.csv", index=False)
    runs.write_json(output / "reproduced_economic.json", economic)
    runs.write_json(output / "reproduced_experience_returns.json", results_by_period)
    runs.write_json(output / "reproduced_favorite_comparison.json", {
        "positions_by_side": side_breakdown,
        "total": total,
        "common_test": {
            "fights": len(common),
            "favorite_profit": float(market_profit),
            "favorite_cash": float(market_cash),
            "model": common_returns,
        },
    })
    print("Verified the same reference forecasts and economic totals.")
    print("Wrote scores, ledger, and economic results in work/notebook_outputs.")
    """),
]


if __name__ == "__main__":
    folder = Path("research/deliverables")
    folder.mkdir(parents=True, exist_ok=True)
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python", "version": "3.12"},
        "colab": {"name": STEM + ".ipynb", "provenance": []},
    })
    nb.write(notebook, folder / (STEM + ".ipynb"))
