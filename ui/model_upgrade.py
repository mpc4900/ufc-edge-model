"""Results, sources and fight-level calculations for the tuned regression."""

import json

import altair as alt
import pandas as pd
import streamlit as st
from scipy.special import expit

from ufc_research.extended_features import CAREER, MATCHUP, OPPOSITION
from ufc_research.factor_study import REPORT_TITLE, REPORT_URL
from ufc_research.features import FEATURE_INFO
from ufc_research.model_upgrade import (FEATURE_GROUPS, MARKET, ORIGINAL_INPUTS, REFERENCE_MODEL, STATS,
                                       run_model_upgrade, upgrade_identity)
from ui.diagnostics import calibration_diagnostic
from ui.shared import display_table, dollars, download_csv, page_heading, page_url, pct

FACTOR_LABELS = {f"{name}_diff": label for name, (label, _) in FEATURE_INFO.items()} | OPPOSITION | CAREER | MATCHUP
JAMES = "https://pubmed.ncbi.nlm.nih.gov/27569006/"
HOLMES = "https://www.sciencedirect.com/science/article/pii/S0169207022000073"
KIRK = "https://doi.org/10.1080/02701367.2023.2252473"
MILLER = "https://ideas.repec.org/a/spr/jecfin/v50y2026i1d10.1007_s12197-026-09757-x.html"


@st.cache_data(show_spinner="Fitting and evaluating the chronological regressions…", max_entries=3)
def cached_upgrade(_run, experiment_id):
    return run_model_upgrade(_run)


def get_upgrade(run):
    return cached_upgrade(run, upgrade_identity(run)["experiment_id"])


def upgrade_page(run):
    page_heading("Model research", "See what goes into each prediction and how it scores against Polymarket.")
    try:
        result = get_upgrade(run)
    except ValueError as error:
        st.info(f"This historical run could not support the additional model. {error}")
        return
    common = result["test"].loc[result["test"]["common_test"]]
    final = result["scores"].loc[result["scores"]["sample"].eq("All dates")].set_index("model")
    factor_overview(result, run["manifest"]["run_id"])
    for col, name in zip(st.columns(3), (STATS, REFERENCE_MODEL, MARKET)):
        row = final.loc[name]
        col.metric(name, pct(row["accuracy"], 2), f"{row['correct']} of {row['fights']} winners", delta_color="off")
    st.caption(f"Same {len(common):,} fights across {common['event_id'].nunique()} cards · "
               f"{common['fight_date'].min()} through {common['fight_date'].max()}")
    results, factors, fight = st.tabs(["Backtest results", "Factors and sources", "Inspect a fight"])
    with results:
        score_panel(result, run)
    with factors:
        tested_factors(result)
    with fight:
        inspect_fight(result, common)
    with st.expander("Reproduce this experiment"):
        model_id = result["identity"]["experiment_id"]
        st.caption(f"{model_id} · {result['identity']['reference_run']} · {result['identity']['snapshot']}")
        st.code("python -m ufc_research.model_upgrade", language="bash")
        download_csv("Download test predictions and inputs", result["test"].merge(result["inputs"], on="bout_id"),
                     f"{model_id}-predictions.csv")
        download_csv("Download validation search", result["search"], f"{model_id}-validation.csv")
        if not result["market_search"].empty:
            download_csv("Download market blend search", result["market_search"], f"{model_id}-market-validation.csv")
        st.download_button("Download experiment manifest", json.dumps(result["identity"], indent=2),
                           f"{model_id}.json", "application/json", on_click="ignore")


def factor_overview(result, run_id):
    selected = result["selected"]["group"]
    terms = FEATURE_GROUPS[selected]
    st.subheader("What goes into the prediction")
    st.caption(f"{len(terms)} inputs selected using earlier fights · {selected}")
    career, performance, opposition = st.columns(3, border=True)
    career.markdown("**Age and UFC history**")
    career.write("Age, layoff length, experience, win rate, recent results, height and reach.")
    performance.markdown("**Striking and grappling**")
    performance.write("Earlier-bout striking volume and defense, takedowns, submissions and control time.")
    opposition.markdown("**Opponent quality**")
    opposition.write("Elo rates fighters against their competition. Added opponent factors compare recent opposition "
                     "and measure whether results exceeded what Elo expected.")
    with st.expander("View the exact inputs used by this model"):
        weights = result["coefficients"][selected]
        factors = weights["factor"].map(FACTOR_LABELS)
        display_table(pd.DataFrame({"Input": factors, "Fitted weight": weights["log_odds_per_std"]}))
    st.markdown(f"[Original research report and first regression]({page_url('factors', run=run_id, study='original')})")


def score_panel(result, run):
    sample = st.selectbox("Test period", list(result["scores"]["sample"].unique()))
    scores = result["scores"].loc[result["scores"]["sample"].eq(sample)]
    display_table(scores.drop(columns="sample").rename(columns={
        "model": "Forecast", "fights": "Fights", "correct": "Correct picks", "accuracy": "Accuracy",
        "brier": "Brier score", "log_loss": "Log loss",
    }), column_config={
        "Accuracy": st.column_config.NumberColumn(format="percent"),
        "Brier score": st.column_config.NumberColumn(format="%.4f"),
        "Log loss": st.column_config.NumberColumn(format="%.4f"),
    })
    st.caption("Accuracy counts winners. Brier score and log loss also grade the win probabilities, with lower scores better.")
    paired = result["paired_losses"].iloc[0]
    st.write(f"**Selected inputs · {result['selected']['group']}**  \n"
             f"Full-sample accuracy changed by {100 * paired['accuracy_change']:+.2f} percentage points versus the "
             f"reference (95% interval {100 * paired['accuracy_ci_low']:+.2f} to {100 * paired['accuracy_ci_high']:+.2f}). "
             "The interval resamples whole fight cards.")
    baseline = result["group_scores"].set_index("group").loc[ORIGINAL_INPUTS]
    st.caption(f"The tuned regression using the original inputs alone picked {baseline['correct']:,.0f} of "
               f"{baseline['fights']:,.0f} winners on the full test. This gives a baseline for how much accuracy comes "
               "from retuning the original inputs.")
    slope, weight = result["hybrid_settings"]
    st.write(f"The market blend selected **{weight:.0%} fighter stats** in log-odds space and a calibration multiplier "
             f"of {slope:g}, using {result['quoted_development']} earlier fights with usable prices.")
    with st.expander("See paired differences and uncertainty"):
        display_table(result["paired_losses"].rename(columns={
            "model": "Forecast", "benchmark": "Benchmark", "log_loss_change": "Change in log loss",
            "ci_low": "95% lower", "ci_high": "95% upper", "accuracy_change": "Change in accuracy",
            "accuracy_ci_low": "Accuracy lower", "accuracy_ci_high": "Accuracy upper",
        }))
        st.caption("A log-loss change below zero favors the first forecast.")
    with st.expander("Compare confidence with actual win rates"):
        show_calibration(result["test"], sample)
    st.subheader("Paper returns under the same rule")
    returns = result["returns"][["model", "settled", "initial_cash_outlay", "net_profit", "estimate"]].rename(columns={
        "model": "Forecast", "settled": "Settled positions", "initial_cash_outlay": "Cash committed",
        "net_profit": "Net P&L", "estimate": "Net ROI",
    })
    display_table(returns, column_config={
        "Cash committed": st.column_config.NumberColumn(format="dollar"),
        "Net P&L": st.column_config.NumberColumn(format="dollar"),
        "Net ROI": st.column_config.NumberColumn(format="percent"),
    })
    threshold = run["metrics"]["protocol"]["threshold"]
    cost = run["config"]["cost_per_share"]
    budget = run["config"]["cash_budget"]
    st.caption(f"{dollars(budget)} per position · {dollars(threshold)}/share minimum net EV · "
               f"{dollars(cost)}/share assumed cost · 0% win-chance floor. The replay includes all saved market-linked opportunities.")
    st.markdown(f"[Try the tuned regression in Bet sizing]({page_url('results', run=run['manifest']['run_id'], view='sizing', forecast='upgrade')})")


def show_calibration(test, sample, forecasts_to_plot=(STATS, REFERENCE_MODEL, MARKET)):
    if sample != "All dates":
        test = test.loc[test["fight_date"].str.startswith(sample)]
    series = []
    for model in forecasts_to_plot:
        forecasts = test.assign(model_type=model, probability_a=test[model], raw_probability_a=test[model])
        bands, _ = calibration_diagnostic(forecasts, model)
        series.append(bands.assign(forecast=model))
    points = alt.Chart(pd.concat(series, ignore_index=True)).mark_line(point=True).encode(
        x=alt.X("predicted:Q", title="Average predicted win chance", scale=alt.Scale(domain=[.5, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("actual:Q", title="How often the pick won", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("forecast:N", title=None),
        tooltip=["forecast:N", "fights:Q", "wins:Q", alt.Tooltip("predicted:Q", format=".1%"),
                 alt.Tooltip("actual:Q", format=".1%")],
    )
    perfect = alt.Chart(pd.DataFrame({"predicted": [.5, 1], "actual": [.5, 1]})).mark_line(
        color="#748294", strokeDash=[5, 5]
    ).encode(x="predicted:Q", y="actual:Q")
    st.altair_chart((perfect + points).properties(height=280), width="stretch")
    st.caption("The dashed line marks a calibrated forecast. Hover over a point to see how many fights are in that band.")


def tested_factors(result):
    st.markdown(f"- **Opponent quality and change in form.** Compare fast and standard Elo, the prior ratings of the last "
                f"five opponents, and results relative to Elo expectations. [Holmes, McHale & Żychaluk]({HOLMES})\n"
                f"- **Career timing.** Test a nonlinear age term, log layoff length, and log UFC experience. "
                f"[Kirk's study of age and measurements]({KIRK})\n"
                f"- **Recent performance and matchup.** Compare recent strike and control margins. Pair a fighter's "
                f"historical attacking rate with the other fighter's historical defense. [James et al.]({JAMES})\n"
                f"- **Original inputs and market benchmark.** Retain the original fighter history for comparison. "
                f"Use only earlier bouts for the new performance factors. [{REPORT_TITLE}]({REPORT_URL})")
    search = result["search"]
    chosen = result["selected"]["group"]
    grid = search.drop_duplicates("group").merge(result["group_scores"], on="group", suffixes=("_development", "_test"))
    grid["training_years"] = grid["training_years"].map(lambda years: f"{years} years" if years else "All earlier fights")
    display_table(grid[["group", "training_years", "regularization", "log_loss_development", "accuracy", "log_loss_test"]]
                  .rename(columns={"group": "Factor group", "training_years": "Training window", "regularization": "Ridge C",
                                   "log_loss_development": "Validation log loss", "accuracy": "Test accuracy",
                                   "log_loss_test": "Test log loss"}),
                  column_config={"Test accuracy": st.column_config.NumberColumn(format="percent")})
    fights, first, last = result["training"][chosen]
    st.write(f"**{len(search)} candidates** combined factor groups, training windows and ridge penalties. "
             f"The model with the lowest log loss on {result['development_fights']:,} earlier validation fights was refit "
             f"on {fights:,} fights from {first} through {last}. Each validation fold used only outcomes available "
             "before its first forecast cutoff.")
    st.caption("Both Elo ratings start at 1,500. Standard Elo updates at K=24 and fast Elo at K=48. "
               "Recent opponent strength and results above expectation shrink toward neutral when history is sparse.")
    st.write("Injuries, camps, short-notice replacements, travel and pre-UFC records could carry information that the "
             "archive misses. Adding measured predictors can improve a forecast. Causal omitted-variable bias remains "
             f"unresolved. [Miller and Nichols on age and travel in MMA odds]({MILLER})")
    st.caption("This is a retrospective study on the project's existing test dates. A future sample can test whether the gain repeats.")


def inspect_fight(result, common):
    fights = common.set_index("bout_id")
    names = fights["fight_date"] + " · " + fights["fighter_a"] + " vs " + fights["fighter_b"]
    bout_id = st.selectbox("Test fight", names.index, format_func=names.get)
    row = fights.loc[bout_id]
    actual = row["fighter_a"] if row["y"] == 1 else row["fighter_b"]
    st.write(f"**{row['fighter_a']} to win** · Tuned {pct(row[STATS], 2)} · "
             f"Reference {pct(row[REFERENCE_MODEL], 2)} · Market {pct(row[MARKET], 2)}")
    st.caption(f"Official winner · {actual}  |  Forecast cutoff · {row['cutoff_utc']}")
    weights = result["coefficients"][result["selected"]["group"]].copy()
    inputs = result["inputs"].set_index("bout_id").loc[bout_id]
    weights["input_difference"] = weights["factor"].map(inputs)
    weights["contribution"] = weights["input_difference"].fillna(0) / weights["scale"] * weights["log_odds_per_std"]
    weights["label"] = weights["factor"].map(FACTOR_LABELS)
    weights = weights.sort_values("contribution", key=lambda values: values.abs(), ascending=False)
    score = weights["contribution"].sum()
    st.code(f"Fighter A win chance = sigmoid(sum of contributions) = sigmoid({score:+.4f}) = {pct(expit(score), 2)}")
    st.caption("Each contribution multiplies the input difference, in training standard deviations, by the fitted weight. "
               "A missing difference contributes zero.")
    display_table(weights[["label", "input_difference", "log_odds_per_std", "contribution"]].rename(columns={
        "label": "Fighter factor", "input_difference": "A minus B", "log_odds_per_std": "Fitted weight",
        "contribution": "Log-odds contribution",
    }), height=340)
    download_csv("Download the calculation for this fight", weights, f"{row['experiment_id']}-{bout_id}-calculation.csv")
