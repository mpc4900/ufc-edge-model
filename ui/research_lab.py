"""Website views for factor research and exploratory paper sizing."""

import altair as alt
import pandas as pd
import streamlit as st

from ufc_research.context_study import BLEND, CONTEXT
from ufc_research.factor_study import REPORT_TITLE, REPORT_URL, run_factor_study
from ufc_research.features import FEATURE_INFO
from ufc_research.model_upgrade import HYBRID, STATS
from ufc_research.sizing import DEFAULT_WIN_FLOOR, EV_ANCHOR, SIZING_RULES, replay_sizing
from ui.context_research import get_context
from ui.model_upgrade import get_upgrade
from ui.shared import display_table, dollars, download_csv, page_heading, page_url, pct

KELLY_SOURCE = "https://doi.org/10.1002/j.1538-7305.1956.tb03809.x"
METHOD_COLORS = ["#61778d", "#12675a", "#a72b39"]


@st.cache_data(show_spinner=False, max_entries=3)
def factor_study(_run, run_id):
    return run_factor_study(_run)


@st.cache_data(show_spinner=False, max_entries=12)
def sized_replay(_predictions, _run, run_id, forecast, **settings):
    return replay_sizing(_predictions, _run["data"], _run["config"], **settings)


def factor_page(run):
    run_id = run["manifest"]["run_id"]
    page_heading("Factor research", "From the original UFC report to a regression trained on historical fights.")
    st.markdown(f"[See the latest model research]({page_url('factors', run=run_id)})")
    st.markdown(f"**Start with the research.** Nichols, Wang, and Chin examined reach, height, striking, "
                f"weight classes, and betting odds in UFC fights. [{REPORT_TITLE}]({REPORT_URL})")
    with st.container(border=True):
        st.markdown("**Build a pre-fight dataset.** Compare reach and height directly. For striking, use each fighter's "
                    "earlier UFC bouts so the model cannot see strikes from the fight it predicts. Test these inputs "
                    "by themselves and with historical form, including the opponent-adjusted Elo rating.")
        st.markdown("**Fit, calibrate, then test.** A logistic regression fits the weight on each fighter difference. "
                    "A later group of fights calibrates the probabilities. The next group chooses the feature set by "
                    "winner accuracy, with log loss as a tiebreaker. The final fights check whether that choice generalizes.")

    with st.spinner("Fitting and evaluating the historical regressions…"):
        results = factor_study(run, run_id)
    selected = results["selected"]
    scores = results["scores"]
    winner = scores.loc[scores["model"].eq(selected)].iloc[0]
    reference = scores.loc[scores["model"].eq("Reference logistic regression")].iloc[0]
    st.subheader("How many winners did it pick?")
    columns = st.columns(3)
    columns[0].metric("Selected on earlier fights", selected)
    columns[1].metric("Earlier selection accuracy", pct(winner["development_accuracy"]))
    columns[2].metric("Final-test accuracy", pct(winner["accuracy"]))
    direction = "fewer" if winner["correct"] < reference["correct"] else "more"
    difference = abs(int(winner["correct"] - reference["correct"]))
    comparison = f"{difference} {direction} than the reference regression" if difference else "the same as the reference regression"
    st.write(f"The selected model picked **{winner['correct']} of {winner['fights']}** winners on the final test, "
             f"{comparison}. The table shows what happened when reach was removed and how the market scored.")
    score_view = scores[["model", "development_accuracy", "accuracy", "correct", "brier", "log_loss"]].copy()
    score_view = score_view.rename(columns={"model": "Inputs", "development_accuracy": "Earlier accuracy",
        "accuracy": "Final accuracy", "correct": "Final winners", "brier": "Final Brier", "log_loss": "Final log loss"})
    display_table(score_view, column_config={
        "Earlier accuracy": st.column_config.NumberColumn(format="percent"),
        "Final accuracy": st.column_config.NumberColumn(format="percent"),
        "Final Brier": st.column_config.NumberColumn(format="%.4f"),
        "Final log loss": st.column_config.NumberColumn(format="%.4f"),
    })
    st.caption(f"Feature selection used {results['development_fights']} earlier bouts. The final comparison uses "
               f"the same {winner['fights']} fights for each row. Lower Brier and log loss are better.")
    with st.expander("Training dates and sample sizes"):
        display_table(results["samples"].rename(columns={"stage": "Stage", "from": "From", "through": "Through", "fights": "Fights"}))
    st.markdown(f"[Try these forecasts in Bet sizing]({page_url('results', view='sizing', forecast='factors', run=run_id)})")

    st.subheader("The fitted weights")
    chosen = st.selectbox("Show factors for", list(results["coefficients"]),
                          index=list(results["coefficients"]).index(selected))
    terms = results["coefficients"][chosen].copy()
    terms["Factor"] = terms["feature"].map(lambda term: FEATURE_INFO[term.removesuffix("_diff")][0])
    chart = alt.Chart(terms.head(8)).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("Factor:N", sort=terms["Factor"].tolist(), title=None,
                axis=alt.Axis(labelLimit=190, labelOverlap=False)),
        x=alt.X("log_odds_per_std:Q", title="Change in log-odds per standard deviation"),
        color=alt.condition(alt.datum.log_odds_per_std >= 0, alt.value("#12675a"), alt.value("#a72b39")),
        tooltip=[alt.Tooltip("Factor:N"), alt.Tooltip("log_odds_per_std:Q", title="Weight", format=".3f")],
    ).properties(height=250)
    st.altair_chart(chart, width="stretch", height=325)
    st.caption("Positive weights move the forecast toward Fighter A as A's advantage grows. "
               "Negative weights move it toward Fighter B. The chart shows the largest weights in this regression.")
    with st.expander("Inspect a held-out prediction and download the data"):
        fights = results["comparison"].copy()
        names = dict(zip(fights["bout_id"], fights["fight_date"] + " · " + fights["fighter_a"] + " vs " + fights["fighter_b"]))
        ids = list(names)
        bout_id = st.selectbox("Held-out fight", ids, index=ids.index("30dbf1eceb2e1f8d") if "30dbf1eceb2e1f8d" in ids else 0,
                               format_func=names.get)
        fight = fights[fights["bout_id"].eq(bout_id)].iloc[0]
        actual = fight["fighter_a"] if fight["y"] == 1 else fight["fighter_b"]
        st.markdown(f"**{fight['fighter_a']}** had a {pct(fight[chosen])} model win chance and "
                    f"a {pct(fight['market_probability_a'])} market estimate. **Winner · {actual}**")
        download_csv("Download test predictions", results["comparison"], f"{run_id}-factor-study-forecasts.csv")
        download_csv("Download fitted weights", terms, f"{run_id}-factor-study-weights.csv")


def sizing_method_note():
    st.markdown("**1. Estimate the edge.** Subtract the market entry price and assumed costs from the model's win chance. "
                "The result is expected profit per $1 contract.")
    st.markdown("**2. Check the win chance.** The highest-EV side must meet both the EV threshold and the win-chance floor. "
                "A fighter with a 10% win chance at a 2¢ price and 2¢ cost has 6¢ of expected profit per share. "
                "The 15% floor still skips that position because the model gives it a 90% chance of losing.")
    st.markdown("**3. Choose the stake.** Flat sizing uses one stake. EV-weighted sizing increases the stake with the "
                "edge. Fractional Kelly also accounts for the potential payoff at the entry price.")
    st.markdown("**4. Limit exposure.** Each rule uses the same qualifying positions and the same caps per fight and card. "
                "Each card has a fresh, fixed risk budget.")
    with st.expander("Show the sizing formulas"):
        st.code("all-in price = entry price + assumed cost\n"
                "EV per share = model win chance − all-in price\n"
                "EV stake = flat stake × (EV per share ÷ $0.10)\n"
                "Kelly stake = paper capital × fraction × EV per share ÷ (1 − all-in price)")
        st.caption(f"At {dollars(EV_ANCHOR)} expected value per share, the EV-weighted rule proposes the flat stake "
                   "before caps. If all requests on one card exceed its limit, each stake is scaled down in the same proportion.")
        st.markdown(f"[Original Kelly paper]({KELLY_SOURCE})")


def render_sizing(run):
    run_id = run["manifest"]["run_id"]
    config = run["config"]
    protocol = run["metrics"]["protocol"]
    st.subheader("Bet sizing")
    st.markdown("Replay the same paper picks with three stake rules. Compare dollars won or lost, "
                "return on settled cash, and the worst drop from a previous profit peak.")
    options = {"reference": "Reference forecast", "factors": "Factor-study regression",
               "upgrade": STATS, "market-blend": HYBRID, "context": CONTEXT, "context-blend": BLEND}
    default = st.query_params.get("forecast", "reference")
    default = list(options).index(default) if default in options else 0
    source, probability = st.columns(2)
    forecast = source.selectbox("Forecast source", list(options.values()), index=default)
    win_floor = probability.number_input("Minimum model win chance (%)", min_value=0.0, max_value=100.0,
                                         value=DEFAULT_WIN_FLOOR * 100, step=1.0)
    st.caption("Skip a paper bet below this win chance, even when its expected value qualifies. Set it to 0 to turn it off.")
    with st.expander("Sizing settings"):
        a, b, c = st.columns(3)
        capital = a.number_input("Paper capital", 1000.0, 1000000.0, 10000.0, step=1000.0)
        flat = b.number_input("Flat stake", 1.0, 10000.0, float(config["cash_budget"]), step=25.0)
        fraction = c.slider("Fraction of Kelly", .05, 1.0, .25, step=.05, format="%.2f")
        a, b, c = st.columns(3)
        fight_cap = a.number_input("Per fight cap (%)", .1, 100.0, 2.0, step=.5)
        card_cap = b.number_input("Per card cap (%)", float(fight_cap), 100.0,
                                  max(20.0, float(fight_cap)), step=1.0)
        threshold = c.number_input("Minimum EV per share ($)", 0.0, 1.0, float(protocol["threshold"]), step=.01)
        fee = st.number_input("Assumed cost per share ($)", 0.0, .50, float(config["cost_per_share"]), step=.01)
    forecast_version = forecast
    if forecast == options["reference"]:
        predictions = run["predictions"].loc[run["predictions"]["model_type"].eq(protocol["primary_model"])]
    elif forecast == options["factors"]:
        factor = factor_study(run, run_id)
        predictions = factor["forecasts"]
        st.caption(f"Using {factor['selected']}, selected on earlier fights in Factor research.")
    else:
        try:
            study = get_context(run) if forecast in (CONTEXT, BLEND) else get_upgrade(run)
        except (OSError, ValueError) as error:
            st.info(f"This forecast is unavailable for the selected run. {error}")
            return
        predictions = study["forecasts"][forecast]
        forecast_version = predictions["model_id"].iloc[0]
        st.caption(f"Using {forecast_version}, fitted and checked in Model research.")
    settings = dict(capital=capital, flat_stake=flat, fraction=fraction, fight_limit=fight_cap / 100,
                    card_limit=card_cap / 100, threshold=threshold, entry_cost=fee)
    summary, ledger, line = sized_replay(predictions, run, run_id, forecast_version, **settings,
                                        minimum_win_probability=win_floor / 100)
    eligible = ledger.loc[ledger["sizing_rule"].eq("Flat stake")]
    skipped = int(eligible["probability_floor_blocked"].sum())
    if win_floor:
        st.markdown(f"**{skipped:,} EV-qualified picks skipped** by the {win_floor:g}% win-chance floor.")
    else:
        st.markdown("**Win-chance floor is off.**")
    st.caption(f"{dollars(flat)} flat stake · {fraction:.2f}× Kelly · {fight_cap:g}% per-fight cap · "
               f"{card_cap:g}% per-card cap · {dollars(fee)}/share assumed cost. The reference headline above uses the saved run.")
    labels = {"sizing_rule": "Sizing rule", "settled": "Settled", "initial_cash_outlay": "Settled stake",
              "net_profit": "Net P&L", "estimate": "Net ROI", "max_cash_drawdown": "Worst cash drawdown"}
    table = summary[list(labels)].rename(columns=labels)
    no_floor = summary
    if skipped:
        no_floor, _, _ = sized_replay(predictions, run, run_id, forecast_version, **settings, minimum_win_probability=0.0)
    table["P&L change vs. no floor"] = table["Net P&L"] - table["Sizing rule"].map(
        no_floor.set_index("sizing_rule")["net_profit"]
    )
    st.caption("The P&L comparison keeps the forecast, costs and stake settings fixed.")
    display_table(table, column_config={
        "Net ROI": st.column_config.NumberColumn(format="percent"),
        **{field: st.column_config.NumberColumn(format="dollar")
           for field in ("Settled stake", "Net P&L", "Worst cash drawdown", "P&L change vs. no floor")},
    })
    active = summary[summary["settled"].gt(0)]
    if len(active):
        front = active.loc[active["net_profit"].idxmax()]
        flat_profit = summary.loc[summary["sizing_rule"].eq("Flat stake"), "net_profit"].iloc[0]
        gain = front["net_profit"] - flat_profit
        if gain > .005 and summary.iloc[0]["settled"] > 0:
            st.write(f"**{front['sizing_rule']}** finished {dollars(gain)} ahead of the flat stake in this replay. "
                     f"It ended at {dollars(front['net_profit'])} net on {dollars(front['initial_cash_outlay'])} in settled stakes.")
        chart = alt.Chart(line).mark_line(strokeWidth=2.5).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("cumulative_pnl:Q", title="Cumulative net P&L", axis=alt.Axis(format="$,.0f")),
            color=alt.Color("rule:N", title=None, scale=alt.Scale(domain=list(SIZING_RULES), range=METHOD_COLORS),
                            legend=alt.Legend(orient="top")),
            tooltip=[alt.Tooltip("rule:N", title="Sizing"), alt.Tooltip("date:T", title="Fight date"),
                     alt.Tooltip("cumulative_pnl:Q", title="Net P&L", format="$,.2f")],
        ).properties(height=280)
        st.altair_chart(chart, width="stretch")
    else:
        st.info("No positions settled under these settings.")
    st.caption("These are exploratory replays of indicative prices. The charts sum settled cash outcomes across cards "
               "without compounding the paper capital. Each rule can commit a different amount.")
    download_csv("Download sizing comparison", table, f"{run_id}-sizing-comparison.csv")
    with st.expander("Inspect stakes by fight"):
        chosen = st.selectbox("Sizing rule to inspect", list(SIZING_RULES))
        chosen_rows = ledger.loc[ledger["sizing_rule"].eq(chosen)]
        show_skipped = st.checkbox("Show picks skipped by the win-chance floor")
        row_filter = chosen_rows["probability_floor_blocked"] if show_skipped else chosen_rows["decision"].eq("POSITION")
        settlement = chosen_rows.loc[row_filter].copy()
        settlement["Fight"] = settlement["fighter_a"] + " vs " + settlement["fighter_b"]
        columns = {"fight_date": "Fight date", "Fight": "Fight", "selected_fighter": "Paper side",
                   "selected_probability": "Model win chance", "entry_price": "Price/share",
                   "edge_after_cost": "EV/share", "budget": "Stake", "net_profit": "Net P&L"}
        if show_skipped and settlement.empty:
            st.info("The current win-chance floor skipped no picks.")
        display_table(settlement[list(columns)].rename(columns=columns), height=345, column_config={
            "Model win chance": st.column_config.NumberColumn(format="percent"),
            **{field: st.column_config.NumberColumn(format="dollar")
               for field in ("Price/share", "EV/share", "Stake", "Net P&L")},
        })
        download_csv("Download stakes and settlements", ledger, f"{run_id}-sizing-ledger.csv")
