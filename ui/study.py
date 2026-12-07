"""Historical results and readable model explanations."""

import altair as alt
import pandas as pd
import streamlit as st

from ufc_research.models import MODEL_LABELS
from ufc_research.runs import HYPOTHESIS, study_ledger
from ufc_research.finance import return_metrics
from ui.dashboard import event_choices
from ui.shared import display_table, dollars, download_csv, navigate, page_heading, pct, source_link

MODEL_NAMES = {"market": "Polymarket proxy", **MODEL_LABELS}
ECONOMICS = ("Fans may pay more than the evidence warrants to back an athlete they like. If those prices are "
             "systematically too high, a disciplined buyer might have an advantage on the other side. "
             "Informed traders and market makers can remove that discrepancy before the cutoff. "
             "The study observes prices and outcomes, so it does not identify the actual counterparties or measure fan preference.")


def conclusion(economic):
    roi = economic["estimate"]
    if roi is None:
        return "The selected rule produced no settled cash outlay, so the return estimate is undefined."
    estimate = f"The fixed-budget simulation earned {roi:+.2%} net for each dollar of settled entry cash."
    p = economic["one_sided_p"]
    if p is None:
        return estimate + " There were too few independent cards for the uncertainty calculation."
    if p < 0.05:
        return estimate + " The one-sided test supports positive hypothetical returns under the stated assumptions."
    return estimate + " The one-sided test found insufficient evidence of positive net returns under these assumptions."


def calibration_chart(frame):
    frame = frame.assign(model=frame["model_type"].map(MODEL_NAMES))
    points = alt.Chart(frame).mark_line(point=True).encode(
        x=alt.X("mean_probability:Q", title="Mean predicted win probability", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("observed_win_rate:Q", title="Observed share Fighter A won", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("model:N", title="Forecast"),
        tooltip=[alt.Tooltip("model:N", title="Forecast"),
                 alt.Tooltip("mean_probability:Q", format=".1%", title="Mean forecast"),
                 alt.Tooltip("observed_win_rate:Q", format=".1%", title="Actual win rate"),
                 alt.Tooltip("n:Q", title="Bouts in bin")],
    )
    identity = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color="#777777", strokeDash=[4, 4]).encode(
        x="x:Q", y="y:Q"
    )
    return (identity + points).properties(height=350)


def results_page(run):
    page_heading("Historical Results", "The locked chronological research result, with one observation per dated UFC bout.")
    metrics, config = run["metrics"], run["config"]
    economic, protocol, test = (metrics[key] for key in ("economic", "protocol", "test"))
    run_id = run["manifest"]["run_id"]
    st.markdown(HYPOTHESIS)
    st.caption(f"Common forecast comparison {test['first']} through {test['last']} · {test['common_cards']} UFC cards. "
               f"Train, calibration and model-selection bouts {metrics['split_counts']['train']:,}, "
               f"{metrics['split_counts']['calibration']:,} and {metrics['split_counts']['selection']:,}, respectively.")
    st.info(conclusion(economic))
    cols = st.columns(4)
    cols[0].metric("Common test bouts", f"{test['common_bouts']:,}")
    cols[1].metric("Paper positions selected", f"{economic['positions']:,}")
    cols[2].metric("Simulated net P&L", dollars(economic["net_profit"]))
    cols[3].metric("Simulated net ROI", pct(economic["estimate"], 2))
    forecast_tab, returns_tab, ledger_tab = st.tabs(["Forecast scores", "Paper returns", "Decision ledger"])
    with forecast_tab:
        st.subheader("Forecasts on the same fights")
        st.caption("Smaller Brier score and log loss are better. Positive Brier improvement favors the model over Polymarket.")
        table = run["scores"].assign(Forecast=run["scores"]["model_type"].map(MODEL_NAMES))
        cols = {"Forecast": "Forecast", "n": "Test bouts", "events": "Cards", "brier": "Brier score", "log_loss": "Log loss",
                "accuracy": "Accuracy", "brier_improvement": "Brier gain vs market", "improvement_low": "95% lower",
                "improvement_high": "95% upper"}
        display_table(table[list(cols)].rename(columns=cols), column_config={
            key: st.column_config.NumberColumn(format="%.4f") for key in
            ("Brier score", "Log loss", "Brier gain vs market", "95% lower", "95% upper")
        } | {"Accuracy": st.column_config.NumberColumn(format="percent")})
        download_csv("Download forecast scores", run["scores"], f"{run_id}-forecast-scores.csv")
        st.subheader("Calibration")
        st.markdown("Near the diagonal, bouts forecast at a given probability win about that often. Check bin counts before interpreting sparse points.")
        st.altair_chart(calibration_chart(run["calibration"]), width="stretch")
        with st.expander("Calibration bin counts"):
            display_table(run["calibration"])
            download_csv("Download calibration bins", run["calibration"], f"{run_id}-calibration.csv")
    with returns_tab:
        st.subheader("Fixed-budget hypothetical positions")
        st.markdown(f"{MODEL_NAMES[protocol['primary_model']]} required at least "
                    f"${protocol['threshold']:.2f}/share in expected value after "
                    f"${config['cost_per_share']:.2f}/share assumed entry friction. "
                    f"Each selected bout uses ${config['cash_budget']:.0f} including friction.")
        st.caption(f"{economic['eligible_paired']} opportunities had paired quotes and a forecast. "
                   f"{economic['positions']} positions selected, {economic['settled']} settled, "
                   f"{economic['unsupported_settlement']} with an unsupported settlement kept in the ledger.")
        st.markdown(f"**95% card-bootstrap interval {pct(economic['ci_low'], 2)} to {pct(economic['ci_high'], 2)}** · "
                    f"SE {pct(economic['se'], 2)} · one-sided p = "
                    + (f"{economic['one_sided_p']:.3f}" if economic['one_sided_p'] is not None else "—")
                    + f" · {economic['clusters']} resampled UFC cards.")
        st.caption(f"Gross cash P&L {dollars(economic['gross_profit'])}; assumed costs {dollars(economic['entry_fees'])}; "
                   f"settled initial cash outlay {dollars(economic['initial_cash_outlay'])}. "
                   "Prices are indicative observations with no historical depth or matched historical fee schedule.")
        settled = run["ledger"].loc[run["ledger"]["settlement_status"].eq("settled")]
        if len(settled):
            daily = settled.groupby("fight_date")["net_profit"].sum().cumsum().rename("Cumulative cash P&L").reset_index()
            daily["fight_date"] = pd.to_datetime(daily["fight_date"])
            st.altair_chart(alt.Chart(daily).mark_line(color="#a62227", strokeWidth=2.8).encode(
                x=alt.X("fight_date:T", title="UFC card date"),
                y=alt.Y("Cumulative cash P&L:Q", title="Cumulative cash P&L (USD)"),
                tooltip=["fight_date:T", alt.Tooltip("Cumulative cash P&L:Q", format="$,.2f")],
            ).properties(height=300), width="stretch")
            st.caption("The chart adds settled simulation dollars by card date. It uses a fixed budget per position.")
            st.write(f"The three largest gains contribute {pct(economic.get('top_3_share_of_gains'))} of positive cash P&L. "
                     f"The three largest losses contribute {pct(economic.get('bottom_3_share_of_losses'))} of losses.")
        st.subheader("Robustness")
        summary = run["robustness"][["scenario", "positions", "settled", "net_profit", "estimate"]]
        display_table(summary.rename(columns={"estimate": "ROI", "net_profit": "Net cash P&L"}),
                      column_config={"ROI": st.column_config.NumberColumn(format="percent")})
        download_csv("Download robustness table", run["robustness"], f"{run_id}-robustness.csv")
        st.caption("Fee scenarios recalculate both eligibility and shares. The strict rule requires both observations within "
                   f"{config['strict_quote_age_hours']} hours. All reference quotes are Data API v2.")
    with ledger_tab:
        ledger_view(run)


def reset_ledger_scenario():
    st.session_state.pop("ledger_scenario", None)
    st.session_state["ledger_form_epoch"] = st.session_state.get("ledger_form_epoch", 0) + 1


def ledger_view(run):
    metrics = run["metrics"]
    config = run["config"]
    locked = run["ledger"]
    primary = metrics["protocol"]["primary_model"]
    threshold = metrics["protocol"]["threshold"]
    run_id = run["manifest"]["run_id"]
    st.subheader("Prediction and decision records")
    st.caption("Display filters change the rows and download below. The published figures above use the locked reference.")
    form_epoch = st.session_state.get("ledger_form_epoch", 0)
    with st.form(f"scenario_{form_epoch}"):
        a, b, c = st.columns(3)
        model = a.selectbox("Scenario model", list(MODEL_LABELS), index=list(MODEL_LABELS).index(primary),
                            format_func=MODEL_NAMES.get)
        cost = b.number_input("Scenario friction per share", min_value=0.0, max_value=0.50,
                              value=config["cost_per_share"], step=0.01)
        ev = c.number_input("Scenario net EV threshold", min_value=0.0, max_value=0.50, value=threshold, step=0.01)
        apply = st.form_submit_button("Apply exploratory scenario")
    st.button("Reset to reference settings", on_click=reset_ledger_scenario)
    if apply:
        st.session_state["ledger_scenario"] = (run_id, model, cost, ev)
    scenario_key = st.session_state.get("ledger_scenario")
    if scenario_key and scenario_key[0] == run_id:
        _, selected, friction, margin = scenario_key
        work = study_ledger(run["predictions"], run["data"], selected, "test", margin, friction, config["cash_budget"])
        st.info(f"Exploratory scenario · {MODEL_NAMES[selected]} · ${friction:.2f}/share friction · "
                f"${margin:.2f}/share threshold · {len(work)} market-linked opportunities.")
    else:
        work = locked
        st.caption("Showing locked reference decisions.")
    meta = run["data"][["bout_id", "weight_class", "event", "cutoff_utc", "market_probability_a",
                        "quote_raw_id_a", "quote_raw_id_b", "observed_a", "observed_b", "winner"]]
    work = work.merge(meta, on="bout_id", validate="one_to_one")
    fields = st.columns(3)
    text = fields[0].text_input("Search fighter or card")
    event_list = ["All cards"] + sorted(work["event"].dropna().unique())
    event = fields[1].selectbox("Card filter", event_list)
    view = fields[2].selectbox("Decision filter", ["All opportunities", "Positions only", "Passes only"])
    extra_filters = st.columns(2)
    years = sorted(work["fight_date"].str[:4].unique())
    year = extra_filters[0].selectbox("Year filter", ["All years"] + years)
    weight = extra_filters[1].selectbox("Division filter", ["All divisions"] + sorted(work["weight_class"].dropna().unique()))
    if text:
        fields_text = work["fighter_a"] + " " + work["fighter_b"] + " " + work["event"]
        work = work[fields_text.str.contains(text, case=False, regex=False)]
    if event != "All cards":
        work = work[work["event"].eq(event)]
    if view != "All opportunities":
        work = work[work["decision"].eq("POSITION" if view == "Positions only" else "PASS")]
    if year != "All years":
        work = work[work["fight_date"].str.startswith(year)]
    if weight != "All divisions":
        work = work[work["weight_class"].eq(weight)]
    summary = return_metrics(work, config, inference=False)
    st.markdown(f"**{len(work)} displayed rows** · {summary['positions']} positions · "
                f"{summary['settled']} settled · {dollars(summary['net_profit'])} net P&L · {pct(summary['estimate'], 2)} ROI.")
    if work.empty:
        st.info("No matching rows. Clear the search and return the filters to their All settings.")
    table_cols = ["fight_date", "event", "fighter_a", "fighter_b", "cutoff_utc", "probability_a", "price_a", "price_b",
                  "decision", "selected_fighter", "entry_fees", "winner", "settlement_status", "gross_profit", "net_profit"]
    display_table(work.sort_values(["fight_date", "bout_id"], ascending=False)[table_cols], height=420)
    download_csv("Download displayed decision records", work, f"{run_id}-displayed-ledger.csv")
    if work.empty:
        return
    openable = work[work["event_id"].isin(event_choices(run))]
    names = dict(zip(openable["bout_id"], openable["fight_date"] + " · " + openable["fighter_a"] + " vs " + openable["fighter_b"]))
    if names:
        bout = st.selectbox("Open a ledger fight", list(names), format_func=names.get)
        if st.button("Inspect ledger fight"):
            selected = openable.loc[openable["bout_id"].eq(bout)].iloc[0]
            navigate("fight", event=selected["event_id"], bout=bout, model=primary, mode="historical")


def about_page(run):
    page_heading("How It Works", "From public bout records to a test of prices and hypothetical cash returns.")
    st.markdown(HYPOTHESIS)
    st.write(ECONOMICS)
    st.write(conclusion(run["metrics"]["economic"]))
    st.subheader("Follow the numbers")
    st.markdown("""
1. **Find the contract.** Match both named outcomes and the advertised date to one UFCStats bout and card.
2. **Set the information cutoff.** Use midnight UTC the day before the card. An earlier bout enters the inputs only after its conservative result-availability time.
3. **Calculate fighter differences.** Pool earlier strike and takedown counts, divide by time or attempts, and include experience, recent results, rating and age-at-date. Separately record missing measurements.
4. **Estimate and calibrate.** Fit on earlier dates. Later development cards turn raw scores into calibrated probabilities and select the primary model. Entire cards move together through the splits.
5. **Compare and settle.** Normalize paired token prices for forecast comparison. Use each chosen token's actual indicative price for the hypothetical purchase. Subtract assumed friction, then aggregate cash P&L over settled positions.
6. **Quantify uncertainty.** Resample UFC cards. Each draw recomputes net cash P&L divided by initial cash including assumed costs.
    """)
    st.subheader("Read the implementation")
    modules = [
        ("Collect public source records", "sources", "collect_inventory · collect_histories"),
        ("Verify identities and price timing", "data", "match_markets · eligible_point"),
        ("Reconstruct earlier-bout inputs", "features", "build_features · earlier_bouts"),
        ("Fit, calibrate and predict", "models", "fit_models · predict · explain_prediction"),
        ("Select, account and evaluate", "finance", "select_positions · cash_math · cluster_ratio"),
        ("Read and finalize immutable runs", "runs", "run_research · verify_artifacts"),
        ("Download the calculation evidence", "exports", "fight_evidence · reproduction_bundle"),
        ("Refresh UFC schedules and CLOB books", "live", "upcoming_cards · refresh_prices"),
    ]
    for label, module, functions in modules:
        st.markdown(f"**{label}** · `{functions}` · [source]({source_link(run, f'ufc_research/{module}.py')})")
    with st.expander("Glossary"):
        st.markdown("""
- **Percentage point** — a probability of 55% is five points above 50%.
- **Brier score** — mean squared distance between a win probability and the 0/1 outcome.
- **Log loss** — average negative log probability given to what happened.
- **Calibration** — how often outcomes happen at a stated predicted probability.
- **Out-of-sample** — model evaluation on fights outside fitting, calibration and model selection.
- **Quote age** — time between the observation or bucket start and the comparison cutoff.
- **Spread** — best ask minus best bid. **Slippage** is the difference between expected and attainable prices for a size.
- **ROI** — net cash P&L divided by entry cash including entry cost.
- **Standard error** — variability of the estimated effect across repeated samples, estimated here by resampling cards.
- **Confidence interval** — sampled range from a procedure designed to capture the unknown effect with specified coverage.
- **P-value** — under a stated null model, how unusual the observed statistic or a more extreme one would be.
        """)
    st.caption("Predicting many winners can lose money if their prices are expensive. These simulated prices, historical "
               "cost assumptions, and selected market coverage limit inference. Failure to reject nonpositive returns under this rule offers limited evidence about broader market efficiency.")
