"""Historical results and readable model explanations."""

from datetime import timedelta
from math import floor

import altair as alt
import pandas as pd
import streamlit as st

from ufc_research.finance import market_resolutions, return_metrics, settle_positions
from ufc_research.models import MODEL_LABELS
from ufc_research.runs import HYPOTHESIS
from ufc_research.sizing import DEFAULT_WIN_FLOOR, EXPERIENCE_RULE, select_replay_positions
from ufc_research.sources import ROOT
from ui.dashboard import event_choices
from ui.diagnostics import calibration_diagnostic, earlier_backtest, logistic_coefficients
from ui.scoreboard import UFC_334
from ui.research_lab import reference_sizing, render_sizing, sizing_method_note
from ui.shared import display_table, dollars, download_csv, navigate, page_heading, page_url, pct, pp, source_link

MODEL_NAMES = {"market": "Polymarket", **MODEL_LABELS}
EQUITY = "#a72b39"
BLUE = "#255d97"
FULL_PERIOD = "Full backtest"


def calibration_chart(frame):
    frame = frame.assign(range_label=frame["band"].astype(str) + " · " + frame["fights"].astype(str))
    smallest = min(frame["actual"].min(), frame["predicted"].min(), .45)
    axis = alt.Axis(format="%", tickCount=7, labelFontSize=12)
    scale = alt.Scale(domain=[floor(10 * smallest) / 10, 1])
    y = alt.Y("range_label:N", title="Forecast range · fights", sort=frame["range_label"].tolist(),
              axis=alt.Axis(labelOverlap=False, labelLimit=170, labelFontSize=12))
    base = alt.Chart(frame).encode(y=y)
    gap = base.mark_rule(color="#aebed3", strokeWidth=3).encode(
        x=alt.X("predicted:Q", title="Win probability or actual win rate", axis=axis, scale=scale),
        x2="actual:Q",
    )
    dots = base.transform_fold(["predicted", "actual"], as_=["kind", "value"]).mark_point(
        filled=True, size=128, stroke="white", strokeWidth=1.4
    ).encode(
        x=alt.X("value:Q", title="Win probability or actual win rate", axis=axis, scale=scale),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["predicted", "actual"], range=[BLUE, "#087052"]),
                        legend=alt.Legend(orient="top", labelExpr="datum.label === 'predicted' ? 'Average forecast' : 'Actual win rate'")),
        shape=alt.Shape("kind:N", legend=None,
                        scale=alt.Scale(domain=["predicted", "actual"], range=["circle", "diamond"])),
        tooltip=[alt.Tooltip("band:N", title="Forecast range"), alt.Tooltip("predicted:Q", title="Average forecast", format=".1%"),
                 alt.Tooltip("actual:Q", title="Actual win rate", format=".1%"), alt.Tooltip("fights:Q", title="Fights")],
    )
    return (gap + dots).properties(height=244).configure_view(stroke=None)


def results_page(run, models):
    page_heading("Backtest", "Paper results from the original UFC model.")
    panels = {"returns": "Paper returns", "sizing": "Bet sizing", "accuracy": "Accuracy & calibration",
              "regression": "Logistic regression", "ledger": "Decision ledger"}
    default = panels.get(st.query_params.get("view"), panels["returns"])
    returns, sizing, accuracy, regression, ledger = st.tabs(list(panels.values()), default=default)
    with returns:
        returns_view(run)
    with sizing:
        render_sizing(run)
    with accuracy:
        accuracy_view(run)
    with regression:
        regression_view(run, models["historical"]["logistic"])
    with ledger:
        ledger_view(run)


def signed_dollars(profit):
    return ("+" if pd.notna(profit) and profit > 0 else "") + dollars(profit)


def paper_curve(ledger):
    """Accumulate settled dollars across all quoted dates for each forecast."""
    settled_profit = ledger["net_profit"].where(ledger["settlement_status"].eq("settled"), 0)
    daily = ledger.assign(settled_profit=settled_profit).groupby(["fight_date", "sizing_rule"])["settled_profit"].sum()
    if daily.empty:
        return
    path = daily.unstack(fill_value=0).sort_index().cumsum()
    path.index = pd.to_datetime(path.index)
    first = path.index[0].to_pydatetime() - timedelta(days=1)
    start = pd.DataFrame(0.0, index=pd.DatetimeIndex([first], name="fight_date"), columns=path.columns)
    plot = pd.concat([start, path]).reset_index().melt(id_vars="fight_date", var_name="Strategy",
                                                     value_name="Cumulative P&L")
    palette = {EXPERIENCE_RULE: "#0c7161", "Flat stake": "#748397"}
    comparison = alt.Chart(plot).mark_line(strokeWidth=3).encode(
        x=alt.X("fight_date:T", title=None, axis=alt.Axis(format="%b %Y")),
        y=alt.Y("Cumulative P&L:Q", title="Cumulative paper P&L", axis=alt.Axis(format="$,.0f")),
        color=alt.Color("Strategy:N", title=None, scale=alt.Scale(domain=list(palette), range=list(palette.values())),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("Strategy:N"), alt.Tooltip("fight_date:T", title="Date"),
                 alt.Tooltip("Cumulative P&L:Q", format="$,.2f")],
    )
    zero = alt.Chart(pd.DataFrame({"value": [0]})).mark_rule(color="#8192a8").encode(y=alt.Y("value:Q", title=None))
    st.altair_chart((zero + comparison).properties(height=280).configure_view(stroke=None), width="stretch")


def returns_view(run):
    run_id = run["manifest"]["run_id"]
    config = run["config"]
    threshold = run["metrics"]["protocol"]["threshold"]
    budget, cost = config["cash_budget"], config["cost_per_share"]
    _, ledger, _ = reference_sizing(
        run, run_id, flat_stake=budget, threshold=threshold, entry_cost=cost, rules=("Flat stake", EXPERIENCE_RULE)
    )
    weighted = ledger.loc[ledger["sizing_rule"].eq(EXPERIENCE_RULE)]
    if weighted.empty:
        st.info("This run has no paper positions to compare.")
        return
    years = weighted.groupby(weighted["fight_date"].str[:4])
    periods = {FULL_PERIOD: weighted, **dict(iter(years))}
    st.subheader("Net paper P&L")
    st.caption("Experience-weighted stakes after assumed costs.")
    with st.container(key="paper-periods"):
        for column, (label, sample) in zip(st.columns(len(periods)), periods.items()):
            result = return_metrics(sample, config, inference=False)
            last = pd.Timestamp(sample["fight_date"].max())
            heading = label if label == FULL_PERIOD else f"{label} through {last.strftime('%b')} {last.day}"
            with column:
                st.metric(heading, signed_dollars(result["net_profit"]))
                st.caption(f"{pct(result['estimate'], 2)} return · {result['settled']:,} settled bets")

    period = st.segmented_control("Chart period", list(periods), default=FULL_PERIOD) or FULL_PERIOD
    shown = ledger.loc[ledger["fight_date"].isin(periods[period]["fight_date"])]
    flat = return_metrics(shown.loc[shown["sizing_rule"].eq("Flat stake")], config, inference=False)
    experience = return_metrics(periods[period], config)
    st.subheader("Cumulative profit and loss")
    first = pd.Timestamp(shown["fight_date"].min()).date().isoformat()
    last = pd.Timestamp(shown["fight_date"].max()).date().isoformat()
    st.caption(f"{first} through {last} · Each line starts at $0 and uses the same model picks and prices.")
    paper_curve(shown)
    st.write(f"**{period}** · Experience-weighted **{signed_dollars(experience['net_profit'])}** · "
             f"Flat stakes **{signed_dollars(flat['net_profit'])}**")
    st.markdown(f"[How experience changes stake size]({page_url('factors', run=run_id, factor='stake_experience')}) · "
                f"[Replay and inspect bets]({page_url('results', run=run_id, view='sizing')})")
    with st.expander("Costs, cash committed and uncertainty"):
        st.write(f"{dollars(cost)}/share assumed cost · {dollars(threshold)}/share minimum expected profit · "
                 "0% win-chance floor.")
        st.write(f"Cash committed · Experience-weighted {dollars(experience['initial_cash_outlay'])} · "
                 f"Flat stakes {dollars(flat['initial_cash_outlay'])}.")
        if pd.notna(experience["ci_low"]):
            st.write(f"Experience-weighted 95% return interval · {pct(experience['ci_low'], 2)} to {pct(experience['ci_high'], 2)}.")
    published_details(run)


def published_details(run):
    metrics, config = run["metrics"], run["config"]
    economic, protocol = metrics["economic"], metrics["protocol"]
    run_id = run["manifest"]["run_id"]
    with st.expander("Earlier UFC 330 paper results"):
        earlier = earlier_backtest(ROOT)
        if earlier:
            old_return = earlier["net"] / earlier["stake"]
            st.markdown(f"**Original UFC 330 paper ledger · {pct(old_return, 1)} on {earlier['positions']} settled positions.** "
                        f"It recorded {dollars(earlier['net'])} on {dollars(earlier['stake'])} staked. "
                        f"The two biggest gains added {dollars(earlier['largest_two_gains'])}.")
            st.markdown(f"**Current historical backtest · {pct(economic['estimate'], 2)} on {economic['settled']} settled positions.** "
                        f"It applies one fixed-$100 rule across the {economic['clusters']} cards in the return comparison. "
                        "The original ledger used its recorded stakes and prices from a single card.")
            original_cards = run["data"].loc[run["data"]["event"].eq(earlier["event"]), "event_id"].unique()
            replay = run["ledger"][run["ledger"]["event_id"].isin(original_cards)]
            if len(original_cards) == 1 and len(replay):
                current_card = return_metrics(replay, config, inference=False)
                url = page_url("events", run=run_id, event=original_cards[0], mode="historical")
                st.markdown(f"**UFC 330 under the current rule · {pct(current_card['estimate'], 1)}** "
                            f"across {current_card['settled']} settlements. "
                            f"[See the same card in the new backtest]({url}).")
            st.caption(f"The earlier model's separate forecast test reported {pct(earlier['forecast_accuracy'], 2)} winner accuracy "
                       f"on {earlier['forecast_fights']} bouts. It measured picks. The paper-ledger ROI came from {earlier['positions']} settlements.")
            st.link_button("Original paper records", source_link(run, "seed_prediction_log.csv"))
        else:
            st.info("The earlier model card and paper ledger are available in the project repository.")
    with st.expander("Published flat-stake run and robustness"):
        st.write(f"The published run finished **{signed_dollars(economic['net_profit'])}** with "
                 f"**{economic['settled']:,} settled bets**. Its 95% return interval was "
                 f"**{pct(economic['ci_low'], 2)} to {pct(economic['ci_high'], 2)}**.")
        standard_error = f"{100 * economic['se']:.2f} percentage points" if economic["se"] is not None else "unavailable"
        p_value = f"{economic['one_sided_p']:.3f}" if economic["one_sided_p"] is not None else "unavailable"
        st.write(f"{MODEL_NAMES[protocol['primary_model']]} required ${protocol['threshold']:.2f}/share in expected value after "
                 f"${config['cost_per_share']:.2f}/share in assumed costs. Each position committed "
                 f"{dollars(config['cash_budget'])} including those costs.")
        st.caption(f"{economic['eligible_paired']} opportunities had quotes for both fighters. "
                   f"{economic['unsupported_settlement']} selected position had an unsupported settlement. "
                   f"The confidence interval resamples {economic['clusters']} UFC cards. Standard error "
                   f"{standard_error}. One-sided p-value {p_value}.")
        summary = run["robustness"][["scenario", "positions", "settled", "net_profit", "estimate"]]
        display_table(summary.rename(columns={"scenario": "Scenario", "positions": "Positions", "settled": "Settled",
                                              "estimate": "ROI", "net_profit": "Net P&L"}),
                      column_config={"ROI": st.column_config.NumberColumn(format="percent")})
        download_csv("Download robustness table", run["robustness"], f"{run_id}-robustness.csv")


def accuracy_view(run):
    run_id = run["manifest"]["run_id"]
    scores = run["scores"].copy()
    scores["Forecast"] = scores["model_type"].map(MODEL_NAMES)
    st.subheader("How often did each forecast get the winner right?")
    st.caption("Every row uses the same fights. Accuracy counts winners. Brier score and log loss also judge the probabilities, and lower is better.")
    labels = {"Forecast": "Forecast", "n": "Fights", "brier": "Brier score", "log_loss": "Log loss", "accuracy": "Winner accuracy"}
    display_table(scores[list(labels)].rename(columns=labels), column_config={
        "Brier score": st.column_config.NumberColumn(format="%.4f"),
        "Log loss": st.column_config.NumberColumn(format="%.4f"),
        "Winner accuracy": st.column_config.NumberColumn(format="percent"),
    })
    download_csv("Download forecast scores", run["scores"], f"{run_id}-forecast-scores.csv")

    st.subheader("Do the probabilities match what happened?")
    st.markdown("If a model gives its pick a 60% chance, picks like that should win around 60 times out of 100. "
                "A short gap between the two dots means the estimate was close to the observed win rate.")
    preferred = run["metrics"]["protocol"]["primary_model"]
    model = st.selectbox("Forecast to inspect", list(MODEL_NAMES), index=list(MODEL_NAMES).index(preferred),
                         format_func=MODEL_NAMES.get)
    bands, brier = calibration_diagnostic(run["predictions"], model)
    if bands.empty:
        st.info("This forecast has no common test fights.")
        return
    example = bands.loc[bands["fights"].idxmax()]
    st.html(f'<div class="evidence-callout">In the <strong>{example["band"]}</strong> range, '
            f'{MODEL_NAMES[model]} picks won <strong>{example["wins"]} of {example["fights"]}</strong> '
            f'({pct(example["actual"])}). The average forecast was <strong>{pct(example["predicted"])}</strong>.</div>')
    st.altair_chart(calibration_chart(bands), width="stretch", height=328)
    st.caption("Each range groups picks by their own forecast, so the fights in a range can vary by forecast. Small groups can swing sharply.")
    if model != "market":
        st.caption(f"Held-out Brier score before adjustment {brier['raw_probability_a']:.4f} and after adjustment "
                   f"{brier['probability_a']:.4f}. The adjustment was learned on earlier fights.")
    with st.expander("See the counts behind the chart"):
        table = bands.rename(columns={"band": "Forecast range", "fights": "Fights", "wins": "Picked winners",
                                       "predicted": "Average forecast", "actual": "Actual win rate", "gap_pp": "Gap"})
        for column in ("Average forecast", "Actual win rate"):
            table[column] = table[column].map(pct)
        table["Gap"] = table["Gap"].map(pp)
        display_table(table)
        download_csv("Download calibration bins", bands, f"{run_id}-{model}-pick-calibration.csv")


def regression_view(run, artifact):
    card = run["model_cards"]["historical"]["logistic"]
    coefficients, intercept = logistic_coefficients(artifact)
    st.subheader("What did the logistic regression learn?")
    st.markdown("It starts with the differences between the two fighters. The fitted weights move the score toward "
                "one fighter or the other. The model then turns that score into a win probability.")
    st.caption(f"{card['training_rows']:,} training fights and {card['calibration_rows']:,} calibration fights. "
               f"The final probabilities use a calibration slope of {card['calibration_slope']:.2f}.")
    shown = coefficients[coefficients["term"].str.endswith("_diff")
                         & ~coefficients["term"].str.startswith("missingindicator_")].head(8).copy()
    shorter = {"Opponent-adjusted rating": "Opponent rating", "Significant strikes landed": "Strikes landed/min",
               "Significant strikes absorbed": "Strikes absorbed/min", "Significant striking accuracy": "Strike accuracy",
               "Significant striking defense": "Strike defense"}
    shown["input"] = shown["input"].replace(shorter)
    shown["direction"] = shown["coefficient"].map(lambda number: "Raises A's score" if number > 0 else "Lowers A's score")
    chart = alt.Chart(shown).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("coefficient:Q", title="Change in log-odds per standard deviation",
                axis=alt.Axis(tickCount=7, labelFontSize=12)),
        y=alt.Y("input:N", title=None, sort=shown["input"].tolist(),
                axis=alt.Axis(labelLimit=165, labelOverlap=False, labelFontSize=12)),
        color=alt.Color("direction:N", title=None, scale=alt.Scale(
            domain=["Raises A's score", "Lowers A's score"], range=[BLUE, EQUITY]), legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("input:N", title="Input"), alt.Tooltip("coefficient:Q", format=".4f", title="Weight")],
    ).properties(height=245).configure_view(stroke=None)
    st.altair_chart(chart, width="stretch", height=327)
    st.caption("A positive weight favors Fighter A as their input advantage increases. The weights describe associations in "
               "this fitted model. Fight breakdown shows the actual contribution of each input for a specific pick.")
    with st.expander("Full coefficients and calculation"):
        st.write(f"The fitted intercept is {intercept:+.5f}. Multiply each standardized input by its weight, add them up, "
                 "then apply the logistic function. The forecast combines both fighter orders before calibration.")
        display_table(coefficients[["input", "term", "coefficient"]].rename(
            columns={"input": "Input", "term": "Model field", "coefficient": "Weight"}), height=336)
        download_csv("Download regression coefficients", coefficients.drop(columns="absolute"),
                     f"{run['manifest']['run_id']}-logistic-coefficients.csv")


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
    st.caption("Display filters change the rows and download below. The default ledger uses the published reference.")
    form_epoch = st.session_state.get("ledger_form_epoch", 0)
    with st.expander("Try a different strategy"):
        with st.form(f"scenario_{form_epoch}"):
            a, b, c = st.columns(3)
            model = a.selectbox("Scenario model", list(MODEL_LABELS), index=list(MODEL_LABELS).index(primary),
                                format_func=MODEL_NAMES.get)
            cost = b.number_input("Scenario friction per share", min_value=0.0, max_value=0.50,
                                  value=config["cost_per_share"], step=0.01)
            ev = c.number_input("Scenario net EV threshold", min_value=0.0, max_value=0.50, value=threshold, step=0.01)
            win_floor = st.number_input("Scenario minimum model win chance (%)", min_value=0.0, max_value=100.0,
                                        value=DEFAULT_WIN_FLOOR * 100, step=1.0, help="Set to 0 to turn off the floor.")
            apply = st.form_submit_button("Apply exploratory scenario")
        st.button("Reset to reference settings", on_click=reset_ledger_scenario)
    if apply:
        st.session_state["ledger_scenario"] = (run_id, model, cost, ev, win_floor)
    scenario_key = st.session_state.get("ledger_scenario")
    if scenario_key and scenario_key[0] == run_id:
        _, selected, friction, margin, *probability_settings = scenario_key
        minimum = probability_settings[0] if probability_settings else 0.0
        forecasts = run["predictions"].loc[run["predictions"]["model_type"].eq(selected)]
        decisions = select_replay_positions(forecasts, margin, friction, config["cash_budget"], minimum / 100)
        work = settle_positions(decisions, market_resolutions(run["data"]))
        skipped = int(work["probability_floor_blocked"].sum())
        st.info(f"Exploratory scenario · {MODEL_NAMES[selected]} · ${friction:.2f}/share friction · "
                f"${margin:.2f}/share threshold · {minimum:g}% win-chance floor · {skipped:,} picks skipped.")
    else:
        work = locked
        st.caption("Showing locked reference decisions.")
    meta = run["data"][["bout_id", "weight_class", "event", "cutoff_utc", "market_probability_a",
                        "quote_raw_id_a", "quote_raw_id_b", "observed_a", "observed_b", "winner", "result_status"]]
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
    table = work.sort_values(["fight_date", "bout_id"], ascending=False).copy()
    table["Fight"] = table["fighter_a"] + " vs " + table["fighter_b"]
    table["Official result"] = table["winner"].fillna(table["result_status"].str.capitalize())
    table["Paper decision"] = table["selected_fighter"].where(table["decision"].eq("POSITION"), "Passed")
    table["Entry price"] = table["entry_price"].where(table["decision"].eq("POSITION")).map(pct)
    table["Net P&L"] = table["net_profit"].map(dollars)
    columns = ["Date", "Fight", "Official result", "Paper decision", "Entry price", "Net P&L", "Card"]
    if "probability_floor_blocked" in table:
        blocked = table["probability_floor_blocked"]
        table.loc[blocked, "Paper decision"] = "Win chance below floor"
        table.loc[blocked, "Entry price"] = table.loc[blocked, "entry_price"].map(pct)
        table["Model win chance"] = table["selected_probability"].map(pct)
        columns.insert(4, "Model win chance")
    display_table(table.rename(columns={"fight_date": "Date", "event": "Card"})[columns], height=420)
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
    page_heading("How it works", "From fighter stats to a pick, then from the pick to a paper backtest.")
    st.subheader("Follow one fight")
    steps = st.columns(3)
    steps[0].markdown("**1. Compare the fighters**  \nUse only earlier UFC fights to compare results, reach, age, striking, and other stats.")
    steps[1].markdown("**2. Make a pick**  \nThe regression turns those differences into a win chance. "
                      "The fighter with the higher chance is the model’s pick.")
    steps[2].markdown("**3. Check the result**  \nFight cards shows the winner and both pre-fight estimates. "
                      "Backtest shows the costs and cash outcomes across many cards.")
    run_id = run["manifest"]["run_id"]
    link = page_url("events", run=run_id, event=UFC_334, mode="historical")
    st.markdown(f"[Open UFC 334 results]({link})")
    st.markdown(f"[Browse each model input]({page_url('factors', run=run_id)})")
    st.markdown(f"[Trace the original report through the first regression]({page_url('factors', run=run_id, study='original')})")

    st.subheader("From expected value to bet size")
    sizing_method_note()
    st.markdown(f"[Compare the stake rules in the backtest]({page_url('results', view='sizing', run=run_id)})")


    st.subheader("Screens from the website")
    guide = [
        ("Fight cards", "fight-cards.jpg", "Start with the main event. Use the table to see who won each fight."),
        ("Backtest", "backtest.jpg", "Follow the running profit or loss. Open Decision ledger to inspect the underlying positions."),
        ("Calibration", "calibration.jpg", "Compare predicted odds with how often the picks actually won."),
        ("Regression", "regression.jpg", "See the fitted weights and download the full coefficient table."),
        ("Factor research", "factor-study.jpg", "Trace the published research to the candidate regressions and the final test."),
        ("Bet sizing", "bet-sizing.jpg", "Compare the same paper picks under flat stakes, EV weighting and fractional Kelly."),
    ]
    assets = ROOT / "ui" / "assets"
    available_screens = [(label, name, caption) for label, name, caption in guide if (assets / name).is_file()]
    if available_screens:
        for panel, (_, name, caption) in zip(st.tabs([item[0] for item in available_screens]), available_screens):
            with panel:
                st.image(str(assets / name), caption=caption, width="stretch")
    else:
        st.caption("The fight cards and backtest are available from the sidebar.")
    with st.expander("Research question, timing & sources"):
        st.markdown(HYPOTHESIS)
        st.write("Fan demand can lift a fighter’s price. Informed traders or market makers can offset that demand. "
                 "The data record prices and results without identifying who placed the trades.")
        st.write("The historical cutoff is midnight UTC on the day before the card. Earlier cards train the model. "
                 "Separate periods set calibration and select the model before the final test.")
        st.markdown(f"[Model source code]({source_link(run, 'ufc_research/models.py')}) · "
                    f"[Backtest source code]({source_link(run, 'ufc_research/finance.py')}) · "
                    f"[Data and source notes]({source_link(run, 'research/SOURCES.md')})")
