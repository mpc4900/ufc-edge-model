"""Show point-in-time factor coverage, predictions and paper strategy results."""

import json

import pandas as pd
import streamlit as st
from scipy.special import expit

from ufc_research.context_study import BLEND, COIN, CONTEXT, context_identity, run_context_study
from ufc_research.model_upgrade import MARKET, STATS
from ufc_research.prefight_context import RECORDS, RECORD_TERMS, SOURCE_RELEASE, VENUE_TERMS
from ui.model_upgrade import FACTOR_LABELS, get_upgrade, show_calibration
from ui.shared import display_table, dollars, download_csv, page_heading, page_url, pct

LABELS = FACTOR_LABELS | RECORD_TERMS | VENUE_TERMS
KELLY = "https://doi.org/10.1002/j.1538-7305.1956.tb03809.x"
KELLY_UNCERTAINTY = "https://pubsonline.informs.org/doi/10.1287/deca.2013.0271"
MMA_FORECASTS = "https://www.sciencedirect.com/science/article/pii/S0169207022000073"


@st.cache_data(show_spinner="Checking the archived inputs and running the backtest…", max_entries=3)
def cached_context(_run, _upgrade, version):
    return run_context_study(_run, _upgrade)


def get_context(run):
    upgrade = get_upgrade(run)
    return cached_context(run, upgrade, context_identity(upgrade)["experiment_id"])


def context_page(run):
    page_heading("Model research", "See what drives a prediction, then compare it with Polymarket and a fair coin.")
    try:
        result = get_context(run)
    except (OSError, ValueError) as error:
        st.info(f"This run could not load the context experiment. {error}")
        return
    run_id = run["manifest"]["run_id"]
    scores = result["scores"].set_index("forecast")
    common = result["comparison"].loc[result["comparison"]["common_test"]]
    show_overview(result, len(common))
    for col, name in zip(st.columns(3), (CONTEXT, MARKET, BLEND)):
        row = scores.loc[name]
        col.metric(name, pct(row["accuracy"], 2), f"{row['correct']:.0f} of {row['fights']:,.0f} winners", delta_color="off")
    st.caption(f"Same {len(common):,} bouts · {common['event_id'].nunique()} cards · "
               f"{common['fight_date'].min()} to {common['fight_date'].max()}")
    results, factors, evidence, fight = st.tabs(["Backtest results", "Model factors", "Dated reports", "Inspect a fight"])
    with results:
        show_results(result, run)
    with factors:
        show_factors(result, run_id)
    with evidence:
        show_evidence(result)
    with fight:
        show_fight(result, common, run_id)
    with st.expander("Reproduce and download"):
        identifier = result["identity"]["experiment_id"]
        st.caption(identifier)
        st.code("python -m ufc_research.context_study", language="bash")
        files = st.columns(2)
        with files[0]:
            inputs = result["input_rows"][[col for col in result["input_rows"] if col == "bout_id" or col in LABELS]]
            predictions = result["comparison"].merge(inputs, on="bout_id").assign(experiment_id=identifier)
            download_csv("Download forecasts and inputs", predictions, f"{identifier}-predictions.csv")
            download_csv("Download paper decisions", result["ledger"], f"{identifier}-decisions.csv")
            download_csv("Download coin and favorite calculations", result["benchmarks"], f"{identifier}-benchmarks.csv")
        with files[1]:
            download_csv("Download validation runs", result["search"], f"{identifier}-validation.csv")
            download_csv("Download fitted weights", result["weights"], f"{identifier}-weights.csv")
            st.download_button("Download experiment manifest", json.dumps(result["identity"], indent=2),
                               f"{identifier}.json", "application/json", on_click="ignore")


def show_overview(result, common_count):
    st.subheader("What goes into the prediction")
    base, career, fight_week = st.columns(3, border=True)
    base.markdown("**Fighter history**")
    base.write("Age, time away, reach, past striking and grappling, and the strength of recent opponents.")
    selected = result["selected"]["group"]
    career.markdown("**New archived inputs**")
    career.write(f"Selected on earlier fights · {selected}. Both fighters had documented pre-UFC records in "
                 f"{result['coverage']['pre_UFC']:,} of {common_count:,} test bouts.")
    fight_week.markdown("**Fight-week evidence**")
    count = int(result["notices"]["before_cutoff"].sum())
    fight_week.write(f"{count} reports passed the cutoff check. Injury, replacement and itinerary reports have "
                     "limited coverage and appear in Dated reports.")


def show_results(result, run):
    st.subheader("Picking winners")
    display_table(result["scores"].rename(columns={
        "forecast": "Forecast", "fights": "Fights", "correct": "Correct picks", "accuracy": "Accuracy",
        "brier": "Brier score", "log_loss": "Log loss",
    }), column_config={
        "Correct picks": st.column_config.NumberColumn(format="%.0f"),
        "Accuracy": st.column_config.NumberColumn(format="percent"),
        "Brier score": st.column_config.NumberColumn(format="%.4f"),
        "Log loss": st.column_config.NumberColumn(format="%.4f"),
    })
    st.caption("Accuracy counts winners. Lower Brier score and log loss mean better probability forecasts. "
               "The coin assigns both fighters 50% and shows the expected winner count.")
    paired = result["paired_market"].loc[result["paired_market"]["forecast"].eq(BLEND)
                                         & result["paired_market"]["metric"].eq("Winner accuracy")].iloc[0]
    if pd.notna(paired["ci_low"]):
        st.caption(f"Blend versus Polymarket · {100 * paired['estimate']:+.2f} pp in winner accuracy "
                   f"(card-bootstrap 95% interval {100 * paired['ci_low']:+.2f} to {100 * paired['ci_high']:+.2f} pp).")
    with st.expander("Probability calibration"):
        show_calibration(result["comparison"], "All dates", (CONTEXT, MARKET, BLEND))

    st.subheader("Paper betting")
    paper = result["paper"][["forecast", "strategy", "settled", "initial_cash_outlay", "net_profit", "estimate",
                              "ci_low", "ci_high"]].copy()
    paper["95% ROI interval"] = [f"{pct(low)} to {pct(high)}" if pd.notna(low) else "—"
                                 for low, high in zip(paper.pop("ci_low"), paper.pop("ci_high"))]
    paper = paper.rename(columns={"forecast": "Forecast", "strategy": "Stake rule", "settled": "Settled",
                                  "initial_cash_outlay": "Cash committed", "net_profit": "Net P&L", "estimate": "ROI"})
    display_table(paper, column_config={
        "Cash committed": st.column_config.NumberColumn(format="dollar"),
        "Net P&L": st.column_config.NumberColumn(format="dollar"),
        "ROI": st.column_config.NumberColumn(format="percent"),
    })
    threshold = run["metrics"]["protocol"]["threshold"]
    cost = run["config"]["cost_per_share"]
    st.caption(f"Same dated quotes and settlements · {dollars(cost)}/share assumed cost · "
               f"{dollars(threshold)}/share minimum net EV for model bets · 0% win-chance floor. "
               "The favorite and coin benchmarks commit a flat stake on every verified fight. "
               "Coin P&L averages the two possible random sides at the actual prices.")
    with st.expander("How the paper strategies work"):
        st.write("Flat EV stakes the same cash each time a position qualifies. EV-weighted sizing increases the stake "
                 "as expected value rises. The Kelly trial uses one-quarter sizing with caps of 2% per fight and "
                 "20% per card on fixed $10,000 paper capital.")
        st.write("The blend combines 75% Polymarket and 25% context-model log odds. Keeping market weight high limits "
                 "how far the forecast can move on noisy fighter stats. The weight was fixed for this experiment.")
        st.markdown(f"[MMA forecasts and expected value]({MMA_FORECASTS}) · [Kelly's sizing paper]({KELLY}) · "
                    f"[Baker and McHale on forecast uncertainty]({KELLY_UNCERTAINTY})")
    st.markdown(f"[Replay the blend with your sizing and win-chance settings]("
                f"{page_url('results', run=run['manifest']['run_id'], view='sizing', forecast='context-blend')})")


def show_factors(result, run_id):
    selected = result["selected"]
    st.markdown(f"- **Pre-UFC record.** Count dated professional wins, losses and draws before the first archived UFC "
                f"appearance. Join by UFCStats ID. Use log fight count and a win rate that shrinks toward 50% "
                f"for shorter records. [{result['history_results']:,} documented fighter-bout records in Fight Canon]({SOURCE_RELEASE})\n"
                "- **Venue history.** Compare where each fighter competed on their previous UFC card and how often they "
                "have competed in this card's country. This measures venue changes and familiarity. Individual trips, "
                "camp locations and jet lag require separate evidence.\n"
                "- **Injuries and replacements.** Use dated reports as context. The archive cannot establish the status "
                "of both fighters systematically, so the regression uses no injury or notice indicators.")
    search = result["search"].drop_duplicates("group").merge(result["groups"], on="group", suffixes=("_validation", "_test"))
    columns = {"group": "Added factors", "log_loss_validation": "Earlier log loss",
               "accuracy": "Test accuracy", "log_loss_test": "Test log loss"}
    display_table(search[list(columns)].rename(columns=columns), column_config={
        "Test accuracy": st.column_config.NumberColumn(format="percent"),
        "Earlier log loss": st.column_config.NumberColumn(format="%.4f"),
        "Test log loss": st.column_config.NumberColumn(format="%.4f"),
    })
    st.write(f"**{selected['group']}** won the validation comparison across "
             f"{len(result['search'])} regressions and {result['validation_fights']:,} earlier bouts. "
             f"The previous model's validation log loss was {result['base_validation']:.4f}. "
             "The 2025–2026 rows show retrospective test scores.")
    with st.expander("Every input in the selected fit"):
        terms = result["weights"].assign(label=result["weights"]["factor"].map(LABELS))
        display_table(terms[["label", "weight"]].rename(columns={"label": "Model input", "weight": "Fitted weight"}), height=375)
    st.markdown(f"[Earlier model and factor comparisons]({page_url('factors', run=run_id, study='tuned')}) · "
                f"[Original research report]({page_url('factors', run=run_id, study='original')})")


def show_evidence(result):
    notices = result["notices"]
    st.write("Each report links to the actual public evidence. A report is eligible when the timestamp of the "
             "verified version precedes the forecast cutoff. A later edit can make the timing uncertain.")
    columns = {"fighter": "Fighter", "kind": "Evidence", "detail": "What the report establishes",
               "available_utc": "Verified by (UTC)", "cutoff_status": "Timing", "source_url": "Source"}
    display_table(notices[list(columns)].rename(columns=columns), column_config={
        "Source": st.column_config.LinkColumn(display_text="Open source"),
    }, height=495)
    st.caption("These documented cases are a source audit. Coverage is too sparse for a reliable injury, notice or itinerary coefficient.")
    download_csv("Download the source audit", notices, "fight-week-source-audit.csv")


def show_fight(result, common, run_id):
    fights = common.set_index("bout_id")
    names = fights["fight_date"] + " · " + fights["fighter_a"] + " vs " + fights["fighter_b"]
    bout = st.selectbox("Test fight", list(names.index), format_func=names.get)
    fight = fights.loc[bout]
    row = result["input_rows"].set_index("bout_id").loc[bout]
    a, b = row["fighter_a"], row["fighter_b"]
    winner = a if fight["y"] == 1 else b
    st.write(f"**{a} to win** · Context {pct(fight[CONTEXT], 2)} · "
             f"Polymarket {pct(fight[MARKET], 2)} · Blend {pct(fight[BLEND], 2)}")
    st.caption(f"Official winner · {winner} · Forecast cutoff · {fight['cutoff_utc']}")
    tape = pd.DataFrame([
        {"Fighter": row[f"fighter_{side}"], "Wins before UFC": row[f"pre_ufc_wins_{side}"],
         "Losses before UFC": row[f"pre_ufc_losses_{side}"], "Draws before UFC": row[f"pre_ufc_draws_{side}"],
         "Previous UFC country": row[f"previous_country_{side}"]}
        for side in ("a", "b")
    ])
    display_table(tape)
    st.caption(f"Current card country · {row['venue_country']}")
    with st.expander("Show the exact probability calculation"):
        weights = result["weights"].copy()
        weights["difference"] = pd.to_numeric(weights["factor"].map(row))
        weights["contribution"] = weights["difference"].fillna(0) * weights["weight"] / weights["scale"]
        weights["factor"] = weights["factor"].map(LABELS)
        score = weights["contribution"].sum()
        st.code(f"Context probability = sigmoid({score:+.4f}) = {pct(expit(score), 2)}")
        st.caption("Each contribution is the A-minus-B input divided by its training scale and multiplied by its fitted weight.")
        display_table(weights, height=300)
    with st.expander("See the dated pre-UFC bout records"):
        records = pd.read_csv(RECORDS, dtype={"fighter_id": str})
        match = {row["fighter_a_id"]: a, row["fighter_b_id"]: b}
        records = records.loc[records["fighter_id"].isin(match)].copy()
        records["Fighter"] = records["fighter_id"].map(match)
        display_table(records[["Fighter", "fight_date", "promotion", "result", "sherdog_bout"]], height=320)
    st.markdown(f"[Open the archived fight breakdown]({page_url('fight', run=run_id, event=fight['event_id'], bout=bout, mode='historical')})")
