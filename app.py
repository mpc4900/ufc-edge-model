"""Streamlit user interface for UFC Edge Research."""

import fcntl
import json
import os
from datetime import timedelta
from html import escape
from math import floor
from pathlib import Path
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import expit

from ufc_research import data, exports, features, live, runs, sources
from ufc_research.context_study import CONTEXT, context_identity, run_context_study
from ufc_research.exports import csv_bytes
from ufc_research.extended_features import CAREER, MATCHUP, OPPOSITION
from ufc_research.factor_study import REPORT_TITLE, REPORT_URL, run_factor_study
from ufc_research.features import CONTEXT_FEATURES, FEATURE_INFO, earlier_bouts
from ufc_research.finance import cash_math, market_resolutions, return_metrics, settle_positions
from ufc_research.model_upgrade import (
    FEATURE_GROUPS, MARKET as MARKET_MODEL, ORIGINAL_INPUTS, REFERENCE_MODEL, STATS,
    run_model_upgrade, upgrade_identity,
)
from ufc_research.models import MODEL_LABELS, explain_prediction
from ufc_research.prefight_context import RECORDS, RECORD_TERMS, SOURCE_RELEASE, VENUE_TERMS
from ufc_research.runs import HYPOTHESIS
from ufc_research.sizing import (
    DEFAULT_WIN_FLOOR, EV_ANCHOR, EXPERIENCE_FIGHTS_CAP, EXPERIENCE_RULE, SIZING_RULES,
    replay_sizing, select_replay_positions,
)
from ufc_research.sources import ROOT, SNAPSHOT


# Shared formatting and saved data


NAV = {"events": "Fight cards", "fight": "Fight breakdown", "results": "Backtest",
       "factors": "Factors", "about": "How it works",
       "data": "Data & downloads", "run": "Run analysis"}
EASTERN = ZoneInfo("America/New_York")
MARKET = "Normalized paired indicative history"
SOURCE_URL = "https://github.com/mpc4900/ufc-edge-model"


def design():
    st.html("""<style>
:root {
    --research-ink: #15233a;
    --research-muted: #526178;
    --research-rule: #dce3ed;
    --research-won: #087052;
    --research-lost: #a23141;
    --research-accent: #a72b39;
}
.block-container {max-width: 78rem; padding-top: 3rem; padding-bottom: 4rem;}
[data-testid="stSidebar"] {border-right: 1px solid var(--research-rule);}
[data-testid="stSidebar"] h1 {font-size: 1.45rem;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .45rem;}
[data-testid="stMetric"] {
    background: #f3f6fb; border: 1px solid var(--research-rule); border-radius: .85rem;
    padding: .85rem 1.05rem; min-height: 5.7rem;
}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums; font-size: 1.72rem;}
[data-testid="stMetricLabel"] p {font-size: .9rem;}
[data-testid="stCaptionContainer"] p {font-size: .875rem; color: var(--research-muted);}
a:focus-visible, button:focus-visible, input:focus-visible {
    outline: 2px solid var(--research-accent) !important; outline-offset: 3px;
}
.fight-headline {
    color: #fff; overflow: hidden; background: radial-gradient(ellipse at top right, #354c70 0%, #142640 55%);
    border-radius: 1rem; padding: clamp(1rem, 3vw, 1.6rem); border: 1px solid #304968; margin: .3rem 0 .75rem;
}
.headline-top {display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: .3rem 1rem;}
.headline-top > span {font-size: .86rem; font-weight: 700; color: #f8c3c7;}
.headline-top small, .headline-prices {color: #d8e2f2; font-size: .9rem;}
.headline-match {display: grid; grid-template-columns: minmax(0,1fr) auto minmax(0,1fr); align-items: center; gap: .95rem; margin: .95rem 0 1.05rem;}
.headline-side {min-width: 0;}
.headline-side:last-child {border-left: 1px solid #5a6f8d; padding-left: 1rem;}
.headline-name {font-size: clamp(1.25rem, 3vw, 2rem); font-weight: 760; line-height: 1.15; margin-bottom: .48rem;}
.headline-vs {font-size: .9rem; font-weight: 700; color: #c9d6ed;}
.headline-prices {display: flex; flex-wrap: wrap; gap: .15rem 1.2rem;}
.headline-prices strong {color: white; font-variant-numeric: tabular-nums; padding-left: .15rem;}
.fight-badge {display: inline-block; font-size: .76rem; font-weight: 700; vertical-align: middle; padding: .23rem .48rem; border-radius: .35rem; margin: .1rem .1rem;}
.fight-badge.won {color: #d7f8ed; background: #215448;}
.fight-badge.lost {color: #fbe0e5; background: #633746;}
.fight-headline a.headline-link {color: #fff; text-underline-offset: .23rem; font-size: .94rem; font-weight: 680;}
.scoreboard-wrap {border: 1px solid var(--research-rule); border-radius: .85rem; overflow: hidden; background: #fff;}
.scoreboard {width: 100%; border-collapse: collapse; font-size: .925rem; color: var(--research-ink);}
.scoreboard thead {background: #edf2f9;}
.scoreboard th, .scoreboard td {padding: .74rem .85rem; text-align: left; vertical-align: middle;}
.scoreboard td {font-variant-numeric: tabular-nums;}
.scoreboard thead th {color: #42536e; font-size: .82rem; white-space: nowrap;}
.scoreboard tbody tr + tr {border-top: 1px solid #e5eaf2;}
.scoreboard tbody tr:hover, .scoreboard tbody tr:focus-within {background: #f5f8fd;}
.scoreboard tbody th {font-weight: 690; width: 28%;}
.scoreboard a {color: #152a48; text-underline-offset: .19rem; text-decoration-color: #9aabc0;}
.scoreboard a:hover {color: var(--research-accent);}
.scoreboard small {display: block; color: var(--research-muted); font-size: .8rem; font-weight: 400;}
.scoreboard .score-won, .score-won {color: var(--research-won); font-weight: 700;}
.scoreboard .score-lost, .score-lost {color: var(--research-lost); font-weight: 700;}
.evidence-callout {border: 1px solid var(--research-rule); border-left: 4px solid #af4350; background: #f6f8fc; border-radius: .55rem; padding: .85rem 1.05rem;}
.evidence-callout strong {color: var(--research-ink);}
@media (max-width: 700px) {
    .block-container {padding-top: 3.65rem; padding-left: 1rem; padding-right: 1rem;}
    h1 {font-size: 2rem !important;}
    .headline-match {gap: .45rem;}
    .headline-side:last-child {padding-left: .55rem;}
    .headline-prices {display: grid; gap: .12rem;}
    [data-testid="stMetric"] {padding: .65rem; min-height: auto;}
    .scoreboard thead {position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%);}
    .scoreboard, .scoreboard tbody {display: block;}
    .scoreboard tr {display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); padding: .55rem .72rem; gap: .1rem .62rem;}
    .scoreboard tbody th {width: auto; grid-column: 1 / -1; padding: .25rem 0 .4rem;}
    .scoreboard td {display: block; padding: .3rem 0; min-width: 0; overflow-wrap: anywhere;}
    .scoreboard td::before {display: block; content: attr(data-label); color: var(--research-muted); font-size: .76rem; font-weight: 650;}
}

.card-pnl {
    margin: .2rem 0 .95rem; padding: .8rem 1.1rem; display: flex; align-items: center;
    justify-content: space-between; gap: .5rem 1.4rem; flex-wrap: wrap;
    border-radius: .75rem; border: 1px solid var(--research-rule); background: #f3f7fb;
}
.card-pnl > div {display: flex; align-items: baseline; gap: .9rem; flex-wrap: wrap;}
.card-pnl span {font-size: .95rem; color: var(--research-muted); font-weight: 650;}
.card-pnl strong {font-size: 1.55rem; line-height: 1.1; color: var(--research-ink); font-variant-numeric: tabular-nums;}
.card-pnl p {margin: 0; font-size: .86rem; color: var(--research-muted);}

.block-container:has(.st-key-paper-periods),
.block-container:has(.st-key-factor-slide) {padding-inline: clamp(1rem, 3vw, 2.75rem);}
.st-key-paper-periods [data-testid="stMetric"] {
    container-type: inline-size; background: #f5f8fc; border-top: 3px solid #9eaec1;
}
.st-key-paper-periods [data-testid="stMetricValue"] {font-size: clamp(.9rem, 16cqi, 2rem);}
.st-key-factor-slide {
    background: #f5f8fc;
    border: 1px solid var(--research-rule);
    border-radius: .9rem;
    padding: clamp(1rem, 3vw, 1.8rem);
}
.st-key-factor-slide h2 {font-size: clamp(1.65rem, 3.3vw, 2.55rem);}
.st-key-factor-slide [data-testid="stCaptionContainer"] p {color: #176459; font-weight: 650;}
</style>""")


def page_url(page, **query):
    return "?" + urlencode({"page": page, **query})


def page_heading(title, detail):
    st.title(title)
    st.markdown(detail)


def pct(value, digits=1):
    return f"{value:.{digits}%}" if pd.notna(value) else "—"


def pp(value):
    return f"{value:+.1f} pp" if pd.notna(value) else "—"


def dollars(value):
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}" if pd.notna(value) else "—"


def eastern(value):
    if not value or pd.isna(value):
        return "—"
    return pd.Timestamp(value).tz_convert(EASTERN).strftime("%b %d, %Y %I:%M %p %Z")


def display_table(frame, **options):
    st.dataframe(frame, hide_index=True, width="stretch", **options)


def download_csv(label, frame, name, key=None):
    st.download_button(label, csv_bytes(frame), name, "text/csv", key=key, on_click="ignore")


@st.cache_data(show_spinner=False, max_entries=5)
def read_run(folder, manifest_hash):
    return runs.load_run(Path(folder), ["bouts", "data", "predictions", "ledger", "scores", "calibration",
                                         "robustness", "thresholds", "dictionary"])


@st.cache_resource(show_spinner=False, max_entries=5)
def read_models(folder, manifest_hash):
    path = Path(folder)
    manifest = runs.verify_artifacts(path)
    return runs.load_models(path, manifest)


@st.cache_data(show_spinner=False, max_entries=5)
def audit_table(folder, manifest_hash):
    return runs.read_table(Path(folder) / runs.TABLES["audit"])


def reference_manifest(folder):
    return sources.file_hash(folder / "manifest.json")


def source_link(run, path):
    commit = run["manifest"]["code_commit"]
    return f"{SOURCE_URL}/blob/{commit or 'HEAD'}/{path}"


def navigate(page, **query):
    st.session_state["_next_page"] = page
    for key, value in query.items():
        st.query_params[key] = str(value)
    st.rerun()


def persisted_choice(key, options, query, *, fallback=0):
    default = st.query_params.get(query, st.session_state.get(f"last_{key}", None))
    return options.index(default) if default in options else fallback


def persist_choice(key, query, value):
    st.session_state[f"last_{key}"] = value
    if st.query_params.get(query) != str(value):
        st.query_params[query] = str(value)


# Fight card display


UFC_334 = "402ea3b5ee233852"


@st.cache_data(show_spinner=False, max_entries=4)
def card_order(path, snapshot_id):
    raw = pd.read_csv(path, usecols=["EVENT", "URL", "METHOD", "ROUND", "TIME"], dtype=str)
    raw["event"] = raw["EVENT"].str.strip()
    raw["bout_id"] = raw["URL"].str.rsplit("/", n=1).str[-1]
    raw = raw.drop_duplicates(["event", "bout_id"])
    raw["card_order"] = raw.groupby("event", sort=False).cumcount() + 1
    return raw.rename(columns={"METHOD": "method", "ROUND": "finish_round", "TIME": "finish_time"})[
        ["event", "bout_id", "card_order", "method", "finish_round", "finish_time"]
    ]


def add_archived_results(frame, order, ledger):
    rows = frame.merge(order, on=["event", "bout_id"], how="left", validate="one_to_one")
    decisions = ledger[ledger["bout_id"].isin(rows["bout_id"])][
        ["bout_id", "decision", "selected_fighter", "net_profit", "settlement_status"]
    ]
    rows = rows.merge(decisions, on="bout_id", how="left", validate="one_to_one")
    decisive = rows["result_status"].eq("decisive")
    rows["loser"] = ""
    rows.loc[decisive & rows["winner"].eq(rows["fighter_a"]), "loser"] = rows["fighter_b"]
    rows.loc[decisive & rows["winner"].eq(rows["fighter_b"]), "loser"] = rows["fighter_a"]
    rows["official_outcome"] = rows["result_status"].map({"draw": "Draw", "no contest": "No contest"})
    rows.loc[decisive, "official_outcome"] = rows.loc[decisive, "winner"] + " defeated " + rows.loc[decisive, "loser"]
    rows["official_outcome"] = rows["official_outcome"].fillna("Result unavailable")
    return rows.sort_values(["card_order", "bout_id"], na_position="last")


def available(value):
    return str(value).strip() if pd.notna(value) else ""


def finish(row):
    method = available(row.get("method"))
    if method.startswith("Decision - "):
        method = method.split(" - ")[1] + " decision"
    details = [method]
    if available(row.get("finish_round")) and available(row.get("finish_time")):
        details.append(f"R{row['finish_round']} · {row['finish_time']}")
    return " · ".join(value for value in details if value)


def pick_verdict(row):
    if not available(row.get("pick")) or row.get("result_status") != "decisive":
        return ""
    return "Pick won" if row["pick"] == row["winner"] else "Pick lost"


def main_event(row, run_id, model, current, label="Main event", link=True):
    def side(key, market):
        name = row[f"fighter_{key}"]
        result = ""
        if name == available(row.get("winner")):
            result = '<span class="fight-badge won">Winner</span>'
        elif name == available(row.get("loser")):
            result = '<span class="fight-badge lost">Loss</span>'
        market_label = "Market ask" if current else "Polymarket"
        return f"""<div class="headline-side">
          <div class="headline-name">{escape(name)} {result}</div>
          <div class="headline-prices">
            <span>Model <strong>{pct(row[f'probability_{key}'])}</strong></span>
            <span>{market_label} <strong>{pct(market)}</strong></span>
          </div>
        </div>"""

    market_a = row.get("ask_a" if current else "market_probability_a", float("nan"))
    market_b = row.get("ask_b", float("nan")) if current else 1 - market_a
    if current:
        # Suspended quotes remain in the table with their status. The hero features usable asks.
        market_a = market_a if row.get("status_a") == "available" and not row.get("quotes_suspended") else float("nan")
        market_b = market_b if row.get("status_b") == "available" and not row.get("quotes_suspended") else float("nan")
    result = "Upcoming" if current else available(row.get("official_outcome"))
    method = "" if current else finish(row)
    detail = " · ".join(part for part in (result if row.get("result_status") != "decisive" else "Final", method) if part)
    action = (f'<a class="headline-link" href="{fight_url(row, run_id, model)}" target="_self">View main event breakdown '
              '<span aria-hidden="true">→</span></a>') if link and not current else ""
    return f"""<section class="fight-headline" aria-label="{escape(label)}">
      <div class="headline-top"><span>{escape(label)}</span><small>{escape(detail)}</small></div>
      <div class="headline-match">{side('a', market_a)}<span class="headline-vs">vs</span>{side('b', market_b)}</div>
      {action}
    </section>"""


def fight_url(row, run_id, model):
    return escape(page_url("fight", run=run_id, event=row["event_id"], bout=row["bout_id"],
                           mode="historical", model=model), quote=True)


def official_cell(row):
    winner, loser = available(row.get("winner")), available(row.get("loser"))
    if winner and loser:
        return (f'<span class="score-won">Won</span> {escape(winner)}<br>'
                f'<span class="score-lost">Lost</span> {escape(loser)}')
    return escape(available(row.get("official_outcome")) or "Result unavailable")


def strategy_cell(row):
    if row.get("decision") == "PASS":
        return "Passed"
    if row.get("decision") != "POSITION":
        return "—"
    fighter = escape(available(row.get("selected_fighter")))
    profit = row.get("net_profit")
    if pd.isna(profit):
        return f"{fighter}<br><small>Settlement unavailable</small>"
    status = "score-won" if profit >= 0 else "score-lost"
    return f'{fighter}<br><strong class="{status}">{dollars(profit)}</strong>'


def render_card_pnl(ledger, event, current):
    """Show the locked full-card result before any fight filters are applied."""
    if current:
        headline = "—"
        detail = "This card has no settled paper results yet."
    else:
        decisions = ledger[ledger["event_id"].eq(event)]
        positions = decisions[decisions["decision"].eq("POSITION")]
        settled = positions[positions["settlement_status"].eq("settled")]
        if len(settled):
            net = settled["net_profit"].sum()
            stake = settled["initial_cash_outlay"].sum()
            headline = dollars(net)
            detail = (f"{len(settled)} of {len(positions)} positions settled · "
                      f"{dollars(stake)} in settled stakes · {pct(net / stake, 1)} net return")
        elif len(positions):
            headline = "—"
            detail = f"{len(positions)} open or unsupported paper position{'s' if len(positions) != 1 else ''}"
        elif len(decisions):
            headline = dollars(0)
            detail = "The strategy passed on every opportunity."
        else:
            headline = "—"
            detail = "This card has official results but no decisions in the paper backtest."
    st.html(f'<section class="card-pnl" aria-label="Full card paper profit and loss">'
            f'<div><span>Full card P&amp;L</span><strong>{escape(headline)}</strong></div>'
            f'<p><b>Reference paper strategy</b><br>{escape(detail)}</p></section>')


def render_scoreboard(frame, run_id, model, current):
    headings = ["Fight", "Model pick", "Polymarket ask"] if current else [
        "Fight", "Official result", "Model pick", "Polymarket", "Paper result"
    ]
    rows = []
    for row in frame.to_dict("records"):
        match_info = " · ".join(part for part in (available(row.get("weight_class")), finish(row)) if part)
        match = escape(row["fight"]) if current else f'<a href="{fight_url(row, run_id, model)}" target="_self">{escape(row["fight"])}</a>'
        if match_info:
            match += f'<small>{escape(match_info)}</small>'
        pick = escape(available(row.get("pick")))
        verdict = escape(pick_verdict(row))
        status = escape(available(row.get("display_status")))
        quote = row["market_pick"]
        forecast = f'{pick} <strong>{pct(row["model_pick"])}</strong>' if pick else f"—<small>{status}</small>"
        if verdict:
            forecast += f'<small class="{"score-won" if verdict == "Pick won" else "score-lost"}">{verdict}</small>'
        market = f"<strong>{pct(quote)}</strong>"
        if not current and not pick and pd.notna(row.get("market_probability_a")):
            favorite_a = row["market_probability_a"] >= 0.5
            favorite = row["fighter_a"] if favorite_a else row["fighter_b"]
            market = f'<strong>{pct(max(row["market_probability_a"], 1 - row["market_probability_a"]))}</strong>'
            market += f"<small>{escape(favorite)} · market favorite</small>"
        if current and pick and status != "comparison available":
            market += f"<small>{status}</small>"
        cells = [match, forecast, market] if current else [match, official_cell(row), forecast, market, strategy_cell(row)]
        body = [f'<th scope="row">{cells[0]}</th>']
        body.extend(f'<td data-label="{label}">{cell}</td>' for label, cell in zip(headings[1:], cells[1:]))
        rows.append("<tr>" + "".join(body) + "</tr>")
    header = "".join(f'<th scope="col">{name}</th>' for name in headings)
    st.html(f'<div class="scoreboard-wrap"><table class="scoreboard {"upcoming" if current else ""}" '
            f'aria-label="Fight card and results"><thead><tr>{header}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


# Backtest charts and comparisons


BAND_EDGES = [.50, .55, .60, .65, .70, .80, 1.01]
BANDS = ["50–55%", "55–60%", "60–65%", "65–70%", "70–80%", "80–100%"]


def calibration_diagnostic(predictions, model_type):
    """Group by the forecast's favorite and count whether that fighter actually won."""
    frame = predictions.loc[predictions["common_test"] & predictions["model_type"].eq(model_type)]
    favorite_a = frame["probability_a"].ge(.5)
    probability = frame["probability_a"].where(favorite_a, 1 - frame["probability_a"])
    won = frame["y"].eq(favorite_a.astype(int))
    bands = pd.cut(probability, BAND_EDGES, labels=BANDS, right=False)
    grouped = pd.DataFrame({"band": bands, "probability": probability, "won": won})
    bands_frame = grouped.groupby("band", observed=True).agg(
        fights=("won", "size"), wins=("won", "sum"), predicted=("probability", "mean"), actual=("won", "mean")
    ).reset_index()
    bands_frame["gap_pp"] = 100 * (bands_frame["actual"] - bands_frame["predicted"])
    brier = (frame[["raw_probability_a", "probability_a"]].sub(frame["y"], axis=0) ** 2).mean()
    return bands_frame, brier


def logistic_coefficients(artifact):
    estimator = artifact["estimator"]
    terms = estimator["impute"].get_feature_names_out()
    fit = estimator["estimate"]
    labeled = {f"{name}_diff": label for name, (label, _) in FEATURE_INFO.items()}
    labeled.update(rounds_context="Scheduled rounds", weight_limit_context="Division limit")
    names = []
    for term in terms:
        if term.startswith("missingindicator_"):
            field = term.removeprefix("missingindicator_")
            names.append("Missing measurement · " + labeled.get(field, field))
        else:
            names.append(labeled.get(term, term))
    weights = pd.DataFrame({"input": names, "term": terms, "coefficient": fit.coef_[0]})
    weights["absolute"] = weights["coefficient"].abs()
    return weights.sort_values("absolute", ascending=False), float(fit.intercept_[0])


def earlier_backtest(root):
    """Summarize the repository's recorded paper ledger and old model card."""
    folder = root / "research" / "earlier_backtest"
    card_path = folder / "model_card.json"
    ledger_path = folder / "seed_prediction_log.csv"
    if not all(path.is_file() for path in (card_path, ledger_path)):
        return None
    card = json.loads(card_path.read_text())
    ledger = pd.read_csv(ledger_path, usecols=["event", "status", "action", "position_dollars", "pnl"])
    settled = ledger.loc[ledger["status"].eq("COMPLETED") & ledger["action"].eq("BET")]
    if settled.empty or settled["position_dollars"].sum() <= 0:
        return None
    return {
        "forecast_fights": card["holdout_fights"], "forecast_accuracy": card["accuracy"], "brier": card["brier"],
        "positions": len(settled), "events": settled["event"].nunique(),
        "event": ", ".join(settled["event"].drop_duplicates()),
        "net": float(settled["pnl"].sum()), "stake": float(settled["position_dollars"].sum()),
        "largest_two_gains": float(settled.loc[settled["pnl"].gt(0), "pnl"].nlargest(2).sum()),
    }


# Fight cards and fight breakdown


@st.cache_data(ttl=600, show_spinner=False)
def current_cards(_now):
    return live.upcoming_cards(_now)


def now_utc():
    return pd.Timestamp.now(tz="UTC").floor("s")


def event_choices(run):
    cards = run["data"][["event_id", "event", "fight_date"]].drop_duplicates()
    cards = cards.sort_values(["fight_date", "event"], ascending=[False, True])
    return dict(zip(cards["event_id"], cards["fight_date"] + " · " + cards["event"]))


def historical_event(run, event_id, model):
    results = run["data"].loc[run["data"]["event_id"].eq(event_id)].copy()
    predictions = run["predictions"]
    relevant = predictions[predictions["model_type"].eq(model) & predictions["event_id"].eq(event_id)]
    prediction_columns = ["bout_id", "probability_a", "probability_b", "raw_probability_a", "prediction_id",
                          "model_id", "mode", "partition"]
    frame = results.merge(relevant[prediction_columns], on="bout_id", how="left", validate="one_to_one")
    order = card_order(SNAPSHOT / "ufc_fight_results.csv.gz", run["manifest"]["snapshot_id"])
    return add_archived_results(frame, order, run["ledger"])


def combined_current(frame, books):
    if books is not None and not books.empty:
        return frame.merge(books, on="bout_id", how="left", validate="one_to_one")
    return frame.copy()


def comparison(frame, current=False, force_stale=False):
    """Every displayed probability, quote and gap follows the same model-picked fighter."""
    result = frame.copy()
    has_model = result["probability_a"].notna()
    picks_a = result["probability_a"].ge(0.5)
    result["pick_side"] = np.where(has_model, np.where(picks_a, "a", "b"), "")
    result["pick"] = np.where(has_model, np.where(picks_a, result["fighter_a"], result["fighter_b"]), "")
    result["model_pick"] = np.where(picks_a, result["probability_a"], result["probability_b"])
    if current:
        ask_a = result.get("ask_a", pd.Series(np.nan, index=result.index))
        ask_b = result.get("ask_b", pd.Series(np.nan, index=result.index))
        status_a = result.get("status_a", pd.Series("", index=result.index)).fillna("")
        status_b = result.get("status_b", pd.Series("", index=result.index)).fillna("")
        side_status = pd.Series(np.where(picks_a, status_a, status_b), index=result.index)
        quote_dates = pd.Series(np.where(picks_a, result.get("observed_a", ""), result.get("observed_b", "")),
                                index=result.index)
        age = (now_utc() - pd.to_datetime(quote_dates, utc=True, errors="coerce")).dt.total_seconds() / 60
        stale = age.gt(live.MAX_QUOTE_AGE_MINUTES) | (force_stale & age.notna())
        start = pd.to_datetime(result.get("scheduled_start", pd.Series(index=result.index, dtype="object")),
                               utc=True, errors="coerce")
        started = start.le(now_utc())
        result["quotes_suspended"] = force_stale | started | stale
        result["display_quote_status"] = np.select([started, stale], ["card start gate passed", "cached / stale quote"],
                                                  default=side_status)
        result["market_pick"] = np.where(picks_a, ask_a, ask_b)
        fresh = side_status.eq("available") & age.notna() & ~stale & ~started
        result["market_pick"] = result["market_pick"].where(has_model)
        result["edge_pp"] = (100 * (result["model_pick"] - result["market_pick"])).where(fresh)
        result["display_quote_basis"] = "CLOB best ask (USD/share)"
    else:
        price = result["market_probability_a"]
        result["market_pick"] = np.where(picks_a, price, 1 - price)
        result["market_pick"] = result["market_pick"].where(has_model)
        result["edge_pp"] = 100 * (result["model_pick"] - result["market_pick"])
        result["display_quote_status"] = result["quote_status"]
        result["display_quote_basis"] = MARKET
    forecast_status = result["feature_status"].replace({
        "eligible": "No saved forecast",
        "insufficient prior UFC history": "Insufficient UFC history",
    })
    result["forecast_status"] = forecast_status
    result["display_status"] = np.select(
        [~has_model, result["edge_pp"].notna(), result["display_quote_status"].fillna("").ne("")],
        [forecast_status, "comparison available", result["display_quote_status"].fillna("")],
        default="market price unavailable",
    )
    result["fight"] = result["fighter_a"] + " vs " + result["fighter_b"]
    return result


def event_page(run, models):
    page_heading("Fight cards", "See who won and compare the result with the pre-fight forecast.")
    groups = ["Historical", "Current / Upcoming"]
    view = st.radio("Event group", groups, index=1 if st.query_params.get("mode") == "current" else 0,
                    horizontal=True, key="event_group")
    current = view == groups[1]
    if current:
        st.query_params["mode"] = "current"
        try:
            with st.spinner("Checking official UFC schedules…"):
                cards = {item["event_id"]: item for item in current_cards(now_utc())}
        except ValueError as error:
            st.warning(str(error) + ". Historical cards are available in the other event group.")
            return
        if not cards:
            st.info("No verified upcoming UFC card with a supported start time was found.")
            return
        choices = {key: item["fight_date"] + " · " + item["event"] for key, item in cards.items()}
    else:
        st.query_params["mode"] = "historical"
        choices = event_choices(run)

    event_ids = list(choices)
    if not event_ids:
        st.info("This run has no archived cards.")
        return
    event = st.selectbox("Event", event_ids, format_func=choices.get, key=f"event_{current}_{run['manifest']['run_id']}",
                         index=persisted_choice(f"event_{current}", event_ids, "event"))
    persist_choice(f"event_{current}", "event", event)
    if not current:
        with st.expander("View options"):
            keys = list(MODEL_LABELS)
            option = st.selectbox("Historical model", keys, format_func=MODEL_LABELS.get,
                                  key=f"event_model_{run['manifest']['run_id']}",
                                  index=persisted_choice("historical_model", keys, "model",
                                                         fallback=keys.index(run["metrics"]["protocol"]["primary_model"])))
            persist_choice("historical_model", "model", option)
            filters = ["All fights", "Complete comparisons", "Missing data"]
            filter_by = st.radio("Show", filters, horizontal=True)
    if current:
        card = cards[event]
        st.caption(f"Official earliest start {eastern(card['scheduled_start'])}. Schedule checked {eastern(card['schedule_fetched_at'])}.")
        st.link_button("Official UFC card", card["event_url"])
        current_card = run["model_cards"]["current"]
        st.caption(f"{current_card['label']} current model · UFCStats history through {current_card['history_through']}")
        state_key = (run["manifest"]["run_id"], event)
        sessions = st.session_state.setdefault("current_events", {})
        session = sessions.get(state_key, {})
        try:
            check_time = now_utc()
            if pd.Timestamp(card["scheduled_start"]) <= check_time:
                st.warning("The card start gate has passed. Return to the historical research.")
                return
            if "forecast" not in session:
                with st.spinner("Running the current model on the official matchups…"):
                    forecasts = live.forecast_upcoming(card, run["bouts"], SNAPSHOT, models["current"], current_card, check_time)
                session = {"forecast": forecasts, "books": None, "card": card}
                sessions[state_key] = session
            if st.button("Refresh market prices", type="primary"):
                attempt = now_utc()
                session["attempted_at"] = attempt.isoformat()
                try:
                    with st.spinner("Requesting current Polymarket outcome books…"):
                        official = live.read_card(card["event_url"])
                        if not official or official["bouts"] != session["card"]["bouts"]:
                            if not official:
                                raise ValueError("SOURCE_UNAVAILABLE: official card schedule could not be verified")
                            session["forecast"] = live.forecast_upcoming(
                                official, run["bouts"], SNAPSHOT, models["current"], current_card, now_utc()
                            )
                            session["card"] = official
                            session["books"] = None
                        fetched, update = live.refresh_prices(official, session["forecast"], now_utc())
                        if fetched.empty or not fetched.filter(regex=r"^status_[ab]$").eq("available").any().any():
                            raise ValueError("No verified, fresh best asks were returned for this card")
                    rejected = int((~fetched.filter(regex=r"^status_[ab]$").eq("available")).sum().sum())
                    session.update(books=fetched, last_success=update, refresh_error="", rejected=rejected)
                except (ValueError, KeyError) as error:
                    session["refresh_error"] = str(error)
            frame = combined_current(session["forecast"], session["books"])
            failed = session.get("refresh_error", "")
            if failed:
                st.warning(f"Refresh failed. {failed}. Any prior books are shown as cached; price gaps are suspended.")
            success = session.get("last_success")
            if success:
                columns = [name for name in ("observed_a", "observed_b") if name in frame]
                observed = max(frame[column].dropna().max() for column in columns) if columns else None
                st.caption(f"Last successful retrieval {eastern(success)} · latest source observation {eastern(observed)}. "
                           f"{session.get('rejected', 0)} outcome books were stale or unavailable at that refresh.")
            if session.get("attempted_at"):
                st.caption("Last attempted refresh " + eastern(session["attempted_at"]))
            rendered = comparison(frame, current=True, force_stale=bool(failed))
        except ValueError as error:
            st.error(str(error))
            return
    else:
        frame = historical_event(run, event, option)
        rendered = comparison(frame)
        filters = ["All fights", "Complete comparisons", "Missing data"]
    run_id = run["manifest"]["run_id"]
    if current:
        option = "current"
        filter_by = "All fights"

    headliner = rendered.head(1) if current else rendered[rendered["card_order"].eq(1)]
    if len(headliner):
        st.html(main_event(headliner.iloc[0], run_id, option, current))
        if current and st.button("View main event breakdown", key="open_current_main"):
            navigate("fight", bout=headliner.iloc[0]["bout_id"], event=event, mode="current")

    render_card_pnl(run["ledger"], event, current)
    has_comparison = rendered["edge_pp"].notna()
    if filter_by != "All fights":
        rendered = rendered[has_comparison if filter_by == "Complete comparisons" else ~has_comparison]
    st.subheader("Full card")
    st.caption(f"{len(rendered)} of {len(frame)} fights shown.")
    if rendered.empty:
        st.info("No bouts match this filter. Select All fights to restore the card.")
        return
    if current:
        st.caption("Polymarket shows the best ask for the fighter named under Model pick.")
    else:
        st.caption("Polymarket shows the pre-fight estimate for the fighter named under Model pick. "
                   "Paper result shows the fixed backtest decision, which can follow a different fighter.")
    render_scoreboard(rendered, run_id, option, current)
    download_csv("Download selected event", rendered, f"{run_id}-{event}-event.csv")
    if not current:
        with st.expander("Card sources"):
            last_observation = frame[["observed_a", "observed_b"]].stack().max() if frame[["observed_a", "observed_b"]].notna().any().any() else None
            last_retrieval = frame[["fetched_a", "fetched_b"]].stack().max() if frame[["fetched_a", "fetched_b"]].notna().any().any() else None
            st.caption(f"Frozen historical observations · latest observation {eastern(last_observation)} · retrieved {eastern(last_retrieval)}.")
            st.link_button("Archived UFCStats card", frame.iloc[0]["event_url"])
    else:
        bout_ids = rendered["bout_id"].tolist()
        fights = dict(zip(rendered["bout_id"], rendered["fight"]))
        fight = st.selectbox("Fight details", bout_ids, format_func=fights.get,
                             index=persisted_choice("event_fight", bout_ids, "bout"))
        if st.button("Open fight breakdown"):
            navigate("fight", bout=fight, event=event, mode="current")


def choose_fight(run):
    current = st.query_params.get("mode") == "current"
    event = st.query_params.get("event")
    selected = st.query_params.get("bout")
    if current:
        session = st.session_state.get("current_events", {}).get((run["manifest"]["run_id"], event))
        if session is None:
            st.info("Open Fight cards and load the official card to see a current forecast.")
            if st.button("Go to Fight cards"):
                navigate("events")
            return None
        rendered = comparison(combined_current(session["forecast"], session["books"]), True, bool(session.get("refresh_error")))
        card = run["model_cards"]["current"]
    else:
        options = event_choices(run)
        if not options:
            st.info("This run has no archived cards.")
            return None
        if event not in options:
            event = next(iter(options))
        model_types = list(MODEL_LABELS)
        model = st.selectbox("Historical model", model_types, format_func=MODEL_LABELS.get,
                             index=persisted_choice("historical_model", model_types, "model",
                                                      fallback=model_types.index(run["metrics"]["protocol"]["primary_model"])),
                             key=f"detail_model_{run['manifest']['run_id']}")
        persist_choice("historical_model", "model", model)
        rendered = comparison(historical_event(run, event, model))
        card = run["model_cards"]["historical"][model]
    names = dict(zip(rendered["bout_id"], rendered["fight"]))
    if not names:
        st.info("No fight is available for the selected run and event.")
        return None
    option = st.selectbox("Fight", list(names), index=list(names).index(selected) if selected in names else 0,
                          format_func=names.get, key=f"detail_{event}")
    persist_choice("last_bout", "bout", option)
    row = rendered.loc[rendered["bout_id"].eq(option)].iloc[0].to_dict()
    return row, card, current


def feature_table(row):
    rows = []
    for key, (label, units) in FEATURE_INFO.items():
        value = row.get(f"{key}_diff")
        count_suffix = "stat_bouts" if key.startswith(("sig_", "td_", "sub_", "control_")) else "experience"
        rows.append({"Feature": label, "Fighter A": row.get(f"a_{key}"), "Fighter B": row.get(f"b_{key}"),
                     "Model input": value, "Units": units,
                     "Prior bouts A / B": f"{int(row[f'a_{count_suffix}'])} / {int(row[f'b_{count_suffix}'])}",
                     "Missing treatment": "0 + flag" if pd.isna(value) else "observed difference"})
    for key, title, units in zip(CONTEXT_FEATURES, ("Scheduled rounds", "Division limit"), ("rounds", "lb")):
        value = row.get(key)
        rows.append({"Feature": title, "Fighter A": np.nan, "Fighter B": np.nan, "Model input": value, "Units": units,
                     "Prior bouts A / B": "card context", "Missing treatment": "training median + flag" if pd.isna(value) else "shared"})
    return pd.DataFrame(rows)



def calculation_view(row, card, explanation, run, current):
    if explanation:
        picked_a = row["pick_side"] == "a"
        def picked_probability(value_a):
            return value_a if picked_a else 1 - value_a

        st.subheader(f"How the model priced {row['pick']}")
        first = explanation["direct_probability_a"] if picked_a else explanation["reversed_probability_b"]
        raw = picked_probability(explanation["raw_symmetric_probability_a"])
        final = picked_probability(explanation["calibrated_probability_a"])
        tiles = st.columns(3)
        tiles[0].metric("First estimate", pct(first))
        tiles[1].metric("Checked both fighter orders", pct(raw))
        tiles[2].metric("Final win chance", pct(final))
        st.caption("The model estimates the fight in both name orders and averages the answers for the same fighter. "
                   "A calibration step learned from earlier fights adjusts the final probability.")
        if explanation["sensitivities"]:
            st.markdown("**What moved the forecast most?**")
            factors = []
            for entry in explanation["sensitivities"][:3]:
                factor = entry["feature"].removesuffix("_diff")
                change = entry["probability_change_pp"]
                if abs(change) < .005:
                    continue
                factors.append({"Factor": FEATURE_INFO[factor][0],
                                "Favors": row["fighter_a" if change > 0 else "fighter_b"],
                                "Change": f"{abs(change):.2f} points"})
            if factors:
                display_table(pd.DataFrame(factors))
                st.caption("Each row shows the effect of removing that one difference while holding the other inputs fixed.")

    with st.expander("Technical calculation and dates"):
        st.caption(f"Prediction cutoff {row['cutoff_utc']} UTC · training cutoff {card['training_cutoff']} UTC · "
                   f"calibration cutoff {card['calibration_cutoff']} UTC.")
        if explanation:
            st.write(f"Calibration slope **{explanation['calibration_slope']:.4f}**.")
            if "logistic_inputs" in explanation:
                st.caption(f"For Fighter A first, add the contributions and intercept {explanation['logistic_intercept']:+.5f}.")
                terms = pd.DataFrame(explanation["logistic_inputs"]).rename(columns={"feature": "Input",
                    "transformed_x": "Scaled input", "coefficient": "Fitted weight", "log_odds_contribution": "Contribution"})
                display_table(terms, height=350)
        st.link_button("Read the calculation code", source_link(run, "ufc_research/models.py"))
    if not current and st.button("Explore the model factors"):
        navigate("factors")

def fight_page(run, models):
    page_heading("Fight breakdown", "See the result, what each side was priced at, and how the model reached its prediction.")
    choice = choose_fight(run)
    if choice is None:
        return
    row, card, current = choice
    st.header(row["fight"])
    st.caption(f"{row['event']} · {row['fight_date']} · {row['weight_class']} · "
               + ("Current forecast" if current else "Reconstructed historical out-of-sample forecast"))
    if current:
        st.caption(f"Scheduled gate {eastern(row['scheduled_start'])}. Scope of current history ends {card['history_through']}.")
    elif pd.notna(row.get("scheduled_rounds")):
        st.caption(f"Scheduled rounds {int(row['scheduled_rounds'])}. Exact archived bout start time unavailable.")
    st.html(main_event(row, run["manifest"]["run_id"], card["model_type"], current,
                                 label="Matchup", link=False))
    side = row["pick_side"]
    if side:
        verdict = pick_verdict(row)
        copy = f"Model pick **{row['pick']} ({pct(row['model_pick'])})**"
        if verdict:
            copy += f" · {verdict}"
        if pd.notna(row["edge_pp"]):
            copy += f" · {pp(row['edge_pp'])} versus Polymarket for {row['pick']}"
        st.markdown(copy)
    if side:
        price = row.get(f"{'ask' if current else 'price'}_{side}", np.nan)
        if pd.notna(price) and (not current or pd.notna(row["edge_pp"])):
            illustration = cash_math(row["model_pick"], price, run["config"]["cost_per_share"], run["config"]["cash_budget"])
            expectation = illustration["expected_net_per_share"]
            cost = run["config"]["cost_per_share"]
            direction = "profit" if expectation >= 0 else "loss"
            st.caption(f"At a ${price:.3f} entry and ${cost:.2f}/share in assumed costs, the forecast implies "
                       f"an expected {direction} of ${abs(expectation):.3f} per share on {row['pick']}.")
    model = models["current"] if current else models["historical"][card["model_type"]]
    explanation = explain_prediction(model, row) if side else None
    if explanation:
        if not np.isclose(explanation["calibrated_probability_a"], row["probability_a"], atol=1e-12):
            st.error("INCOMPATIBLE_ARTIFACT: stored forecast did not reproduce from its exact inputs.")
            return
        strongest = explanation["sensitivities"][:2]
        impact = ", ".join(FEATURE_INFO[item["feature"].removesuffix("_diff")][0].lower() for item in strongest)
        if strongest:
            st.caption(f"Setting one input difference to zero at a time, the largest changes in this prediction "
                       f"came from {impact}.")
        if row["missing_feature_count"]:
            st.caption(f"The model filled {int(row['missing_feature_count'])} missing inputs using its saved training rules.")
    else:
        st.info(row["forecast_status"] + ".")

    tabs = st.tabs(["Fighter inputs", "Earlier bouts", "Model calculation", "Market evidence", "Result & sandbox"])
    with tabs[0]:
        st.markdown("Fighter A minus fighter B supplies the signed inputs. UFCStats tape measurements were retrieved retrospectively.")
        display_table(feature_table(row), column_config={key: st.column_config.NumberColumn(format="%.3f")
                      for key in ("Fighter A", "Fighter B", "Model input")})
    with tabs[1]:
        for fighter_side in ("a", "b"):
            fighter_id = row.get(f"fighter_{fighter_side}_id")
            st.subheader(row[f"fighter_{fighter_side}"])
            if pd.isna(fighter_id) or not fighter_id:
                st.info("No verified UFCStats fighter identity is available.")
                continue
            sources = earlier_bouts(run["bouts"], fighter_id, row["cutoff_utc"])
            st.caption(f"{len(sources)} earlier bouts · latest contributing ID {row.get(f'{fighter_side}_latest_bout_id') or '—'}. "
                       "The availability time must strictly precede the prediction cutoff.")
            display_table(sources[["fight_date", "fighter_a", "fighter_b", "winner", "available_at", "bout_url"]],
                          column_config={"bout_url": st.column_config.LinkColumn("UFCStats bout")})
    with tabs[2]:
        calculation_view(row, card, explanation, run, current)
    with tabs[3]:
        st.markdown("Both prices retain their native outcome token and original observation time.")
        if isinstance(row.get("market_url"), str) and row["market_url"]:
            st.link_button("Open Polymarket contract", row["market_url"])
            quote_rows = []
            for key in ("a", "b"):
                observed = row.get(f"observed_{key}")
                fetched = row.get(f"fetched_{key}")
                raw_status = row.get(f"{'status' if current else 'quote_status'}_{key}")
                quote_rows.append({"Fighter": row[f"fighter_{key}"], "Outcome": row.get(f"label_{key}"),
                                   "Price": row.get(f"{'ask' if current else 'price'}_{key}"),
                                   "Observed UTC": observed, "Retrieved UTC": fetched, "Status": raw_status,
                                   "Bid": row.get(f"bid_{key}") if current else None,
                                   "Ask depth (shares)": row.get(f"ask_size_{key}") if current else None,
                                   "Bucket seconds": row.get(f"resolution_seconds_{key}") if not current else None,
                                   "Age at cutoff (h)": row.get(f"age_hours_{key}") if not current else None})
            display_table(pd.DataFrame(quote_rows).dropna(axis=1, how="all"))
            if not current:
                st.caption("Market proxy for A = A quote ÷ (A quote + B quote). The simulation uses each token’s own quote as its assumed entry.")
            with st.expander("Contract and quote identifiers"):
                st.json(exports.primitive({k: row.get(k) for k in ("market_id", "condition_id", "token_a", "token_b",
                        "gamma_raw_id", "quote_raw_id_a", "quote_raw_id_b", "book_sha256_a", "book_sha256_b")}))
                st.write(row.get("rules") or "")
        else:
            st.info("No verified price mapping for this matchup.")
    decision = None
    with tabs[4]:
        if not current:
            st.markdown(f"**{row['official_outcome']}**")
            if card["model_type"] == run["metrics"]["protocol"]["primary_model"]:
                ledger = run["ledger"]
                ledger = ledger[ledger["bout_id"].eq(row["bout_id"])]
                if len(ledger):
                    decision = ledger.iloc[0].to_dict()
                    st.write(f"{decision['decision']} · {decision['decision_reason']}")
                    if decision["decision"] == "POSITION":
                        st.caption("Gross = shares × (payout per share − entry). Net = gross − fees. Cash outlay = shares × entry + entry fees.")
                        st.caption(f"Simulated side {decision['selected_fighter']} · "
                                   f"entry ${decision['entry_price']:.3f} · {decision['settlement_status']}.")
                        display_table(pd.DataFrame([{"Shares": decision["shares"], "Payout/share": decision["payout_per_share"],
                                                     "Gross P&L": decision["gross_profit"], "Cost": decision["entry_fees"],
                                                     "Net P&L": decision["net_profit"], "Cash outlay": decision["initial_cash_outlay"]}]))
            else:
                st.caption("The locked strategy uses the validation-selected model shown in Backtest.")
        st.subheader("Illustrative scenario")
        st.caption("A separate $1-or-$0 contract calculation. Share quantity uses your cash budget including assumed flat cost.")
        epoch = st.session_state.get(f"sandbox_{row['bout_id']}", 0)
        if st.button("Reset scenario", key=f"reset_{row['bout_id']}"):
            st.session_state[f"sandbox_{row['bout_id']}"] = epoch + 1
            st.rerun()
        seed = f"scenario_{row['bout_id']}_{epoch}"
        fields = st.columns(3)
        prob = fields[0].number_input("Win probability", min_value=0.0, max_value=1.0,
                                     value=float(row["model_pick"]) if side else 0.60, step=0.01, key=seed + "_prob")
        price = fields[1].number_input("Entry price per share", min_value=0.01, max_value=0.99,
                                      value=0.52, step=0.01, key=seed + "_price")
        fee = fields[2].number_input("Cost per share", min_value=0.0, max_value=0.50,
                                    value=float(run["config"]["cost_per_share"]), step=0.01, key=seed + "_cost")
        sandbox = cash_math(prob, price, fee, run["config"]["cash_budget"])
        st.markdown(f"**${sandbox['expected_net_per_share']:+.3f} expected net per share** · "
                    f"{sandbox['shares']:.2f} shares · {pct(sandbox['expected_return'], 2)} expected ROI.")
    if row.get("bout_url"):
        st.link_button("View original UFC bout record", row["bout_url"])
    if st.button("Prepare fight evidence"):
        evidence = exports.fight_evidence(row, run["bouts"], run["config"], run["manifest"], SNAPSHOT, explanation, decision)
        st.download_button("Download fight evidence", evidence,
                           f"{run['manifest']['run_id']}-{row['bout_id']}-evidence.zip", "application/zip", on_click="ignore")
    with st.expander("Prediction provenance"):
        st.json(exports.primitive({key: row.get(key) for key in ("bout_id", "event_id", "prediction_id", "model_id",
                                                               "feature_id", "cutoff_utc")}))


# Model factors


LABELS = {f"{key}_diff": label for key, (label, _) in FEATURE_INFO.items()} | {
    "rounds_context": "Scheduled rounds",
    "weight_limit_context": "Division weight limit",
    "missing_inputs": "Missing data",
    "stake_experience": "Experience-weighted stakes",
}

FACTORS = {
    "elo_diff": (
        "Fighter history",
        "Elo starts at 1,500 and updates after each earlier rated bout. Surprising results move it more.",
        "A win against a strong opponent can tell us more than a win against a weaker one.",
    ),
    "experience_diff": (
        "Fighter history",
        "The number of earlier UFC bouts in the archive for each fighter.",
        "The model can test whether having more UFC experience helps explain a matchup.",
    ),
    "record_diff": (
        "Fighter history",
        "Earlier UFC wins divided by rated bouts, with draws counting as half a win. One starting win and loss smooth small records.",
        "A 1–0 record and a 10–0 record carry different amounts of evidence.",
    ),
    "recent_diff": (
        "Fighter history",
        "Average result across up to five previous UFC bouts with a win, loss or draw.",
        "Recent results can reflect changes that a career average takes longer to show.",
    ),
    "inactivity_diff": (
        "Fighter history",
        "Days from a fighter’s last recorded UFC bout to the forecast cutoff.",
        "Layoffs give the model a way to account for time away, even when the reason for the break is unknown.",
    ),
    "sig_landed_rate_diff": (
        "Striking",
        "Significant strikes a fighter landed per minute in earlier UFC bouts.",
        "This tracks offensive volume independently of how long those fights lasted.",
    ),
    "sig_absorbed_rate_diff": (
        "Striking",
        "Significant strikes opponents landed on the fighter per minute in earlier UFC bouts.",
        "It adds a measure of how much offense the fighter allowed, alongside how much they produced.",
    ),
    "sig_accuracy_diff": (
        "Striking",
        "The share of significant strikes the fighter attempted that landed in earlier bouts.",
        "Two fighters can land the same number of strikes at very different rates of accuracy.",
    ),
    "sig_defense_diff": (
        "Striking",
        "The share of opponents’ significant strike attempts that failed to land in earlier bouts.",
        "It distinguishes how often opponents miss from how many strikes they attempt.",
    ),
    "td_rate_diff": (
        "Grappling",
        "Takedowns landed in earlier bouts, expressed per 15 minutes of recorded fight time.",
        "It helps the model account for how often a fighter changes where the fight takes place.",
    ),
    "td_accuracy_diff": (
        "Grappling",
        "The share of a fighter’s previous takedown attempts that succeeded.",
        "It captures how efficiently a fighter converts attempts, alongside their takedown volume.",
    ),
    "td_defense_diff": (
        "Grappling",
        "The share of opponents’ earlier takedown attempts that the fighter stopped.",
        "It gives the model a way to compare the fighters’ records of staying on their feet.",
    ),
    "sub_rate_diff": (
        "Grappling",
        "Recorded submission attempts in earlier bouts, expressed per 15 minutes of fight time.",
        "It records how often a fighter created submission attempts alongside other grappling stats.",
    ),
    "control_rate_diff": (
        "Grappling",
        "Minutes of recorded control in earlier UFC bouts per 15 minutes of recorded fight time.",
        "A takedown and sustained control capture different parts of a grappling performance.",
    ),
    "age_diff": (
        "Physical profile",
        "Age in years at the historical forecast cutoff, calculated from date of birth.",
        "Age can capture career-stage differences that experience and recent results miss.",
    ),
    "reach_diff": (
        "Physical profile",
        "The difference in the fighters’ listed reach, measured in inches.",
        "Reach gives the model a way to test whether an arm-length advantage adds information beyond striking stats.",
    ),
    "height_diff": (
        "Physical profile",
        "The difference in the fighters’ listed height, measured in inches.",
        "Height adds another measure of physical matchup. Fighters of the same height can have different reach.",
    ),
    "rounds_context": (
        "Fight context",
        "The number of rounds scheduled in the bout record. Both fighters share this input.",
        "A five-round bout gives the model a different setting from a three-round bout.",
    ),
    "weight_limit_context": (
        "Fight context",
        "The standard weight limit in pounds for the recorded division. Both fighters share this input.",
        "It gives the model context for comparisons across divisions with different typical fighter sizes.",
    ),
    "missing_inputs": (
        "Data handling",
        "The model flags missing inputs. It fills missing fighter differences with zero and missing fight context with training medians.",
        "This keeps a missing measurement distinguishable from a recorded tie or typical value.",
    ),
    "stake_experience": (
        "Paper bet sizing",
        "Set the stake using the smaller of the two fighters’ prior UFC bout counts with recorded stats. "
        f"The multiplier grows from 0.5× to 1.5× and stops increasing at {EXPERIENCE_FIGHTS_CAP} bouts.",
        "When both fighters have more documented history, the replay increases the stake on a pick that already qualifies.",
    ),
}


def select_factor(key, feature):
    st.session_state[key] = feature


def factors_page(run):
    model = run["metrics"]["protocol"]["primary_model"]
    inputs = run["model_cards"]["historical"][model]["features"]
    run_id = run["manifest"]["run_id"]
    factors = [field for field in FACTORS if field in inputs] + ["missing_inputs", "stake_experience"]
    page_heading("Factors", f"What the original {MODEL_LABELS[model].lower()} model measures and why we use each input.")

    key = f"factor_slide_{run_id}"
    requested = st.query_params.get("factor")
    if key not in st.session_state or st.session_state[key] not in factors:
        st.session_state[key] = requested if requested in factors else factors[0]
    selected = st.selectbox("Jump to a factor", factors, format_func=LABELS.__getitem__, key=key)
    if requested != selected:
        st.query_params["factor"] = selected
    group, measures, reason = FACTORS[selected]
    with st.container(key="factor-slide", border=True):
        st.caption(group)
        st.header(LABELS[selected])
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**What it measures**")
            st.write(measures)
        with right:
            st.markdown("**Why we chose it**")
            st.write(reason)

    position = factors.index(selected)
    previous, count, following = st.columns([2, 1, 2], vertical_alignment="center")
    previous.button("← Previous factor", on_click=select_factor, args=(key, factors[max(0, position - 1)]),
                    disabled=position == 0, width="stretch")
    count.caption(f"{position + 1} of {len(factors)}")
    following.button("Next factor →", on_click=select_factor, args=(key, factors[min(position + 1, len(factors) - 1)]),
                     disabled=position == len(factors) - 1, width="stretch")

    with st.expander("How the model uses the factors"):
        st.write("The forecast compares Fighter A minus Fighter B for each fighter-level input. "
                 "The model checks both fighter orders and calibrates the final win chance using earlier fights. "
                 "Experience weighting applies when the backtest sets the stake.")
        st.markdown(f"[How the model was built]({source_link(run, 'ufc_research/models.py')}) · "
                    f"[Original report and regression]({page_url('factors', run=run_id, study='original')})")
    st.markdown(f"[Backtest results]({page_url('results', run=run_id)}) · "
                f"[Further factor research and source audit]({page_url('factors', run=run_id, study='context')})")


# Original factor study and stake sizing


KELLY_SOURCE = "https://doi.org/10.1002/j.1538-7305.1956.tb03809.x"
METHOD_COLORS = ["#61778d", "#12675a", "#255d97", "#a72b39"]


@st.cache_data(show_spinner=False, max_entries=3)
def factor_study(_run, run_id):
    return run_factor_study(_run)


@st.cache_data(show_spinner=False, max_entries=12)
def reference_sizing(_run, run_id, **settings):
    primary = _run["metrics"]["protocol"]["primary_model"]
    predictions = _run["predictions"].loc[_run["predictions"]["model_type"].eq(primary)]
    return replay_sizing(predictions, _run["data"], _run["config"], **settings)


def factor_page(run):
    run_id = run["manifest"]["run_id"]
    page_heading("Factor research", "From the original UFC report to a regression trained on historical fights.")
    st.markdown(f"[Browse model factors]({page_url('factors', run=run_id)}) · "
                f"[See the latest model research]({page_url('factors', run=run_id, study='context')})")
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
    st.markdown(f"[Test staking rules on the original model]({page_url('results', view='sizing', run=run_id)})")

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
    st.markdown("**3. Choose the stake.** Experience weighting uses the smaller of the fighters’ prior UFC bout counts "
                "with recorded stats. EV weighting increases the stake with the edge. Fractional Kelly also accounts "
                "for the potential payoff at the entry price. Flat sizing uses one stake.")
    st.markdown("**4. Limit exposure.** Each rule uses the same qualifying positions and the same caps per fight and card. "
                "Each card has a fresh, fixed risk budget.")
    with st.expander("Show the sizing formulas"):
        st.code("all-in price = entry price + assumed cost\n"
                "EV per share = model win chance − all-in price\n"
                f"experience stake = flat stake × (0.5 + min(both fighters’ bout counts, {EXPERIENCE_FIGHTS_CAP}) ÷ {EXPERIENCE_FIGHTS_CAP})\n"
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
    st.markdown("Compare four stake rules on the original model’s paper picks.")
    st.caption("Experience weighting uses prior UFC bouts with recorded stats. A more documented matchup gets a larger stake.")
    win_floor = st.number_input("Minimum model win chance (%)", min_value=0.0, max_value=100.0,
                                value=DEFAULT_WIN_FLOOR * 100, step=1.0, width=270)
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
    settings = dict(capital=capital, flat_stake=flat, fraction=fraction, fight_limit=fight_cap / 100,
                    card_limit=card_cap / 100, threshold=threshold, entry_cost=fee)
    summary, ledger, line = reference_sizing(run, run_id, **settings, minimum_win_probability=win_floor / 100)
    eligible = ledger.loc[ledger["sizing_rule"].eq("Flat stake")]
    skipped = int(eligible["probability_floor_blocked"].sum())
    if win_floor:
        st.markdown(f"**{skipped:,} EV-qualified picks skipped** by the {win_floor:g}% win-chance floor.")
    else:
        st.markdown("**Win-chance floor is off.**")
    st.caption(f"{dollars(flat)} flat stake · {fraction:.2f}× Kelly · {fight_cap:g}% per-fight cap · "
               f"{card_cap:g}% per-card cap · {dollars(fee)}/share assumed cost.")
    labels = {"sizing_rule": "Sizing rule", "settled": "Settled", "initial_cash_outlay": "Settled stake",
              "net_profit": "Net P&L", "estimate": "Net ROI", "max_cash_drawdown": "Worst cash drawdown"}
    table = summary[list(labels)].rename(columns=labels)
    no_floor = summary
    if skipped:
        no_floor, _, _ = reference_sizing(run, run_id, **settings, minimum_win_probability=0.0)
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
        chosen = st.selectbox("Sizing rule to inspect", list(SIZING_RULES), index=SIZING_RULES.index(EXPERIENCE_RULE))
        chosen_rows = ledger.loc[ledger["sizing_rule"].eq(chosen)]
        show_skipped = st.checkbox("Show picks skipped by the win-chance floor")
        row_filter = chosen_rows["probability_floor_blocked"] if show_skipped else chosen_rows["decision"].eq("POSITION")
        settlement = chosen_rows.loc[row_filter].copy()
        settlement["Fight"] = settlement["fighter_a"] + " vs " + settlement["fighter_b"]
        columns = {"fight_date": "Fight date", "Fight": "Fight", "selected_fighter": "Paper side",
                   "selected_probability": "Model win chance", "entry_price": "Price/share",
                   "edge_after_cost": "EV/share", "budget": "Stake", "net_profit": "Net P&L"}
        if chosen == EXPERIENCE_RULE:
            columns.update(a_stat_bouts="First fighter’s prior bouts with stats",
                           b_stat_bouts="Second fighter’s prior bouts with stats",
                           experience_multiplier="Stake multiplier")
        if show_skipped and settlement.empty:
            st.info("The current win-chance floor skipped no picks.")
        display_table(settlement[list(columns)].rename(columns=columns), height=345, column_config={
            "Model win chance": st.column_config.NumberColumn(format="percent"),
            **{field: st.column_config.NumberColumn(format="dollar")
               for field in ("Price/share", "EV/share", "Stake", "Net P&L")},
        })
        download_csv("Download stakes and settlements", ledger, f"{run_id}-sizing-ledger.csv")


# Additional model comparisons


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
    st.markdown(f"[Browse the original model’s factors]({page_url('factors', run=run['manifest']['run_id'])})")
    try:
        result = get_upgrade(run)
    except ValueError as error:
        st.info(f"This historical run could not support the additional model. {error}")
        return
    common = result["test"].loc[result["test"]["common_test"]]
    final = result["scores"].loc[result["scores"]["sample"].eq("All dates")].set_index("model")
    factor_overview(result, run["manifest"]["run_id"])
    for col, name in zip(st.columns(3), (STATS, REFERENCE_MODEL, MARKET_MODEL)):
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
    st.markdown(f"[Compare staking rules on the original model]({page_url('results', run=run['manifest']['run_id'], view='sizing')})")


def show_calibration(test, sample, forecasts_to_plot=(STATS, REFERENCE_MODEL, MARKET_MODEL)):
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
             f"Reference {pct(row[REFERENCE_MODEL], 2)} · Market {pct(row[MARKET_MODEL], 2)}")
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


# Pre-fight context research


CONTEXT_LABELS = FACTOR_LABELS | RECORD_TERMS | VENUE_TERMS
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
    st.markdown(f"[Browse the original model’s factors]({page_url('factors', run=run_id)})")
    scores = result["scores"].set_index("forecast")
    common = result["comparison"].loc[result["comparison"]["common_test"]]
    show_overview(result, len(common))
    for col, name in zip(st.columns(3), (REFERENCE_MODEL, CONTEXT, MARKET_MODEL)):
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
            inputs = result["input_rows"][[col for col in result["input_rows"] if col == "bout_id" or col in CONTEXT_LABELS]]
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
    paired = result["paired_market"].loc[result["paired_market"]["metric"].eq("Winner accuracy")].iloc[0]
    if pd.notna(paired["ci_low"]):
        st.caption(f"Context regression versus Polymarket · {100 * paired['estimate']:+.2f} pp in winner accuracy "
                   f"(card-bootstrap 95% interval {100 * paired['ci_low']:+.2f} to {100 * paired['ci_high']:+.2f} pp).")
    with st.expander("Probability calibration"):
        show_calibration(result["comparison"], "All dates", (REFERENCE_MODEL, CONTEXT, MARKET_MODEL))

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
        st.markdown(f"[MMA forecasts and expected value]({MMA_FORECASTS}) · [Kelly's sizing paper]({KELLY}) · "
                    f"[Baker and McHale on forecast uncertainty]({KELLY_UNCERTAINTY})")
    st.markdown(f"[See experience-weighted stakes on the original model]("
                f"{page_url('results', run=run['manifest']['run_id'], view='sizing')})")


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
        terms = result["weights"].assign(label=result["weights"]["factor"].map(CONTEXT_LABELS))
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
             f"Original model {pct(fight[REFERENCE_MODEL], 2)} · Polymarket {pct(fight[MARKET_MODEL], 2)}")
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
        weights["factor"] = weights["factor"].map(CONTEXT_LABELS)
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


# Backtest and how it works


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
            st.link_button("Original paper records", f"{SOURCE_URL}/blob/archive/seed_prediction_log.csv")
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
        ("Backtest", "backtest.jpg", "Compare the full run with each year. The chart shown is the 2026 period."),
        ("Calibration", "calibration.jpg", "Compare predicted odds with how often the picks actually won."),
        ("Regression", "regression.jpg", "See the fitted weights and download the full coefficient table."),
        ("Factors", "factors.jpg", "Read what each original model input measures and why it is included."),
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


# Run controls and research downloads


SUBMISSION_STEM = "Cohen Matthew Cherwin Oliver Project"


def local_operator():
    """Only an explicit operator process bound to loopback may persist runs."""
    return os.getenv("UFC_RESEARCH_OPERATOR") == "1" and st.get_option("server.address") in ("127.0.0.1", "::1")


def job_reports():
    records = []
    jobs = runs.OPERATIONS / "jobs"
    for path in sorted(jobs.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)[:12]:
        job = json.loads(path.read_text())
        if job["status"] == "running":
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    job["status"] = "interrupted"
        records.append(job)
    return records


def run_page(run, folder, models):
    page_heading("Run analysis", "Validate the frozen inputs or start an isolated local analysis using saved public records.")
    snapshot = json.loads((sources.SNAPSHOT / "manifest.json").read_text())
    st.caption(f"Snapshot {snapshot['snapshot_id']} · {len(snapshot['files'])} inputs · "
               f"{run['metrics']['counts']['unique_ufc_bouts']:,} archived UFC bouts.")
    if st.button("Validate source snapshot"):
        with st.status("Checking frozen input hashes…", expanded=True) as status:
            try:
                manifest = sources.validate_snapshot(sources.SNAPSHOT)
                st.session_state["snapshot_validation"] = f"Verified {len(manifest['files'])} files for {manifest['snapshot_id']}."
                status.update(label="Source snapshot validated", state="complete")
            except (ValueError, OSError) as error:
                st.session_state["snapshot_validation"] = str(error)
                status.update(label="Source snapshot failed validation", state="error")
    if "snapshot_validation" in st.session_state:
        st.write(st.session_state["snapshot_validation"])
    st.subheader("Bounded local operations")
    enabled = local_operator()
    if not enabled:
        st.info("Shared view. Enable local operator controls by starting a loopback-only server with the command below.")
        st.code("UFC_RESEARCH_OPERATOR=1 python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501",
                language="bash")
    jobs = ["Match markets and bouts", "Build historical features", "Prepare chronological splits",
            "Train and evaluate model set", "Run research pipeline", "Generate current forecasts",
            "Export selected research run"]
    with st.form("operator_job"):
        operation = st.selectbox("Operation", jobs)
        st.caption("The full pipeline reads the frozen inputs and produces a separate, checksummed run. "
                   "An identical completed exploratory configuration reuses existing artifacts.")
        config = run["config"].copy()
        costs = st.number_input("Exploratory entry friction per share", 0.0, 0.50, float(config["cost_per_share"]), 0.01)
        execute = st.form_submit_button("Start operation", disabled=not enabled)
    if execute:
        config.update(cost_per_share=costs, name="Local operator scenario")
        with st.status("Running " + operation.lower() + "…", expanded=True) as status:
            try:
                manifest = sources.validate_snapshot(sources.SNAPSHOT)
                st.write(f"Validated {len(manifest['files'])} input hashes.")
                if operation in (jobs[3], jobs[4]):
                    output = runs.run_research(sources.SNAPSHOT, config, run_root=runs.OPERATIONS / "runs",
                                               report=lambda name, count, elapsed: st.write(
                                                   f"{elapsed:.2f}s · {name}" + (f" · {count:,} records" if count else "")))
                    st.session_state["operation_result"] = (f"Completed run {output.name}. Select it in the sidebar.", None, None)
                elif operation == jobs[5]:
                    cards = live.upcoming_cards(now_utc())
                    if not cards:
                        raise ValueError("SOURCE_UNAVAILABLE: no official upcoming card with a start time")
                    batch = live.forecast_upcoming(cards[0], run["bouts"], sources.SNAPSHOT, models["current"],
                                                   run["model_cards"]["current"], now_utc())
                    st.session_state["operation_result"] = (f"Calculated {int(batch['probability_a'].notna().sum())} "
                        f"forecasts across {len(batch)} bouts on {cards[0]['event']}.",
                        exports.csv_bytes(batch), "current-forecasts.csv")
                elif operation == jobs[6]:
                    payload = exports.reproduction_bundle(sources.SNAPSHOT, folder)
                    st.session_state["operation_result"] = (f"Packaged {folder.name}.",
                                                           payload, f"{folder.name}-reproduction.zip")
                else:
                    bouts, fighters, _ = data.read_bouts(sources.SNAPSHOT)
                    if operation == jobs[0]:
                        market, _ = data.inventory(sources.SNAPSHOT)
                        output = data.match_markets(market, bouts)
                        count = int(output["status"].eq("verified").sum())
                        summary = f"Verified {count:,} market records from {len(output):,} reviewed markets."
                    else:
                        output = features.build_features(bouts, fighters, min_prior=config["min_prior_bouts_each"])
                        summary = f"Reconstructed {len(output):,} frozen feature rows."
                        if operation == jobs[2]:
                            output = runs.create_splits(bouts.drop(columns="cutoff_utc").merge(
                                output, on="bout_id", validate="one_to_one"), config)
                            summary = f"Prepared {len(output):,} nonoverlapping bout split assignments."
                    st.session_state["operation_result"] = (summary, exports.csv_bytes(output), "operator-output.csv")
                status.update(label="Operation completed", state="complete")
            except (OSError, ValueError, KeyError) as error:
                st.session_state["operation_result"] = (str(error), None, None)
                status.update(label="Operation requires attention", state="error")
    if "operation_result" in st.session_state:
        label, payload, filename = st.session_state["operation_result"]
        st.write(label)
        if payload is not None:
            st.download_button("Download operation output", payload, filename, on_click="ignore")
    if enabled:
        st.subheader("Persisted pipeline jobs")
        for job in job_reports():
            with st.expander(f"{job['job_id']} · {job['status']} · {job['elapsed_seconds']:.2f}s"):
                display_table(pd.DataFrame(job["stages"]))
                if job["error"]:
                    st.error(job["error"])
                if job["status"] == "interrupted":
                    st.caption("Submit the same operation and settings to restart from frozen inputs.")


def data_page(run, folder):
    page_heading("Data & downloads", "Review the frozen data trail and take the reproducible evidence with you.")
    metrics = run["metrics"]
    counts = metrics["counts"]
    funnel = [
        ("Polymarket event objects", counts["gamma_events"]),
        ("Unique Gamma markets", counts["unique_markets"]),
        ("Intended winner candidates", counts["winner_candidates"]),
        ("Dated candidate keys", counts["dated_candidate_keys"]),
        ("Verified distinct UFC bouts with a market", counts["verified_market_bouts"]),
        ("Verified bouts with paired eligible quotes", counts["paired_quote_bouts"]),
        ("Paired eligible quotes and historical features", counts["paired_price_bouts_with_eligible_features"]),
        ("Common final forecast test", metrics["test"]["common_bouts"]),
        ("Selected simulated positions", metrics["economic"]["positions"]),
    ]
    display_table(pd.DataFrame(funnel, columns=["Stage", "Records"]), height=356)
    st.caption(f"{counts['ufc_cards']} UFCStats cards and {counts['unique_ufc_bouts']:,} unique UFCStats bouts support "
               f"the underlying archive. The market inventory is a UFC-tag query. V2 history returned "
               f"{counts['history_requests']:,} outcome requests, with {counts['history_request_errors']:,} HTTP request errors.")
    audit_tab, dictionary_tab, exports_tab = st.tabs(["Matching & quote review", "Data dictionary", "Reproduction downloads"])
    with audit_tab:
        with st.spinner("Reading frozen market review…"):
            audit = audit_table(str(folder), reference_manifest(folder))
        choices = ["Winner candidates", "Verified", "Needs review", "All markets"]
        filter_by = st.selectbox("Audit view", choices)
        text = st.text_input("Search market question, ID or reason")
        if filter_by == choices[0]:
            audit = audit[audit["winner_candidate"]]
        elif filter_by == choices[1]:
            audit = audit[audit["status"].eq("verified")]
        elif filter_by == choices[2]:
            audit = audit[audit["status"].eq("review")]
        if text:
            combined = (audit["question"].fillna("") + " " + audit["market_id"].fillna("") + " " + audit["reason"].fillna(""))
            audit = audit[combined.str.contains(text, regex=False, case=False)]
        st.caption(f"{len(audit):,} rows in this audit view.")
        fields = ["market_id", "question", "status", "reason", "matched_date_hints", "quote_status",
                  "age_hours_a", "age_hours_b", "market_url"]
        display_table(audit[fields], height=380,
                      column_config={"market_url": st.column_config.LinkColumn("Source contract")})
        download_csv("Download filtered audit", audit, f"{folder.name}-filtered-market-audit.csv")
    with dictionary_tab:
        display_table(run["dictionary"], height=430)
        download_csv("Download dictionary", run["dictionary"], f"{folder.name}-data-dictionary.csv")
        rollup = run["data"].groupby("feature_status", dropna=False).size().rename("Bouts").reset_index()
        display_table(rollup)
    with exports_tab:
        st.markdown(f"**Reference and run provenance** · `{folder.name}`")
        st.code("python -m pip install -r requirements.txt\npython research_cli.py validate\n"
                "python research_cli.py run\npython -m streamlit run app.py --server.port=8501", language="bash")
        st.caption(f"Built with Python {run['manifest']['python_version']}. "
                   "Run manifests contain the source version, file hashes, feature schema, and dependency versions.")
        options = {
            "Combined historical market/price review": "combined_market_prices.csv.gz",
            "Verified bout-level analysis data": "bout_analysis.csv.gz",
            "Historical features": "features.csv.gz", "Chronological split manifest": "splits.csv.gz",
            "Predictions": "predictions.csv.gz", "Position ledger": "ledger.csv", "Forecast scores": "forecast_scores.csv",
            "Robustness scenarios": "robustness.csv", "Metrics and counts": "metrics.json",
            "Model cards": "model_cards.json", "Run configuration": "config.json", "Run manifest and checksums": "manifest.json",
        }
        pick = st.selectbox("Download artifact", list(options))
        artifact = folder / options[pick]
        st.download_button(f"Download {pick.lower()}", artifact.read_bytes(), f"{folder.name}-{artifact.name}",
                           on_click="ignore")
        if st.button("Prepare source and reproduction package"):
            with st.spinner("Packing the trusted code, snapshot and selected run…"):
                payload = exports.reproduction_bundle(sources.SNAPSHOT, folder)
            st.download_button("Download source and reproduction package", payload, f"{folder.name}-reproduction.zip",
                               "application/zip", on_click="ignore")
        submission_root = sources.ROOT / "research" / "deliverables"
        deliverables = {"Research notebook": ".ipynb", "PowerPoint": ".pptx", "PDF": ".pdf"}
        for label, suffix in deliverables.items():
            file = submission_root / (SUBMISSION_STEM + suffix)
            if file.is_file() and run["manifest"]["mode"] == "REFERENCE_RESEARCH":
                st.download_button("Download " + label, file.read_bytes(), file.name, on_click="ignore")
    with st.expander("Snapshot identities and checksums"):
        st.json(json.loads((sources.SNAPSHOT / "manifest.json").read_text()))
        st.json(run["manifest"])


# Streamlit entry point


def reset_factor_subpage():
    if "study" in st.query_params:
        del st.query_params["study"]


def main():
    st.set_page_config(page_title="UFC Edge Research", layout="wide", initial_sidebar_state="auto")
    design()
    selector = runs.REFERENCE / "reference.json"
    try:
        reference = json.loads(selector.read_text())["run_id"]
        choices = {reference: runs.REFERENCE / reference}
        if local_operator():
            choices.update({path.name: path for path in (runs.OPERATIONS / "runs").glob("ufc-*")
                            if (path / "manifest.json").is_file()})
        requested = st.query_params.get("run", reference)
        with st.sidebar:
            st.title("UFC Edge Research")
            st.caption("Matthew Cohen & Oliver Cherwin")
            pending = st.session_state.pop("_next_page", None)
            if pending in NAV:
                st.session_state["navigation"] = pending
            if "navigation" not in st.session_state:
                incoming = st.query_params.get("page", "events")
                if incoming == "upgrade":
                    incoming = "factors"
                st.session_state["navigation"] = incoming if incoming in NAV else "events"
            elif st.session_state["navigation"] == "upgrade":
                st.session_state["navigation"] = "factors"
            page = st.radio("Pages", list(NAV), format_func=NAV.get, key="navigation", label_visibility="collapsed",
                            on_change=reset_factor_subpage)
            selected_run = (st.selectbox("Research run", list(choices), index=list(choices).index(requested)
                                         if requested in choices else 0, key="research_run")
                            if len(choices) > 1 else reference)

        folder = choices[selected_run]
        manifest_hash = reference_manifest(folder)
        with st.spinner("Loading the checksummed research run…"):
            run = read_run(str(folder), manifest_hash)
            models = read_models(str(folder), manifest_hash)
        snapshot = json.loads((sources.SNAPSHOT / "manifest.json").read_text())
        if snapshot["snapshot_id"] != run["manifest"]["snapshot_id"]:
            raise ValueError("INCOMPATIBLE_ARTIFACT: run and packaged source snapshot differ")
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Research run could not be loaded. {error}")
        st.code("python research_cli.py validate\npython research_cli.py run --out research/runs --reference")
        return
    for key, value in (("page", page), ("run", selected_run)):
        if st.query_params.get(key) != value:
            st.query_params[key] = value
    with st.sidebar:
        with st.expander("Research run & sources"):
            st.caption(run["manifest"]["mode"].replace("_", " ").title())
            st.write(run["manifest"]["run_id"])
            st.write(run["manifest"]["snapshot_id"])
            st.write(run["manifest"]["config_hash"])
    if page == "events":
        event_page(run, models)
    elif page == "fight":
        fight_page(run, models)
    elif page == "results":
        results_page(run, models)
    elif page == "factors":
        research_view = st.query_params.get("study")
        if research_view == "original":
            factor_page(run)
        elif research_view == "tuned":
            upgrade_page(run)
        elif research_view == "context":
            context_page(run)
        else:
            factors_page(run)
    elif page == "run":
        run_page(run, folder, models)
    elif page == "about":
        about_page(run)
    else:
        data_page(run, folder)


if __name__ == "__main__":
    main()
