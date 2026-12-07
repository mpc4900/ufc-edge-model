"""Present archived card order, official results, and saved decisions."""

from html import escape

import pandas as pd
import streamlit as st

from ui.shared import dollars, page_url, pct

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
