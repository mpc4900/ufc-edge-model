"""Event navigation, current quotes and per-fight model evidence."""

import numpy as np
import pandas as pd
import streamlit as st

from ufc_research import exports, live
from ufc_research.features import CONTEXT_FEATURES, FEATURE_INFO, earlier_bouts
from ufc_research.finance import cash_math
from ufc_research.models import MODEL_LABELS, explain_prediction
from ufc_research.sources import SNAPSHOT
from ui import scoreboard
from ui.shared import (MARKET, display_table, download_csv, eastern, navigate, page_heading, pct, pp,
                       persisted_choice, persist_choice, source_link)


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
    order = scoreboard.card_order(SNAPSHOT / "ufc_fight_results.csv.gz", run["manifest"]["snapshot_id"])
    return scoreboard.add_archived_results(frame, order, run["ledger"])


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
        st.html(scoreboard.main_event(headliner.iloc[0], run_id, option, current))
        if current and st.button("View main event breakdown", key="open_current_main"):
            navigate("fight", bout=headliner.iloc[0]["bout_id"], event=event, mode="current")

    scoreboard.render_card_pnl(run["ledger"], event, current)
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
    scoreboard.render_scoreboard(rendered, run_id, option, current)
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
    if not current and st.button("See how we fit the regressions"):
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
    st.html(scoreboard.main_event(row, run["manifest"]["run_id"], card["model_type"], current,
                                 label="Matchup", link=False))
    side = row["pick_side"]
    if side:
        verdict = scoreboard.pick_verdict(row)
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
