"""Generate the worked example and its exact model/math evidence from the frozen run."""

import json

import pandas as pd

from ufc_research import exports, features, models, runs, sources


def main():
    run_id = json.loads((runs.REFERENCE / "reference.json").read_text())["run_id"]
    folder = runs.REFERENCE / run_id
    run = runs.load_run(folder)
    primary = run["metrics"]["protocol"]["primary_model"]
    saved = run["predictions"].loc[run["predictions"]["model_type"].eq(primary) & run["predictions"]["common_test"]]
    saved = saved.sort_values(["fight_date", "bout_id"])
    forecast = saved.iloc[0].to_dict()
    bout = run["data"][run["data"]["bout_id"].eq(forecast["bout_id"])].iloc[0].to_dict()
    bout.update(forecast)
    packet = runs.load_models(folder, run["manifest"])["historical"][primary]
    explanation = models.explain_prediction(packet, bout)
    ledger = run["ledger"].set_index("bout_id", drop=False)
    decision = ledger.loc[bout["bout_id"]].to_dict()
    side = "a" if bout["probability_a"] >= 0.5 else "b"
    p = bout[f"probability_{side}"]
    m = bout["market_probability_a"] if side == "a" else 1 - bout["market_probability_a"]
    gap = 100 * (p - m)
    m_brier = (bout["y"] - bout["market_probability_a"]) ** 2
    model_brier = (bout["y"] - bout["probability_a"]) ** 2
    histories = {side: features.earlier_bouts(run["bouts"], bout[f"fighter_{side}_id"], bout["cutoff_utc"])
                 for side in ("a", "b")}
    win_prob = bout["probability_a"]
    assert abs(explanation["calibrated_probability_a"] - win_prob) < 1e-12
    assert len(histories["a"]) == bout["a_experience"] and len(histories["b"]) == bout["b_experience"]
    for key, table in histories.items():
        outcomes = table["y"].where(table["fighter_a_id"].eq(bout[f"fighter_{key}_id"]), 1 - table["y"])
        outcomes = outcomes.mask(table["result_status"].eq("draw"), 0.5).dropna()
        assert abs((outcomes.sum() + 1) / (len(outcomes) + 2) - bout[f"{key}_record"]) < 1e-12

    doc = sources.ROOT / "docs"
    doc.mkdir(exist_ok=True)
    saved_quote_ids = {bout["quote_raw_id_a"], bout["quote_raw_id_b"]}
    source_quotes = [{k: v for k, v in record.items() if k != "body"} for record in
                     sources.read_records(sources.SNAPSHOT / "history.jsonl.gz") if record["request_id"] in saved_quote_ids]
    position_example = decision
    if decision["settlement_status"] != "settled":
        position_example = ledger[ledger["settlement_status"].eq("settled")].reset_index(drop=True).sort_values(
            ["fight_date", "bout_id"]).iloc[0].to_dict()
    case = {"run_id": run_id, "bout": bout, "calculation": explanation, "decision": decision,
            "pick_side": side, "pick_gap_pp": gap, "pick_probability_model": p, "pick_market_proxy": m,
            "brier_contribution": {"model": model_brier, "market": m_brier, "gain": m_brier - model_brier},
            "model_card": run["model_cards"]["historical"][primary], "quote_requests": source_quotes,
            "first_settled_example": position_example,
            "recent_source_bouts": {key: table[["bout_id", "fight_date", "available_at", "bout_url", "winner",
                                                       "result_status"]].head(5).to_dict("records")
                                    for key, table in histories.items()}}
    (doc / "worked_example.json").write_bytes(exports.json_bytes(case))

    lines = [
        "# Worked example", "",
        f"**{bout['fighter_a']} vs. {bout['fighter_b']}** · {bout['event']} · {bout['fight_date']}", "",
        "The example is the earliest eligible common-test forecast, with UFCStats bout ID as the tie-break.",
        f"[Open this exact prediction](http://127.0.0.1:8501/?page=fight&run={run_id}&mode=historical"
        f"&event={bout['event_id']}&bout={bout['bout_id']}&model={primary}).", "",
        f"- Research run `{run_id}`; UFCStats bout `{bout['bout_id']}`; card `{bout['event_id']}`.",
        f"- Model `{forecast['model_id']}`; prediction `{forecast['prediction_id']}`; feature `{bout['feature_id']}`.",
        f"- Cutoff `{bout['cutoff_utc']}`. The archive uses midnight UTC the day before the card.",
        f"- Source links [UFCStats bout]({bout['bout_url']}), [UFCStats card]({bout['event_url']}), "
        f"[Polymarket contract]({bout['market_url']}).", "",
        "## Earlier-bout arithmetic", "",
    ]
    for key in ("a", "b"):
        athlete = bout[f"fighter_{key}"]
        outcomes = histories[key].head(5)
        links = "; ".join(f"[{item.fight_date}]({item.bout_url}) {item.winner or item.result_status}"
                           for item in outcomes.itertuples())
        lines.extend([
            f"**{athlete}.** {int(bout[f'{key}_experience'])} prior UFCStats appearances were available. "
            f"Latest available timestamp `{bout[f'{key}_latest_available_at']}`. Recent sources {links}.", "",
            f"The smoothed record uses ({bout[f'{key}_win_credit']:g} win credits + 1) / "
            f"({bout[f'{key}_rated_outcomes']:g} rated outcomes + 2) = {bout[f'{key}_record']:.6f}. "
            f"The recent form is {bout[f'{key}_recent']:.6f} across the last five rated outcomes "
            "(win = 1, draw = 0.5, loss = 0).", "",
        ])
    lines += ["## Saved vector and probability", "",
              "Input order below matches the artifact. Missing signed differences take 0 with a missingness flag. "
              "Missing shared context uses the training median and a flag.", "",
              "| Input | A | B | Model input | Units |", "| --- | ---: | ---: | ---: | --- |"]
    fmt = lambda value: "missing" if pd.isna(value) else f"{value:.7g}"
    for key, (label, units) in features.FEATURE_INFO.items():
        lines.append(f"| {label} | {fmt(bout[f'a_{key}'])} | {fmt(bout[f'b_{key}'])} | "
                     f"{fmt(bout[f'{key}_diff'])} | {units} |")
    for key, units in zip(features.CONTEXT_FEATURES, ("rounds", "lb")):
        lines.append(f"| {key} |  |  | {fmt(bout[key])} | {units} |")
    card = case["model_card"]
    lines += ["", f"Estimator training {card['training_dates'][0]} to {card['training_dates'][1]}; "
              f"calibration {card['calibration_dates'][0]} to {card['calibration_dates'][1]}.",
              "", f"A-orientation estimator probability {explanation['direct_probability_a']:.8f}. "
              f"Reversed B probability {explanation['reversed_probability_b']:.8f}. Averaging A with "
              f"one minus B gives {explanation['raw_symmetric_probability_a']:.8f}. "
              f"Raw A log-odds {explanation['raw_log_odds_a']:.8f} times the calibration slope "
              f"{explanation['calibration_slope']:.8f} goes into the sigmoid, yielding {win_prob:.8f}.", ""]
    if "logistic_inputs" in explanation:
        terms = sorted(explanation["logistic_inputs"], key=lambda row: abs(row["log_odds_contribution"]), reverse=True)
        total = sum(t["log_odds_contribution"] for t in terms) + explanation["logistic_intercept"]
        lines += [f"The fitted A-orientation score is {total:.8f} log-odds, including "
                  f"intercept {explanation['logistic_intercept']:.8f}. The exact transformed columns, "
                  "coefficients and log-odds contributions are in `worked_example.json`. "
                  "The largest transformed terms for this orientation follow.", "",
                  "| Input | Transformed value | Coefficient | Contribution |", "| --- | ---: | ---: | ---: |"]
        lines += [f"| {t['feature']} | {t['transformed_x']:.6f} | {t['coefficient']:.6f} | "
                  f"{t['log_odds_contribution']:.6f} |" for t in terms[:5]]
    lines += ["", "## Compare and settle", "",
              f"Polymarket market `{bout['market_id']}`, condition `{bout['condition_id']}`.", ""]
    for key in ("a", "b"):
        lines.append(f"- {bout[f'label_{key}']} token `{bout[f'token_{key}']}`: "
                     f"${bout[f'price_{key}']:.4f} indicative, observed {bout[f'observed_{key}']} "
                     f"(bucket {bout[f'resolution_seconds_{key}']:g}s, age {bout[f'age_hours_{key}']:.2f}h), "
                     f"fetched {bout[f'fetched_{key}']}, raw ID `{bout[f'quote_raw_id_{key}']}`.")
    lines += ["", f"The displayed pick is **{bout[f'fighter_{side}']}**. The normalized paired market comparator is "
              f"{m:.8f}. The model probability is {p:.8f}. Model minus market is **{gap:+.4f} points**.",
              "", f"The locked rule at ${decision['cost_per_share']:.2f}/share friction and "
              f"${decision['threshold']:.2f}/share threshold returned **{decision['decision']}**. "
              f"Reason: {decision['decision_reason']}. The selected side before threshold was {decision['selected_fighter']}, "
              f"with ${decision['edge_after_cost']:.4f}/share after assumed cost.", ""]
    for item in [position_example]:
        if item["bout_id"] != bout["bout_id"]:
            lines += [f"The earliest settled example uses {item['fighter_a']} vs. {item['fighter_b']} "
                      f"(`{item['bout_id']}`).", ""]
        lines += [f"${item['budget']:.2f} / (${item['entry_price']:.4f} + ${item['cost_per_share']:.2f}) "
                  f"buys {item['shares']:.6f} shares. Observed settlement pays ${item['payout_per_share']:.2f}/share. "
                  f"Gross P&L is ${item['gross_profit']:.4f}; entry friction ${item['entry_fees']:.4f}; "
                  f"net P&L ${item['net_profit']:.4f}; cash outlay ${item['initial_cash_outlay']:.2f}. "
                  f"See decision `{item['decision_id']}` in the ledger.", ""]
    lines += [f"This bout contributes {model_brier:.8f} to the model's mean Brier error and {m_brier:.8f} to "
              f"the market's mean; its paired Brier improvement is {m_brier-model_brier:+.8f}. "
              "Use the exact saved prediction ID in `predictions.csv.gz` and the decision ID in `ledger.csv`.", ""]
    (doc / "WORKED_EXAMPLE.md").write_text("\n".join(lines))
    print(f"{run_id}: {bout['fight_date']} {bout['fighter_a']} vs. {bout['fighter_b']}; {decision['decision']}; gap {gap:+.4f} pp")


if __name__ == "__main__":
    main()
