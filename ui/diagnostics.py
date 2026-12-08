"""Read-only summaries of saved forecasts and the earlier paper ledger."""

import json

import pandas as pd

from ufc_research.features import FEATURE_INFO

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
