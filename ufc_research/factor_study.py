"""Fit report-inspired fighter factors on the frozen chronological splits."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ufc_research.models import create_splits, development_blocks

REPORT_URL = "https://www.stat.cmu.edu/capstoneresearch/fall2024/315files_f24/team11.html"
REPORT_TITLE = "Exploring Patterns and Predictors in UFC Fight Outcomes"
REPORT_FACTORS = ("reach_diff", "height_diff", "sig_landed_rate_diff", "sig_absorbed_rate_diff",
                  "sig_accuracy_diff", "sig_defense_diff")
FORM_FACTORS = ("elo_diff", "record_diff", "recent_diff", "experience_diff", "inactivity_diff",
                "age_diff", "td_rate_diff", "td_defense_diff", "control_rate_diff")
FEATURE_SETS = {
    "Elo only": ("elo_diff",),
    "Report factors": REPORT_FACTORS,
    "Historical form": FORM_FACTORS,
    "Combined without reach": tuple(term for term in FORM_FACTORS + REPORT_FACTORS if term != "reach_diff"),
    "Combined": FORM_FACTORS + REPORT_FACTORS,
}
REGULARIZATION = 0.5


def fit_ridge(training, terms, regularization):
    """Fit an intercept-free logistic regression on mirrored fighter differences."""
    features = training[list(terms)].to_numpy()
    outcomes = training["y"].astype(int).to_numpy()
    pipe = make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True),
        StandardScaler(with_mean=False),
        LogisticRegression(C=regularization, fit_intercept=False, max_iter=1000),
    )
    pipe.fit(np.concatenate([features, -features]), np.r_[outcomes, 1 - outcomes])
    return pipe


def fit_logit(training, calibration, terms):
    """Fit mirrored fighter differences and use a later block to calibrate them."""
    pipe = fit_ridge(training, terms, REGULARIZATION)
    # An intercept-free regression makes an A/B swap complement the probability.
    cal_score = pipe.decision_function(calibration[list(terms)].to_numpy())
    cal_targets = calibration["y"].astype(int).to_numpy()
    mapper = LogisticRegression(C=1e6, fit_intercept=False)
    mapper.fit(np.r_[cal_score, -cal_score].reshape(-1, 1), np.r_[cal_targets, 1 - cal_targets])
    return pipe, float(mapper.coef_[0, 0])


def predict_logit(pipe, terms, slope, frame):
    score = pipe.decision_function(frame[list(terms)].to_numpy())
    return expit(score * slope)


def score_predictions(outcomes, probability):
    return {
        "fights": len(outcomes),
        "correct": int(np.sum((probability >= 0.5) == outcomes)),
        "accuracy": np.mean((probability >= 0.5) == outcomes),
        "brier": np.mean((probability - outcomes) ** 2),
        "log_loss": log_loss(outcomes, probability, labels=[0, 1]),
    }


def run_factor_study(run):
    """Choose a feature set using earlier fights, then score the shared final test."""
    config, data = run["config"], run["data"]
    blocks = development_blocks(data, create_splits(data, config))
    blocks = {name: part.sort_values("bout_id") for name, part in blocks.items()}
    train, cal, development = (blocks[name] for name in ("train", "calibration", "selection"))
    reference = run["predictions"].loc[
        run["predictions"]["model_type"].eq("logistic") & run["predictions"]["partition"].eq("test")
    ].copy()
    common = reference["common_test"].to_numpy(dtype=bool)
    inputs = data.set_index("bout_id").loc[reference["bout_id"]]
    test_outcomes = reference.loc[common, "y"].astype(int).to_numpy()
    dev_scores, artifacts = {}, {}
    for name, terms in FEATURE_SETS.items():
        pipe, slope = fit_logit(train, cal, terms)
        artifacts[name] = (pipe, slope, terms)
        dev_probability = predict_logit(pipe, terms, slope, development)
        dev_scores[name] = score_predictions(development["y"].astype(int).to_numpy(), dev_probability)

    # Development winners are chosen before any final-test scores are computed.
    selected = min(dev_scores, key=lambda name: (-dev_scores[name]["accuracy"], dev_scores[name]["log_loss"]))
    rows, coefficients, final_forecasts, candidate_forecasts = [], {}, None, {}
    for name, (pipe, slope, terms) in artifacts.items():
        probability = predict_logit(pipe, terms, slope, inputs)
        candidate_forecasts[name] = probability
        scored = score_predictions(test_outcomes, probability[common])
        rows.append({"model": name, "development_accuracy": dev_scores[name]["accuracy"],
                     "development_log_loss": dev_scores[name]["log_loss"], **scored})
        weights = pipe.named_steps["logisticregression"].coef_[0] * slope
        scales = pipe.named_steps["standardscaler"].scale_
        coefficients[name] = pd.DataFrame(
            {"feature": terms, "log_odds_per_std": weights, "training_scale": scales}
        ).sort_values("log_odds_per_std", key=lambda term: term.abs(), ascending=False)
        if name == selected:
            final_forecasts = reference.assign(
                probability_a=probability, probability_b=1 - probability,
                raw_probability_a=expit(pipe.decision_function(inputs[list(terms)].to_numpy())),
                model_type="factor_study", model_id=f"{run['manifest']['run_id']}/factor-study/{name}",
                prediction_id=reference["prediction_id"] + "/factor-study",
            )
    for name, probability in [("Reference logistic regression", reference["probability_a"].to_numpy()),
                              ("Polymarket", reference["market_probability_a"].to_numpy())]:
        rows.append({"model": name, **score_predictions(test_outcomes, probability[common])})

    samples = pd.DataFrame([
        {"stage": name, "from": part["fight_date"].min(), "through": part["fight_date"].max(), "fights": len(part)}
        for name, part in blocks.items()
    ])
    paired = reference.loc[common, ["bout_id", "event_id", "fight_date", "fighter_a", "fighter_b",
                                    "y", "market_probability_a", "probability_a"]].rename(
        columns={"probability_a": "reference_probability_a"}
    )
    for name, values in candidate_forecasts.items():
        paired[name] = values[common]
    return {"selected": selected, "scores": pd.DataFrame(rows), "coefficients": coefficients, "samples": samples,
            "forecasts": final_forecasts, "comparison": paired, "development_fights": len(development)}
