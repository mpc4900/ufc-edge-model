"""Fit, calibrate and explain the statistics-only bout models."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from model_engine import sigmoid
from ufc_research.features import CONTEXT_FEATURES, FEATURES, FEATURE_VERSION, SIGNED_FEATURES

MODEL_LABELS = {"logistic": "Logistic regression", "boosting": "Gradient boosting", "forest": "Random forest"}
SETTINGS = {"logistic": (0.1, 1.0), "boosting": (75, 150), "forest": (5, 8)}


def create_splits(data, config):
    """Assign all bouts on the same card to one chronological partition.

    `model_eligible` is a separate field. The first applicable forecast cutoff
    begins before its card date, so also check outcome availability in each fit.
    """
    split = data[["bout_id", "event_id", "fight_date", "cutoff_utc", "available_at", "feature_status", "y"]].copy()
    date = split["fight_date"]
    split["partition"] = np.select(
        [date.lt(config["start_date"]), date.lt(config["calibration_start"]),
         date.lt(config["selection_start"]), date.lt(config["test_start"]), date.le(config["test_end"])],
        ["before_study", "train", "calibration", "selection", "test"], default="after_study",
    )
    split["model_eligible"] = split["feature_status"].eq("eligible") & split["y"].notna()
    if split.groupby("event_id")["partition"].nunique().gt(1).any():
        raise ValueError("LEAKAGE_DETECTED: card split between partitions")
    return split


def development_blocks(data, split):
    """Separate fitting, calibration and model choice; enforce the next block's first cutoff."""
    tagged = data.merge(split[["bout_id", "partition", "model_eligible"]], on="bout_id", validate="one_to_one")
    cutoff = {part: tagged.loc[tagged["partition"].eq(part), "cutoff_utc"].min()
              for part in ("calibration", "selection", "test")}
    blocks = {}
    for part, next_part in (("train", "calibration"), ("calibration", "selection"), ("selection", "test")):
        blocks[part] = tagged[tagged["partition"].eq(part) & tagged["model_eligible"]
                              & tagged["available_at"].lt(cutoff[next_part])].copy()
        if blocks[part].empty or blocks[part]["y"].nunique() < 2:
            raise ValueError(f"INSUFFICIENT_HISTORY: {part} lacks two outcome classes")
    return blocks


def estimator_for(model_type, setting, seed):
    if model_type == "logistic":
        estimator = LogisticRegression(C=setting, max_iter=1000, solver="lbfgs")
    elif model_type == "boosting":
        estimator = GradientBoostingClassifier(n_estimators=setting, learning_rate=0.045, max_depth=2,
                                               min_samples_leaf=35, subsample=0.85, random_state=seed)
    else:
        estimator = RandomForestClassifier(n_estimators=150, max_depth=setting, min_samples_leaf=30,
                                           max_features=0.75, n_jobs=1, random_state=seed)
    preprocess = ColumnTransformer([
        ("signed", SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True), SIGNED_FEATURES),
        ("context", SimpleImputer(strategy="median", keep_empty_features=True), CONTEXT_FEATURES),
        ("missing", MissingIndicator(features="all"), FEATURES),
    ], verbose_feature_names_out=False)
    steps = [("impute", preprocess)]
    if model_type == "logistic":
        steps.append(("scale", StandardScaler()))
    steps.append(("estimate", estimator))
    return Pipeline(steps)


def swap_inputs(matrix):
    reversed_matrix = matrix.copy()
    reversed_matrix[SIGNED_FEATURES] = -reversed_matrix[SIGNED_FEATURES]
    return reversed_matrix


def fit_estimator(model_type, setting, train, seed):
    """Fit the preprocessing and model on mirrored permitted training rows only."""
    inputs = train[FEATURES]
    labels = train["y"].astype(int)
    oriented = pd.concat([inputs, swap_inputs(inputs)], ignore_index=True)
    outcomes = np.r_[labels, 1 - labels]
    return estimator_for(model_type, setting, seed).fit(oriented, outcomes)


def raw_probability(estimator, matrix):
    """Average the two orientations in probability space, enforcing complementary forecasts."""
    direct = estimator.predict_proba(matrix)[:, 1]
    reverse = estimator.predict_proba(swap_inputs(matrix))[:, 1]
    return np.clip((direct + 1 - reverse) / 2, 1e-6, 1 - 1e-6)


def calibrate(estimator, calibration):
    """Fit a zero-intercept log-odds slope on later development bouts only."""
    raw = raw_probability(estimator, calibration[FEATURES])
    log_odds = np.log(raw / (1 - raw))
    y = calibration["y"].astype(int)
    calibrator = LogisticRegression(fit_intercept=False, C=1e6)
    calibrator.fit(np.r_[log_odds, -log_odds].reshape(-1, 1), np.r_[y, 1 - y])
    return float(calibrator.coef_[0, 0])


def predict(model, matrix):
    """Predict A's raw and calibrated win chances using exact ordered features, with no I/O."""
    if model["feature_version"] != FEATURE_VERSION or list(matrix.columns) != FEATURES:
        raise ValueError("INCOMPATIBLE_ARTIFACT: model features, order or version differ")
    raw = raw_probability(model["estimator"], matrix)
    calibrated = sigmoid(model["calibration_slope"] * np.log(raw / (1 - raw)))
    if not np.isfinite(calibrated).all() or not ((calibrated > 0) & (calibrated < 1)).all():
        raise ValueError("INCOMPATIBLE_ARTIFACT: invalid probability")
    return raw, calibrated


def fit_models(blocks, config, artifact_prefix):
    """Choose modest settings in two earlier folds and the primary model by later log loss."""
    train, calibration, selection = (blocks[part] for part in ("train", "calibration", "selection"))
    settings, models, cards, validation_scores = {}, {}, {}, []
    for model_type, options in SETTINGS.items():
        candidate_scores = []
        for setting in options:
            fold_scores = []
            for first, last in config["tuning_folds"]:
                fold_eval = train[train["fight_date"].ge(first) & train["fight_date"].lt(last)]
                fold_train = train[train["available_at"].lt(fold_eval["cutoff_utc"].min())]
                if fold_eval.empty or fold_train["y"].nunique() < 2 or fold_eval["y"].nunique() < 2:
                    raise ValueError("INSUFFICIENT_HISTORY: chronological tuning fold")
                estimator = fit_estimator(model_type, setting, fold_train, config["seed"])
                score = log_loss(fold_eval["y"], raw_probability(estimator, fold_eval[FEATURES]))
                fold_scores.append(float(score))
            candidate_scores.append({"setting": setting, "fold_log_losses": fold_scores,
                                     "mean_log_loss": float(np.mean(fold_scores))})
        choice = min(candidate_scores, key=lambda row: row["mean_log_loss"])
        setting = choice["setting"]
        settings[model_type] = setting
        model, card = fit_artifact(model_type, setting, train, calibration, config, artifact_prefix, "HISTORICAL_OOS")
        models[model_type] = model
        validation_score = float(log_loss(selection["y"], predict(model, selection[FEATURES])[1]))
        card.update(tuning_scores=candidate_scores, selection_log_loss=validation_score,
                    model_selection_rows=len(selection),
                    model_selection_dates=[selection["fight_date"].min(), selection["fight_date"].max()])
        cards[model_type] = card
        validation_scores.append((validation_score, model_type))
    return models, cards, min(validation_scores)[1], settings


def fit_artifact(model_type, setting, train, calibration, config, artifact_prefix, mode):
    estimator = fit_estimator(model_type, setting, train, config["seed"])
    slope = calibrate(estimator, calibration)
    model_id = f"{artifact_prefix}/{mode.lower()}/{model_type}"
    model = {"mode": mode, "model_type": model_type, "model_id": model_id, "estimator": estimator,
             "feature_version": FEATURE_VERSION, "calibration_slope": slope}
    card = {key: model[key] for key in ("mode", "model_type", "model_id", "feature_version", "calibration_slope")}
    card.update(features=FEATURES, selected_setting=setting, seed=config["seed"], label=MODEL_LABELS[model_type],
                training_rows=len(train), calibration_rows=len(calibration),
                training_dates=[train["fight_date"].min(), train["fight_date"].max()],
                calibration_dates=[calibration["fight_date"].min(), calibration["fight_date"].max()],
                training_cutoff=train["available_at"].max(), calibration_cutoff=calibration["available_at"].max(),
                intended_use="Chronological statistics-only win forecasts" if mode == "HISTORICAL_OOS" else
                             "Current statistics-only forecasts within the bundled history coverage",
                preprocessing="Signed missing differences set to zero, context filled with training medians, "
                              "all features use missing indicators. Logistic regression additionally standardizes.",
                calibration="Zero-intercept logistic slope on later symmetric raw predictions",
                limitations="UFC-only histories, date-only availability, retrospectively retrieved tape and results; "
                            "win probabilities exclude an explicit draw model.")
    return model, card


def fit_current(data, config, primary, setting, artifact_prefix):
    """Fit a separate current estimator/calibrator using only the frozen archive's dates."""
    decisive = data[data["feature_status"].eq("eligible") & data["y"].notna()
                    & data["fight_date"].ge(config["start_date"]) & data["fight_date"].le(config["test_end"])]
    last_date = pd.Timestamp(decisive["fight_date"].max())
    boundary = (last_date - pd.Timedelta(days=90)).date().isoformat()
    calibration = decisive[decisive["fight_date"].ge(boundary)]
    train = decisive[decisive["available_at"].lt(calibration["cutoff_utc"].min())]
    model, card = fit_artifact(primary, setting, train, calibration, config, artifact_prefix, "CURRENT_FORECAST")
    card["history_through"] = last_date.date().isoformat()
    return model, card


def explain_prediction(model, row):
    """Return the two estimator probabilities, calibration steps and feature sensitivities.

    Neutralization changes one signed difference to zero. The change is a
    sensitivity and cannot be added across inputs. Logistic coefficients are
    included in the fitted transformed scale for the A orientation only.
    """
    matrix = pd.DataFrame([row], columns=FEATURES)
    estimator = model["estimator"]
    alternatives = pd.concat([matrix] * len(SIGNED_FEATURES), ignore_index=True)
    for index, feature in enumerate(SIGNED_FEATURES):
        if pd.notna(matrix.loc[0, feature]):
            alternatives.loc[index, feature] = 0.0
    raw, calibrated = predict(model, matrix)
    neutral = predict(model, alternatives)[1]
    sensitivities = [
        {"feature": feature, "probability_change_pp": float(100 * (calibrated[0] - neutral[index]))}
        for index, feature in enumerate(SIGNED_FEATURES) if pd.notna(matrix.loc[0, feature])
    ]
    direct = float(estimator.predict_proba(matrix)[0, 1])
    reversed_a = float(estimator.predict_proba(swap_inputs(matrix))[0, 1])
    result = {"direct_probability_a": direct, "reversed_probability_b": reversed_a,
              "raw_symmetric_probability_a": float(raw[0]), "calibration_slope": model["calibration_slope"],
              "raw_log_odds_a": float(np.log(raw[0] / (1 - raw[0]))),
              "calibrated_probability_a": float(calibrated[0]),
              "sensitivities": sorted(sensitivities, key=lambda item: abs(item["probability_change_pp"]), reverse=True)}
    if model["model_type"] == "logistic":
        names = estimator["impute"].get_feature_names_out()
        transformed = estimator[:-1].transform(matrix)[0]
        coefficients = estimator["estimate"].coef_[0]
        result["logistic_intercept"] = float(estimator["estimate"].intercept_[0])
        result["logistic_inputs"] = [{"feature": name, "transformed_x": float(value), "coefficient": float(coefficient),
                                      "log_odds_contribution": float(value * coefficient)}
                                     for name, value, coefficient in zip(names, transformed, coefficients)]
    return result
