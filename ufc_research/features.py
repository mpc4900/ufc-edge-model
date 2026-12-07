"""Reconstruct fighter statistics from bout records available at each cutoff."""

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ufc_research.data import SUPPORT_COLUMNS, normalized_name

FEATURE_VERSION = "ufc-prior-bouts-v1"
FEATURE_INFO = {
    "experience": ("Prior UFC bouts", "bouts"),
    "record": ("Smoothed UFC win rate", "fraction"),
    "recent": ("Last five rated outcomes", "fraction"),
    "inactivity": ("Days since last UFC bout", "days"),
    "sig_landed_rate": ("Significant strikes landed", "per minute"),
    "sig_absorbed_rate": ("Significant strikes absorbed", "per minute"),
    "sig_accuracy": ("Significant striking accuracy", "fraction of attempts"),
    "sig_defense": ("Significant striking defense", "fraction of attempts"),
    "td_rate": ("Takedowns landed", "per 15 minutes"),
    "td_accuracy": ("Takedown accuracy", "fraction of attempts"),
    "td_defense": ("Takedown defense", "fraction of attempts"),
    "sub_rate": ("Submission attempts", "per 15 minutes"),
    "control_rate": ("Control time", "minutes per 15 minutes"),
    "elo": ("Opponent-adjusted rating", "rating points"),
    "age": ("Age at cutoff", "years"),
    "reach": ("Reach", "inches"),
    "height": ("Height", "inches"),
}
WEIGHT_LIMITS = {"strawweight": 115, "flyweight": 125, "bantamweight": 135, "featherweight": 145,
                 "lightweight": 155, "welterweight": 170, "middleweight": 185,
                 "light heavyweight": 205, "heavyweight": 265}
SIGNED_FEATURES = [f"{name}_diff" for name in FEATURE_INFO]
CONTEXT_FEATURES = ["rounds_context", "weight_limit_context"]
FEATURES = SIGNED_FEATURES + CONTEXT_FEATURES
STATIC_LOOKUP = {"age": "birth_date", "reach": "reach_in", "height": "height_in"}


@dataclass
class FighterHistory:
    """Mutable accumulator local to one chronological feature pass."""
    bouts: int = 0
    stat_bouts: int = 0
    rated_results: int = 0
    wins_credit: float = 0.0
    recent: deque = field(default_factory=lambda: deque(maxlen=5))
    elo: float = 1500.0
    last_bout_id: str = ""
    last_fight_date: str = ""
    last_available_at: str = ""
    own: dict = field(default_factory=lambda: defaultdict(float))
    opponent: dict = field(default_factory=lambda: defaultdict(float))
    minutes: dict = field(default_factory=lambda: defaultdict(float))


def fraction(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def update_history(history, bout):
    """Apply a single already available bout. Only valid count/time pairs enter each rate."""
    if bout.identity_status != "verified" or bout.fighter_a_id == bout.fighter_b_id:
        return
    a, b = history[bout.fighter_a_id], history[bout.fighter_b_id]
    rating_result = float(bout.y) if pd.notna(bout.y) else (0.5 if bout.result_status == "draw" else np.nan)
    if pd.notna(rating_result):
        expected_a = 1 / (1 + 10 ** ((b.elo - a.elo) / 400))
        rating_change = 24 * (rating_result - expected_a)
        a.elo += rating_change
        b.elo -= rating_change

    for athlete, side, opposing_side, result in (
        (a, "a", "b", rating_result), (b, "b", "a", 1 - rating_result)
    ):
        athlete.bouts += 1
        athlete.last_bout_id = bout.bout_id
        athlete.last_fight_date = bout.fight_date
        athlete.last_available_at = bout.available_at
        if pd.notna(result):
            athlete.rated_results += 1
            athlete.wins_credit += result
            athlete.recent.append(result)
        minutes = bout.duration_seconds / 60
        if not np.isfinite(minutes) or minutes <= 0:
            continue
        if np.isfinite(getattr(bout, f"{side}_sig_landed")):
            athlete.stat_bouts += 1
        for measure in SUPPORT_COLUMNS:
            own = getattr(bout, f"{side}_{measure}")
            opponent = getattr(bout, f"{opposing_side}_{measure}")
            if np.isfinite(own) and np.isfinite(opponent):
                athlete.own[measure] += own
                athlete.opponent[measure] += opponent
                athlete.minutes[measure] += minutes


def fighter_values(history, tape, cutoff):
    """Summarize one fighter using pooled earlier-bout counts and date-at-cutoff age."""
    own, opposite, minutes = history.own, history.opponent, history.minutes
    inactivity = (cutoff - pd.Timestamp(history.last_fight_date, tz="UTC")).days if history.bouts else np.nan
    birth_date = tape["birth_date"] if tape is not None else pd.NaT
    age = (cutoff.tz_localize(None) - birth_date).days / 365.2425 if pd.notna(birth_date) else np.nan
    return {
        "experience": history.bouts,
        "record": (history.wins_credit + 1) / (history.rated_results + 2),
        "recent": float(np.mean(history.recent)) if history.recent else np.nan,
        "inactivity": inactivity,
        "sig_landed_rate": fraction(own["sig_landed"], minutes["sig_landed"]),
        "sig_absorbed_rate": fraction(opposite["sig_landed"], minutes["sig_landed"]),
        "sig_accuracy": fraction(own["sig_landed"], own["sig_attempts"]),
        "sig_defense": 1 - fraction(opposite["sig_landed"], opposite["sig_attempts"]),
        "td_rate": fraction(15 * own["td_landed"], minutes["td_landed"]),
        "td_accuracy": fraction(own["td_landed"], own["td_attempts"]),
        "td_defense": 1 - fraction(opposite["td_landed"], opposite["td_attempts"]),
        "sub_rate": fraction(15 * own["sub_attempts"], minutes["sub_attempts"]),
        "control_rate": fraction(15 * own["control_seconds"] / 60, minutes["control_seconds"]),
        "elo": history.elo,
        "age": age,
        "reach": tape["reach_in"] if tape is not None else np.nan,
        "height": tape["height_in"] if tape is not None else np.nan,
    }


def build_features(archive, fighters, targets=None, min_prior=1):
    """Return exact A/B inputs and signed differences at each UTC target cutoff.

    `archive` contains completed UFCStats bouts with conservative availability.
    Each target can only see a bout whose availability strictly precedes its cutoff.
    Missing measurements remain missing, and a model is withheld for unknown
    identities and fighters without the configured minimum prior UFC bouts.
    This function calculates data and performs no I/O.
    """
    if targets is None:
        targets = archive
    history = defaultdict(FighterHistory)
    prior = iter(archive.sort_values(["available_at", "event_id", "bout_id"]).itertuples(index=False))
    following = next(prior, None)
    rows = []
    packets = targets.copy()
    packets["cutoff_utc"] = pd.to_datetime(packets["cutoff_utc"], utc=True, errors="raise")
    for bout in packets.sort_values(["cutoff_utc", "bout_id"]).itertuples(index=False):
        cutoff = bout.cutoff_utc
        cutoff_text = cutoff.isoformat()
        while following is not None and following.available_at < cutoff_text:
            update_history(history, following)
            following = next(prior, None)
        output = {"bout_id": bout.bout_id, "cutoff_utc": cutoff_text, "feature_version": FEATURE_VERSION,
                  "feature_id": f"{FEATURE_VERSION}/{bout.bout_id}/{cutoff_text}", "feature_status": "eligible"}
        for side in ("a", "b"):
            name = getattr(bout, f"fighter_{side}")
            fighter_id = getattr(bout, f"fighter_{side}_id")
            name_key = normalized_name(name)
            tape = fighters.loc[name_key] if name_key in fighters.index else None
            athlete = history[fighter_id]
            output.update({f"{side}_{key}": value for key, value in fighter_values(athlete, tape, cutoff).items()})
            output[f"{side}_latest_bout_id"] = athlete.last_bout_id
            output[f"{side}_latest_available_at"] = athlete.last_available_at
            output[f"{side}_rated_outcomes"] = athlete.rated_results
            output[f"{side}_win_credit"] = athlete.wins_credit
            output[f"{side}_stat_bouts"] = athlete.stat_bouts
            output[f"{side}_fighter_url"] = tape["URL"] if tape is not None else ""
        if bout.identity_status != "verified":
            output["feature_status"] = "unresolved fighter identity"
        elif min(output["a_experience"], output["b_experience"]) < min_prior:
            output["feature_status"] = "insufficient prior UFC history"
        for feature in FEATURE_INFO:
            output[f"{feature}_diff"] = output[f"a_{feature}"] - output[f"b_{feature}"]
        weight = str(bout.weight_class).casefold().replace("ufc", "").replace("title", "").strip()
        weight = weight.removeprefix("women's ").strip()
        output["weight_limit_context"] = WEIGHT_LIMITS.get(weight, np.nan)
        output["rounds_context"] = bout.scheduled_rounds
        output["missing_feature_count"] = sum(pd.isna(output[column]) for column in FEATURES)
        rows.append(output)
    return pd.DataFrame(rows)


def earlier_bouts(archive, fighter_id, cutoff):
    """Return frozen bout-level evidence for one fighter in reverse chronological order."""
    appeared = archive["fighter_a_id"].eq(fighter_id) | archive["fighter_b_id"].eq(fighter_id)
    available = pd.to_datetime(archive["available_at"], utc=True) < pd.Timestamp(cutoff)
    resolved = archive["identity_status"].eq("verified")
    return archive[appeared & available & resolved].sort_values(["fight_date", "bout_id"], ascending=False)
