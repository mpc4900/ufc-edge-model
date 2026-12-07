"""Build additional signed fighter differences with the frozen as-of cutoff."""

from collections import defaultdict, deque

import numpy as np
import pandas as pd

OPPOSITION = {
    "fast_elo_trend_diff": "Faster Elo relative to standard Elo",
    "recent_opponent_elo_diff": "Average rating of recent opponents",
    "recent_surprise_diff": "Recent wins above Elo expectation",
}
CAREER = {
    "age_curve_diff": "Squared distance from age 30",
    "log_layoff_diff": "Log days since the last UFC bout",
    "log_experience_diff": "Log prior UFC fights",
}
MATCHUP = {
    "recent_strike_margin_diff": "Recent net significant strikes per minute",
    "recent_control_margin_diff": "Recent net control minutes per 15 minutes",
    "striking_matchup_diff": "Historical strike volume × opponent strike allowance",
    "takedown_matchup_diff": "Historical takedown rate × opponent takedown allowance",
}


def valid_margin(bout, field):
    """Read a count margin from an earlier bout, retaining missing stats."""
    a, b = (getattr(bout, f"{side}_{field}") for side in ("a", "b"))
    return a - b if pd.notna(a) and pd.notna(b) else np.nan


def recent_profile(history):
    """Summarize at most five earlier bouts, with shrinkage for sparse records."""
    if not history:
        return [np.nan] * 4
    opponents, surprises, seconds, strikes, control = np.array(history).T

    def pooled_rate(counts, scale):
        usable = np.isfinite(counts) & np.isfinite(seconds) & (seconds > 0)
        return scale * counts[usable].sum() / seconds[usable].sum() if usable.any() else np.nan

    return [(opponents - 1500).sum() / (len(history) + 2),
            np.nansum(surprises) / (np.isfinite(surprises).sum() + 2),
            pooled_rate(strikes, 60), pooled_rate(control, 15)]


def build_extended_features(archive, targets):
    """At each cutoff, advance ratings and the last-five history using only available bouts."""
    standard = defaultdict(lambda: 1500.0)
    fast = defaultdict(lambda: 1500.0)
    recent = defaultdict(lambda: deque(maxlen=5))
    rows = []
    valid = archive.loc[archive["identity_status"].eq("verified")
                        & archive["fighter_a_id"].ne(archive["fighter_b_id"])]
    prior = iter(valid.sort_values(["available_at", "event_id", "bout_id"]).itertuples(index=False))
    earlier = next(prior, None)
    for target in targets.sort_values(["cutoff_utc", "bout_id"]).itertuples(index=False):
        while earlier is not None and earlier.available_at < target.cutoff_utc:
            a, b = earlier.fighter_a_id, earlier.fighter_b_id
            outcome = 0.5 if earlier.result_status == "draw" else earlier.y
            expected = 1 / (1 + 10 ** ((standard[b] - standard[a]) / 400))
            surprise = outcome - expected
            if earlier.result_status != "no contest":
                strike = valid_margin(earlier, "sig_landed")
                control = valid_margin(earlier, "control_seconds")
                recent[a].append((standard[b], surprise, earlier.duration_seconds, strike, control))
                recent[b].append((standard[a], -surprise, earlier.duration_seconds, -strike, -control))
            if pd.notna(outcome):
                expected_fast = 1 / (1 + 10 ** ((fast[b] - fast[a]) / 400))
                change = 48 * (outcome - expected_fast)
                fast[a] += change
                fast[b] -= change
                standard[a] += 24 * surprise
                standard[b] -= 24 * surprise
            earlier = next(prior, None)
        a, b = target.fighter_a_id, target.fighter_b_id
        profile = np.array(recent_profile(recent[a])) - recent_profile(recent[b])
        rows.append({
            "bout_id": target.bout_id,
            "fast_elo_trend_diff": (fast[a] - fast[b]) - (standard[a] - standard[b]),
            "recent_opponent_elo_diff": profile[0],
            "recent_surprise_diff": profile[1],
            "recent_strike_margin_diff": profile[2],
            "recent_control_margin_diff": profile[3],
        })
    frame = targets.merge(pd.DataFrame(rows), on="bout_id", validate="one_to_one")
    frame["age_curve_diff"] = (frame["a_age"] - 30) ** 2 - (frame["b_age"] - 30) ** 2
    for col, source in [("log_layoff_diff", "inactivity"), ("log_experience_diff", "experience")]:
        frame[col] = np.log1p(frame[f"a_{source}"]) - np.log1p(frame[f"b_{source}"])
    for col, rate, defense in [("striking_matchup_diff", "sig_landed_rate", "sig_defense"),
                               ("takedown_matchup_diff", "td_rate", "td_defense")]:
        frame[col] = (frame[f"a_{rate}"] * (1 - frame[f"b_{defense}"])
                      - frame[f"b_{rate}"] * (1 - frame[f"a_{defense}"]))
    return frame
