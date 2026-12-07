"""Source-linked pre-UFC records, venue history and dated fight-week reports."""

import argparse
import sqlite3
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from ufc_research.runs import REFERENCE, load_run
from ufc_research.sources import ROOT, file_hash

FOLDER = ROOT / "research" / "prefight"
SOURCE_RELEASE = "https://github.com/Jadevit/fight-canon-db/releases/tag/db-2026-12-06-1926"
SOURCE_SHA256 = "3346430cbc45a553f391d7fce9028a29f975da419bf3ffb2b467ab34d22435ff"
RECORDS = FOLDER / "pre_ufc_bouts.csv.gz"
NOTICES = FOLDER / "fight_week_sources.csv"
RECORD_TERMS = {
    "pre_ufc_experience_diff": "Pre-UFC experience (log bouts)",
    "pre_ufc_record_diff": "Pre-UFC win rate (smoothed)",
}
VENUE_TERMS = {
    "venue_familiarity_diff": "Previous UFC appearances in this country (share)",
    "venue_change_diff": "Previous UFC card was in another country",
}

SOURCE_QUERY = """
SELECT u.source_id AS fighter_id, sh.source_id AS sherdog_fighter,
       fa.source_id AS sherdog_bout, f.fight_id AS canon_fight,
       e.date AS fight_date, e.promotion, p.result
FROM fighter_aliases AS u
JOIN fight_participants AS p USING (fighter_id)
JOIN fights AS f USING (fight_id)
JOIN events AS e USING (event_id)
JOIN fight_aliases AS fa ON fa.fight_id = f.fight_id AND fa.source = 'sherdog'
JOIN fighter_aliases AS sh ON sh.fighter_id = p.fighter_id AND sh.source = 'sherdog'
WHERE u.source = 'ufcstats' AND f.bout_type = 'pro'
  AND f.overturned = 0 AND e.promotion NOT IN ('UFC', 'Road to UFC')
  AND p.result IN ('W', 'L', 'D')
  AND instr('-' || substr(fa.source_id, instr(fa.source_id, ':') + 1) || '-', '-' || sh.source_id || '-') > 0
"""


def extract_records(database, archive):
    """Match by UFCStats ID and keep individually documented results before the UFC debut."""
    if file_hash(database) != SOURCE_SHA256:
        raise ValueError("Fight Canon database does not match the pinned release checksum.")
    verified = archive.loc[archive["identity_status"].eq("verified")]
    appearances = pd.concat([
        verified[[f"fighter_{side}_id", "cutoff_utc"]].rename(columns={f"fighter_{side}_id": "fighter_id"})
        for side in ("a", "b")
    ])
    debuts = appearances.groupby("fighter_id")["cutoff_utc"].min().rename("ufc_debut_cutoff")
    with sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True) as conn:
        records = pd.read_sql_query(SOURCE_QUERY, conn)
    records = records.merge(debuts, on="fighter_id", validate="many_to_one")
    records["available_at"] = (pd.to_datetime(records["fight_date"], utc=True, errors="coerce")
                                + pd.Timedelta(days=2)).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    records = records.loc[records["available_at"].lt(records["ufc_debut_cutoff"])]
    return (records.sort_values(["fighter_id", "fight_date", "sherdog_bout"])
            .drop_duplicates(["fighter_id", "canon_fight"]).reset_index(drop=True))


def venue_features(archive, targets):
    """Track venue country changes and familiarity using only published earlier UFC bouts."""
    seen = defaultdict(Counter)
    last = {}
    valid = archive.loc[archive["identity_status"].eq("verified") & archive["location"].notna()]
    prior = iter(valid.sort_values(["available_at", "event_id", "bout_id"]).itertuples(index=False))
    earlier = next(prior, None)
    rows = []
    for bout in targets.sort_values(["cutoff_utc", "bout_id"]).itertuples(index=False):
        while earlier is not None and earlier.available_at < bout.cutoff_utc:
            country = earlier.location.rsplit(", ", 1)[-1]
            for athlete in (earlier.fighter_a_id, earlier.fighter_b_id):
                seen[athlete][country] += 1
                last[athlete] = country
            earlier = next(prior, None)
        country = bout.location.rsplit(", ", 1)[-1] if pd.notna(bout.location) else None
        row = {"bout_id": bout.bout_id, "venue_country": country}
        for side in ("a", "b"):
            athlete = getattr(bout, f"fighter_{side}_id")
            history = seen[athlete]
            row[f"previous_country_{side}"] = last.get(athlete)
            row[f"venue_change_{side}"] = float(last[athlete] != country) if country and athlete in last else np.nan
            row[f"venue_familiarity_{side}"] = (history[country] + 1) / (sum(history.values()) + 2) if country and history else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def context_features(archive, targets, records):
    """Build signed model inputs and leave undocumented career records missing."""
    venues = venue_features(archive, targets)
    frame = targets.merge(venues, on="bout_id", validate="one_to_one")
    summaries = records.groupby("fighter_id")["result"].value_counts().unstack(fill_value=0)
    summaries = summaries.reindex(columns=["W", "L", "D"], fill_value=0)
    latest = pd.to_datetime(records.groupby("fighter_id")["available_at"].max(), utc=True)
    cutoff = pd.to_datetime(frame["cutoff_utc"], utc=True)
    for side in ("a", "b"):
        fighter = frame[f"fighter_{side}_id"]
        usable = fighter.map(latest).lt(cutoff)
        wins, losses, draws = (fighter.map(summaries[key]).where(usable) for key in ("W", "L", "D"))
        count = wins + losses + draws
        frame[f"pre_ufc_experience_{side}"] = np.log1p(count)
        frame[f"pre_ufc_record_{side}"] = (wins + .5 * draws + 2) / (count + 4)
        frame[f"pre_ufc_wins_{side}"] = wins
        frame[f"pre_ufc_losses_{side}"] = losses
        frame[f"pre_ufc_draws_{side}"] = draws
    for term in RECORD_TERMS | VENUE_TERMS:
        name = term.removesuffix("_diff")
        frame[term] = frame[f"{name}_a"] - frame[f"{name}_b"]
    return frame


def fight_week_sources(archive):
    """Annotate how a verified public report lines up with its matched fight's cutoff."""
    notices = pd.read_csv(NOTICES, dtype={"bout_id": str}, keep_default_na=False)
    dates = archive[["bout_id", "fight_date", "cutoff_utc", "fighter_a", "fighter_b"]]
    joined = notices.merge(dates, on="bout_id", how="left", validate="many_to_one")
    matches = joined["fighter"].eq(joined["fighter_a"]) | joined["fighter"].eq(joined["fighter_b"])
    if (joined["bout_id"].ne("") & ~matches).any():
        raise ValueError("Fight-week source has an unmatched fighter or bout ID.")
    cutoff = pd.to_datetime(joined["cutoff_utc"], utc=True)
    published = pd.to_datetime(joined["published_utc"], utc=True)
    verified = pd.to_datetime(joined["verified_by_utc"], utc=True)
    joined["available_utc"] = published.where(published.ge(verified), verified)
    joined["before_cutoff"] = joined["available_utc"].lt(cutoff)
    joined["cutoff_status"] = np.select(
        [cutoff.isna(), joined["before_cutoff"], published.lt(cutoff)],
        ["No completed matchup", "Verified before cutoff", "Content version too late"],
        default="Published after cutoff",
    )
    return joined.drop(columns=["fighter_a", "fighter_b"])


if __name__ == "__main__":
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="Pinned Fight Canon SQLite database")
    parser.add_argument("--out", type=Path, default=RECORDS)
    args = parser.parse_args()
    ref = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    data = load_run(REFERENCE / ref, ["bouts"])
    rows = extract_records(args.database, data["bouts"])
    rows.to_csv(args.out, index=False, compression={"method": "gzip", "mtime": 0})
    print(f"{len(rows):,} fighter-bout records for {rows['fighter_id'].nunique():,} linked fighters")
