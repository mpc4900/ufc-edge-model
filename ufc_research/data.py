"""Join the frozen UFCStats and Polymarket records at one row per bout."""

import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from model_engine import canonical_name, parse_jsonish
from ufc_research.sources import json_response, read_records

DATE_PATTERN = r"(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2},? 20\d{2}"
WINNER_RULE = re.compile(r"(?:winner of (?:the|this|their) (?:fight|bout)|(?:wins|win) (?:the|this|their) (?:fight|bout)|declared (?:the |a )?winner|declared victorious)", re.I)
SUPPORT_COLUMNS = ("sig_landed", "sig_attempts", "td_landed", "td_attempts", "sub_attempts", "control_seconds")


def normalized_name(name):
    return canonical_name(name)


def source_id(url):
    return str(url).strip().rstrip("/").rsplit("/", 1)[-1]


def date_cutoff(fight_date):
    """Return midnight UTC the day before the independently matched card date."""
    return pd.Timestamp(fight_date, tz="UTC") - pd.Timedelta(days=1)


def load_fighters(snapshot):
    rows = pd.read_csv(snapshot / "ufc_fighter_tott.csv.gz", keep_default_na=False)
    rows["name_key"] = rows["FIGHTER"].map(normalized_name)
    # Identical display names can refer to separate fighter IDs. Leave those unresolved.
    rows = rows[~rows["name_key"].duplicated(keep=False)].copy()
    rows["fighter_id"] = rows["URL"].map(source_id)
    rows["birth_date"] = pd.to_datetime(rows["DOB"], format="%b %d, %Y", errors="coerce")
    rows["reach_in"] = pd.to_numeric(rows["REACH"].str.extract(r'(\d+)"', expand=False), errors="coerce")
    height = rows["HEIGHT"].str.extract(r"(\d+)'\s*(\d+)")
    rows["height_in"] = pd.to_numeric(height[0], errors="coerce") * 12 + pd.to_numeric(height[1], errors="coerce")
    return rows.set_index("name_key")


def read_bouts(snapshot):
    """Normalize bout/card IDs, outcomes and date-level availability from the mirror.

    Bout IDs come from UFCStats links. Fighter IDs come from unambiguous names in
    its tape table. Rows with unresolved fighter identities are retained for audit.
    Stats are attached only when event, bout label and both stat-side names agree.
    """
    events = pd.read_csv(snapshot / "ufc_event_details.csv.gz").rename(
        columns={"EVENT": "event", "URL": "event_url", "DATE": "fight_date", "LOCATION": "location"}
    )
    events["event"] = events["event"].str.strip()
    if events["event"].duplicated().any():
        raise ValueError("AMBIGUOUS_MATCH: duplicate UFCStats event labels in archive")
    events["event_id"] = events["event_url"].map(source_id)
    events["fight_date"] = pd.to_datetime(events["fight_date"], format="%B %d, %Y", errors="raise").dt.strftime("%Y-%m-%d")
    results = pd.read_csv(snapshot / "ufc_fight_results.csv.gz", keep_default_na=False)
    results["EVENT"] = results["EVENT"].str.strip()
    results["BOUT"] = results["BOUT"].str.strip()
    results["bout_id"] = results["URL"].map(source_id)
    raw_result_count = len(results)
    results = results.drop_duplicates()
    results = results.merge(events, left_on="EVENT", right_on="event", how="left", validate="many_to_one")
    duplicate_rows = results[results["bout_id"].duplicated(keep=False)]
    conflicts = duplicate_rows.groupby("bout_id")[["BOUT", "OUTCOME", "event_id"]].nunique().max(axis=1)
    conflicting_ids = set(conflicts[conflicts.gt(1)].index)
    results = results[~results["bout_id"].isin(conflicting_ids)]
    # The mirror includes renamed cards twice in the results. Prefer the row indexed
    # by the frozen event table and preserve the older spelling in the raw archive.
    results = results.sort_values("event_id", na_position="last").drop_duplicates("bout_id")
    unindexed_rows = int(results["event_id"].isna().sum())
    results = results.dropna(subset=["event_id"])
    fighters = load_fighters(snapshot)
    stats = load_stats(snapshot)
    rows = []
    for record in results.to_dict("records"):
        names = re.split(r"\s+vs\.?\s+", record["BOUT"], maxsplit=1)
        if len(names) != 2:
            raise ValueError(f"AMBIGUOUS_MATCH: invalid bout label {record['BOUT']}")
        know = [normalized_name(name) in fighters.index for name in names]
        ids = [fighters.loc[normalized_name(name), "fighter_id"] if known else ""
               for name, known in zip(names, know)]
        # Never use the outcome or corner to orient the model.
        first, second = sorted(range(2), key=lambda i: (ids[i] or "~", normalized_name(names[i])))
        flags = record["OUTCOME"].split("/")
        winner = names[flags.index("W")] if flags.count("W") == 1 else ""
        result = float(winner == names[first]) if winner else np.nan
        output = {key: record[key] for key in
                  ("bout_id", "event_id", "event", "event_url", "fight_date", "location")}
        output.update(bout_url=record["URL"], fighter_a=names[first], fighter_b=names[second],
                      fighter_a_id=ids[first], fighter_b_id=ids[second],
                      identity_status="verified" if all(know) else "ambiguous/missing tape identity",
                      y=result, official_result=record["OUTCOME"], winner=winner,
                      result_status="decisive" if winner else ("draw" if flags == ["D", "D"] else "no contest"),
                      weight_class=record["WEIGHTCLASS"].removesuffix(" Bout"),
                      scheduled_rounds=scheduled_rounds(record["TIME FORMAT"]),
                      duration_seconds=bout_duration(record["TIME FORMAT"], record["ROUND"], record["TIME"]),
                      cutoff_utc=date_cutoff(record["fight_date"]).isoformat())
        dated = pd.Timestamp(record["fight_date"], tz="UTC")
        # Allow the latest time zones and a publication cushion with date-only records.
        output["available_at"] = (dated + pd.Timedelta(days=2)).isoformat()
        fight_stats = [stats.get((record["EVENT"], record["BOUT"], normalized_name(name))) for name in names]
        both_stats = all(item is not None and item["round_count"] == int(record["ROUND"])
                         for item in fight_stats)
        for side, index in (("a", first), ("b", second)):
            for feature in SUPPORT_COLUMNS:
                output[f"{side}_{feature}"] = fight_stats[index][feature] if both_stats else np.nan
        rows.append(output)
    bouts = pd.DataFrame(rows).sort_values(["fight_date", "event_id", "bout_id"]).reset_index(drop=True)
    return bouts, fighters, {"ufc_result_rows": raw_result_count, "unique_ufc_bouts": len(bouts),
                            "ufc_cards": bouts["event_id"].nunique(),
                            "conflicting_ufc_bout_ids": len(conflicting_ids), "unindexed_ufc_bouts": unindexed_rows,
                            "resolved_fighter_identities": int(bouts["identity_status"].eq("verified").sum())}


def scheduled_rounds(time_format):
    match = re.match(r"(\d+) Rnd", time_format)
    return int(match[1]) if match else np.nan


def bout_duration(time_format, final_round, ending_time):
    lengths = re.search(r"\(([\d-]+)\)", time_format)
    if lengths is None or not str(final_round).isdigit() or not re.fullmatch(r"\d+:\d\d", ending_time):
        return np.nan
    rounds = [int(value) for value in lengths[1].split("-")]
    if not 1 <= int(final_round) <= len(rounds):
        return np.nan
    minutes, seconds = [int(part) for part in ending_time.split(":")]
    duration = (sum(rounds[:int(final_round) - 1]) + minutes) * 60 + seconds
    return duration if duration > 0 else np.nan


def load_stats(snapshot):
    """Aggregate round counts for pooled attack/defense rates; keep invalid counts missing."""
    raw = pd.read_csv(snapshot / "ufc_fight_stats.csv.gz", keep_default_na=False, low_memory=False)
    for column in ("EVENT", "BOUT", "FIGHTER"):
        raw[column] = raw[column].str.strip()
    raw = raw[raw["ROUND"].str.fullmatch(r"Round \d+")].drop_duplicates()
    key = ["EVENT", "BOUT", "FIGHTER", "ROUND"]
    raw = raw[~raw.duplicated(key, keep=False)].copy()
    raw["fighter_key"] = raw["FIGHTER"].map(normalized_name)
    for col, prefix in (("SIG.STR.", "sig"), ("TD", "td")):
        counts = raw[col].str.extract(r"^(\d+) of (\d+)$").apply(pd.to_numeric, errors="coerce")
        counts = counts.where(counts[0].le(counts[1]), np.nan)
        raw[f"{prefix}_landed"], raw[f"{prefix}_attempts"] = counts[0], counts[1]
    raw["sub_attempts"] = pd.to_numeric(raw["SUB.ATT"], errors="coerce")
    control = raw["CTRL"].str.extract(r"^(\d+):(\d\d)$").apply(pd.to_numeric, errors="coerce")
    raw["control_seconds"] = control[0] * 60 + control[1]
    group = raw.groupby(["EVENT", "BOUT", "fighter_key"], sort=False)[list(SUPPORT_COLUMNS)]
    sums = group.sum(min_count=1).where(group.count().eq(group.size(), axis=0))
    sums["round_count"] = group.size()
    return sums.to_dict("index")


def market_date_hints(event, market):
    """Use explicitly advertised dates. Listing and expiry timestamps are absent from this rule."""
    hints = set()
    for item in (event.get("eventDate"), market.get("eventDate"), event.get("slug"), market.get("slug")):
        match = re.search(r"(20\d{2}-\d\d-\d\d)(?:$|T)", str(item or ""))
        if match:
            hints.add(match[1])
    rules = market.get("description") or ""
    scheduled = re.search(
        rf"(?:scheduled (?:for|to take place on)|set to take place on|will take place on|taking place on)\s+({DATE_PATTERN})",
        rules, re.I,
    )
    if scheduled:
        try:
            hints.add(pd.Timestamp(scheduled[1]).date().isoformat())
        except ValueError:
            pass
    return sorted(hints)


def inventory(snapshot):
    """Read the audit inventory and deduplicate Gamma markets strictly by native ID."""
    pages = read_records(snapshot / "gamma.jsonl.gz")
    event_ids = set()
    markets = {}
    raw_markets = 0
    for record in pages:
        for event in json_response(record)["events"]:
            event_ids.add(str(event["id"]))
            for market in event.get("markets", []):
                raw_markets += 1
                market_id = str(market["id"])
                if market_id not in markets:
                    markets[market_id] = (event, market, record["request_id"])
    return markets, {"gamma_pages": len(pages), "gamma_events": len(event_ids),
                     "raw_gamma_markets": raw_markets, "unique_markets": len(markets)}


def outcome_order(labels, names, contract_text):
    """Return the indices for A/B only when each label maps to a distinct known fighter."""
    normalized_names = [normalized_name(name) for name in names]
    normalized_labels = [normalized_name(label) for label in labels]
    if len(normalized_labels) != 2 or len(set(normalized_labels)) != 2:
        return None
    if set(normalized_names) == set(normalized_labels) and len(set(normalized_names)) == 2:
        return tuple(normalized_labels.index(name) for name in normalized_names)
    # Short outcome labels require both full names in the contract and a unique mapping.
    contract_text = f" {normalized_name(contract_text)} "
    if not all(f" {name} " in contract_text for name in normalized_names):
        return None
    alternatives = [[i for i, label in enumerate(normalized_labels)
                     if label and (label == name or name.endswith(" " + label))]
                    for name in normalized_names]
    if all(len(indices) == 1 for indices in alternatives) and alternatives[0] != alternatives[1]:
        return tuple(indices[0] for indices in alternatives)
    return None


def match_markets(markets, bouts):
    """Verify named winner contracts by advertised date, fighter names and UFC card context.

    Both outcome tokens are kept in deterministic UFCStats bout orientation.
    A review row survives every rejection. Same names on different dates are
    separate bouts, and multiple markets for one bout remain audit records.
    """
    dates = defaultdict(list)
    for bout in bouts.to_dict("records"):
        dates[bout["fight_date"]].append(bout)
    card_dates = defaultdict(set)
    for card in bouts[["event", "fight_date"]].drop_duplicates().itertuples(index=False):
        normalized_title = normalized_name(card.event)
        card_dates[normalized_title].add(card.fight_date)
        numbered = re.match(r"^ufc [0-9]+\b", normalized_title)
        if numbered:
            card_dates[numbered[0]].add(card.fight_date)
    rows = []
    for market_id, (event, market, request_id) in markets.items():
        question = str(market.get("question") or "")
        rules = str(market.get("description") or "")
        labels = parse_jsonish(market.get("outcomes"), [])
        tokens = parse_jsonish(market.get("clobTokenIds"), [])
        hints = market_date_hints(event, market)
        moneyline = market.get("sportsMarketType") == "moneyline"
        original_hints = list(hints)
        event_title = normalized_name(event.get("title", ""))
        card_key = re.match(r"^ufc [0-9]+\b", event_title)
        if not hints and event_title:
            contextual_dates = card_dates.get(event_title, set())
            if not contextual_dates and card_key:
                contextual_dates = card_dates.get(card_key[0], set())
            if len(contextual_dates) == 1:
                hinted_date = next(iter(contextual_dates))
                created = pd.to_datetime(market.get("createdAt"), utc=True, errors="coerce")
                earliest_listing = pd.Timestamp(hinted_date, tz="UTC") - pd.Timedelta(days=90)
                if pd.notna(created) and earliest_listing <= created < pd.Timestamp(hinted_date, tz="UTC"):
                    hints = [hinted_date]
        row = dict(market_id=market_id, gamma_event_id=str(event["id"]), gamma_event_title=event.get("title"),
                   gamma_event_slug=event.get("slug"), market_slug=market.get("slug"),
                   condition_id=market.get("conditionId") or "", schema_version=market.get("version", event.get("version")),
                   question=question, rules=rules, labels=json.dumps(labels), raw_tokens=json.dumps(tokens),
                   advertised_dates=" | ".join(original_hints), matched_date_hints=" | ".join(hints),
                   date_evidence="market schedule" if original_hints else ("unique named UFCStats card" if hints else ""),
                   native_market_type=market.get("sportsMarketType"),
                   market_url=f"https://polymarket.com/event/{event.get('slug')}", gamma_raw_id=request_id,
                   closed=bool(market.get("closed")), status="excluded", winner_candidate=False,
                   reason="not a supported winner market", bout_id="", token_a="", token_b="")
        candidate = moneyline or (bool(WINNER_RULE.search(rules)) and bool(re.search(r"\bvs\b", question, re.I))
                                  and not market.get("sportsMarketType"))
        row["winner_candidate"] = candidate
        if candidate:
            row.update(status="review", reason="missing or conflicting advertised date")
            if len(hints) == 1:
                row["candidate_bout_key"] = hints[0] + "|" + "|".join(sorted(normalized_name(n) for n in labels))
                row["reason"] = "no unambiguous UFCStats names on advertised date"
                if len(tokens) != 2 or len(set(tokens)) != 2 or not all(str(t).isdigit() for t in tokens):
                    row["reason"] = "missing or invalid outcome tokens"
                elif set(map(str.lower, labels)) == {"yes", "no"}:
                    row["reason"] = "Yes/No proposition requires separate settlement mapping"
                else:
                    matches = []
                    for bout in dates[hints[0]]:
                        order = outcome_order(labels, [bout["fighter_a"], bout["fighter_b"]], question + " " + rules)
                        if order:
                            matches.append((bout, order))
                    if len(matches) == 1:
                        bout, (a_index, b_index) = matches[0]
                        payout = parse_jsonish(market.get("outcomePrices"), [])
                        close_time = pd.to_datetime(market.get("closedTime"), utc=True, errors="coerce")
                        row.update(status="verified", reason="unique dated UFCStats matchup and mapped outcomes",
                                   bout_id=bout["bout_id"], event_id=bout["event_id"], fight_date=bout["fight_date"],
                                   cutoff_utc=bout["cutoff_utc"], token_a=str(tokens[a_index]), token_b=str(tokens[b_index]),
                                   label_a=labels[a_index], label_b=labels[b_index], close_time=close_time,
                                   resolve_status=market.get("umaResolutionStatus"),
                                   payout_a=payout[a_index] if len(payout) == 2 else np.nan,
                                   payout_b=payout[b_index] if len(payout) == 2 else np.nan)
                    elif len(matches) > 1:
                        row["reason"] = "multiple UFCStats bouts match the dated outcomes"
        rows.append(row)
    return pd.DataFrame(rows)


def quote_requests(audit):
    """Return both mapped tokens for each verified and closed contract at its cutoff."""
    matched = audit[audit["status"].eq("verified") & audit["closed"]]
    return [(token, int(pd.Timestamp(row.cutoff_utc).timestamp()))
            for row in matched.itertuples() for token in (row.token_a, row.token_b)]


def eligible_point(payload, cutoff, max_hours):
    """Choose the newest safely pre-cutoff point. v2 bucket time is its inclusive start.

    Age is measured from the start. A 0/1 point is excluded, as is a bucket
    crossing the cutoff. The point-in-time endpoint avoids series settlement appendices.
    """
    eligible = []
    for point in payload.get("data", []):
        try:
            stamp, width, price = point["timestamp"], point["resolution_seconds"], point["price"]
            if (isinstance(stamp, int) and isinstance(width, int) and 0 <= width <= 86400
                    and 0 < price < 1 and 0 < cutoff - stamp <= max_hours * 3600
                    and stamp + width <= cutoff):
                eligible.append(point)
        except (TypeError, KeyError):
            continue
    return max(eligible, key=lambda point: point["timestamp"], default=None)


def attach_prices(snapshot, markets, max_hours):
    """Read both tokens' frozen histories and preserve exact point/request provenance."""
    requests = defaultdict(list)
    histories = read_records(snapshot / "history.jsonl.gz")
    for record in histories:
        requests[(str(record["token_id"]), record["cutoff_epoch"])].append(record)
    rows = []
    for row in markets.to_dict("records"):
        if row["status"] == "verified" and row["closed"]:
            cutoff = int(pd.Timestamp(row["cutoff_utc"]).timestamp())
            close_time = row["close_time"]
            # No quote from a market already closed at or before the historical cutoff.
            if pd.notna(close_time) and close_time <= pd.Timestamp(row["cutoff_utc"]):
                row["quote_status"] = "market closed before cutoff"
            else:
                for side in ("a", "b"):
                    candidates = []
                    responses = requests[(row[f"token_{side}"], cutoff)]
                    for record in responses:
                        if record["status"] == 200:
                            point = eligible_point(json_response(record), cutoff, max_hours)
                            if point:
                                candidates.append((point, record))
                    if candidates:
                        point, record = max(candidates, key=lambda item: item[0]["timestamp"])
                        row.update({f"price_{side}": point["price"],
                                    f"observed_{side}": pd.Timestamp(point["timestamp"], unit="s", tz="UTC"),
                                    f"resolution_seconds_{side}": point["resolution_seconds"],
                                    f"age_hours_{side}": (cutoff - point["timestamp"]) / 3600,
                                    f"fetched_{side}": record["fetched_at"], f"quote_raw_id_{side}": record["request_id"]})
                    row[f"quote_status_{side}"] = ("eligible" if candidates else
                        ("source request failed" if any(r["status"] != 200 for r in responses) else "no eligible pre-cutoff point"))
                row["quote_status"] = "paired" if "price_a" in row and "price_b" in row else "missing paired prices"
        rows.append(row)
    audit = pd.DataFrame(rows)
    for col in ("price_a", "price_b", "age_hours_a", "age_hours_b"):
        if col not in audit:
            audit[col] = np.nan
    audit["quote_status"] = audit["quote_status"].fillna("not requested") if "quote_status" in audit else "not requested"
    audit["price_basis"] = np.where(audit["quote_status"].eq("paired"), "Data API v2 indicative history", "")
    # Market choice uses completeness first and a stable ID tie break. It never uses payouts.
    verified = audit[audit["status"].eq("verified") & audit["closed"]].copy()
    verified["paired"] = verified["quote_status"].eq("paired")
    canonical = verified.sort_values(["paired", "market_id"], ascending=[False, True]).drop_duplicates("bout_id")
    audit["canonical_market"] = audit["market_id"].isin(canonical["market_id"])
    counts = {"history_requests": len(histories),
              "history_request_errors": sum(record["status"] != 200 for record in histories),
              "winner_candidates": int(audit["winner_candidate"].sum()),
              "dated_candidate_keys": int(audit["candidate_bout_key"].nunique()) if "candidate_bout_key" in audit else 0,
              "verified_market_rows": len(verified), "verified_market_bouts": len(canonical),
              "paired_quote_bouts": int(canonical["paired"].sum())}
    return audit, canonical, counts
