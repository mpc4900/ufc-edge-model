"""Read UFC schedules and current public Polymarket order books without writes."""

import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup

from model_engine import parse_jsonish
from ufc_research.data import load_fighters, market_date_hints, normalized_name, outcome_order
from ufc_research.features import FEATURES, build_features
from ufc_research.models import predict
from ufc_research.sources import CLOB, GAMMA, json_response, request_record, utc_now

UFC_EVENTS = "https://www.ufc.com/events"
MAX_QUOTE_AGE_MINUTES = 5
MAX_ARCHIVE_AGE_DAYS = 30


def schedule_page(url):
    record = request_record(url)
    if record["status"] != 200:
        raise ValueError(f"SOURCE_UNAVAILABLE: UFC schedule HTTP {record['status']}")
    return BeautifulSoup(record["body"], "lxml"), record


def upcoming_cards(now):
    """Search the first published UFC listings, then verify official times and pairings."""
    index, _ = schedule_page(UFC_EVENTS)
    links = list(dict.fromkeys(urljoin(UFC_EVENTS, href) for node in index.select("a[href^='/event/']")
                               if (href := node.get("href")) and re.fullmatch(r"/event/[a-z0-9-]+", href)))
    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(read_card, links[:5]))
    return [card for card in records if card and pd.Timestamp(card["scheduled_start"]) > now]


def read_card(url):
    """Return the earliest official segment time and exact UFC card pairings."""
    soup, record = schedule_page(url)
    viewing = soup.select(".c-listing-viewing-option__time[data-timestamp]")
    seconds = [int(node["data-timestamp"]) for node in viewing if node["data-timestamp"].isdigit()]
    if not seconds:
        return None
    official_start = pd.Timestamp(min(seconds), unit="s", tz="UTC")
    fight_date = official_start.tz_convert("America/New_York").date().isoformat()
    prefix = soup.select_one(".c-hero__headline-prefix")
    headline = soup.select_one(".c-hero__headline")
    title = " ".join(dict.fromkeys(node.get_text(" ", strip=True) for node in (prefix, headline) if node))
    event_id = url.rsplit("/", 1)[-1]
    listings = []
    for node in soup.select(".c-listing-fight[data-fmid]"):
        names = [name.get_text(" ", strip=True) for name in node.select("div.c-listing-fight__corner-name a")]
        if len(names) != 2 or not all(names):
            continue
        weight = node.select_one(".c-listing-fight__class-text")
        listings.append({"official_fight_id": node["data-fmid"],
                         "fighter_1": names[0], "fighter_2": names[1],
                         "weight_class": weight.get_text(" ", strip=True).removesuffix(" Bout") if weight else "",
                         "status": node.get("data-status") or ""})
    if not listings:
        return None
    return {"event_id": event_id, "event": title or event_id, "event_url": url, "fight_date": fight_date,
            "scheduled_start": official_start.isoformat(), "schedule_fetched_at": record["fetched_at"],
            "schedule_sha256": record["sha256"], "bouts": listings}


def forecast_upcoming(card, archive, snapshot, model, card_metadata, now):
    """Calculate a current forecast for independently scheduled, unstarted UFC matchups.

    Uses the current artifact and the frozen history only. On an unknown or
    too-old source, show a reason and no predicted probability. No writes.
    """
    if model["mode"] != "CURRENT_FORECAST":
        raise ValueError("INCOMPATIBLE_ARTIFACT: current forecasts need the current model")
    if pd.Timestamp(card["scheduled_start"]) <= now:
        raise ValueError("INVALID_CUTOFF: the earliest official card start has passed")
    if pd.Timestamp(card_metadata["calibration_cutoff"]) >= now:
        raise ValueError("INVALID_CUTOFF: current model uses labels unavailable at requested as-of time")
    fighters = load_fighters(snapshot)
    targets = []
    for listing in card["bouts"]:
        unsorted = []
        for key in ("fighter_1", "fighter_2"):
            name = listing[key]
            name_key = normalized_name(name)
            fighter_id = str(fighters.loc[name_key, "fighter_id"]) if name_key in fighters.index else ""
            unsorted.append((fighter_id, name))
        (id_a, name_a), (id_b, name_b) = sorted(unsorted, key=lambda item: (item[0] or "~", item[1]))
        targets.append({"event_id": card["event_id"], "bout_id": "ufc-com-" + listing["official_fight_id"],
                        "event": card["event"], "event_url": card["event_url"], "fight_date": card["fight_date"],
                        "scheduled_start": card["scheduled_start"], "bout_url": card["event_url"],
                        "cutoff_utc": now.isoformat(), "fighter_a": name_a, "fighter_b": name_b,
                        "fighter_a_id": id_a, "fighter_b_id": id_b, "weight_class": listing["weight_class"],
                        "identity_status": "verified" if id_a and id_b and id_a != id_b else "missing identity",
                        "scheduled_rounds": np.nan, "official_status": listing["status"]})
    targets = pd.DataFrame(targets).drop_duplicates("bout_id")
    features = build_features(archive.fillna({"fighter_a_id": "", "fighter_b_id": ""}), fighters, targets)
    output = targets.drop(columns="cutoff_utc").merge(features, on="bout_id", validate="one_to_one")
    statuses = output["official_status"].str.casefold()
    output.loc[~statuses.isin(["", "upcoming", "scheduled"]), "feature_status"] = "official bout is no longer scheduled"
    if (now.date() - pd.Timestamp(card_metadata["history_through"]).date()).days > MAX_ARCHIVE_AGE_DAYS:
        output.loc[output["feature_status"].eq("eligible"), "feature_status"] = "historical features too stale"
    eligible = output["feature_status"].eq("eligible")
    output["probability_a"] = np.nan
    output["raw_probability_a"] = np.nan
    if eligible.any():
        raw, predicted = predict(model, output.loc[eligible, FEATURES])
        output.loc[eligible, "raw_probability_a"] = raw
        output.loc[eligible, "probability_a"] = predicted
    output["probability_b"] = 1 - output["probability_a"]
    output["model_id"] = model["model_id"]
    output["mode"] = "CURRENT_FORECAST"
    output["prediction_id"] = model["model_id"] + "/" + output["bout_id"] + "/" + output["cutoff_utc"]
    return output


def parse_order_book(record, token_id, condition_id, now):
    """Verify native token, condition, age, and best visible bid/ask sizes in shares."""
    payload = json_response(record)
    if str(payload.get("asset_id")) != token_id or str(payload.get("market")) != condition_id:
        raise ValueError("INCOMPATIBLE_ARTIFACT: order-book token or condition mismatch")
    try:
        observed_at = pd.Timestamp(int(payload["timestamp"]), unit="ms", tz="UTC")
        retrieved_at = max(now, pd.Timestamp(record["fetched_at"]))
        age = (retrieved_at - observed_at).total_seconds() / 60
        bids = [(float(x["price"]), float(x["size"])) for x in payload.get("bids", [])]
        asks = [(float(x["price"]), float(x["size"])) for x in payload.get("asks", [])]
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError("SOURCE_UNAVAILABLE: invalid CLOB order book") from error
    bid, bid_size = max((bid for bid in bids if 0 < bid[0] < 1 and bid[1] > 0), default=(np.nan, 0))
    ask, ask_size = min((ask for ask in asks if 0 < ask[0] < 1 and ask[1] > 0), default=(np.nan, 0))
    status = "available"
    if not -1 <= age <= MAX_QUOTE_AGE_MINUTES:
        status = "stale or inconsistent source time"
    elif not np.isfinite(ask):
        status = "no valid ask"
    elif np.isfinite(bid) and bid >= ask:
        status = "crossed or locked order book"
    return {"bid": bid, "bid_size": bid_size, "ask": ask, "ask_size": ask_size,
            "observed": observed_at.isoformat(), "fetched": record["fetched_at"],
            "book_sha256": record["sha256"], "book_url": record["url"], "status": status}


def refresh_prices(card, forecasts, now):
    """Fetch current Gamma and each mapped token's book; preserve per-token failures."""
    if pd.Timestamp(card["scheduled_start"]) <= now:
        raise ValueError("INVALID_CUTOFF: the UFC schedule gate has passed")
    settings = {"tag_slug": "ufc", "closed": "false", "limit": 50, "order": "id", "ascending": "false"}
    markets = {}
    cursor = None
    for _ in range(3):
        if cursor:
            settings["after_cursor"] = cursor
        payload = json_response(request_record(GAMMA, settings))
        for event in payload["events"]:
            if event.get("closed"):
                continue
            for market in event.get("markets", []):
                if (market.get("sportsMarketType") == "moneyline" and not market.get("closed")
                        and market.get("acceptingOrders") and market_date_hints(event, market) == [card["fight_date"]]):
                    markets[str(market["id"])] = (event, market)
        cursor = payload.get("next_cursor")
        if not cursor:
            break

    matches = []
    for bout in forecasts.itertuples(index=False):
        if bout.official_status.casefold() not in {"", "upcoming", "scheduled"}:
            continue
        contenders = []
        for event, market in markets.values():
            names = parse_jsonish(market.get("outcomes"), [])
            tokens = parse_jsonish(market.get("clobTokenIds"), [])
            order = outcome_order(names, [bout.fighter_a, bout.fighter_b], market.get("description", ""))
            if order and len(tokens) == 2 and len(set(tokens)) == 2 and market.get("conditionId"):
                contenders.append((event, market, order, names, tokens))
        if len(contenders) != 1:
            continue
        event, market, (a, b), names, tokens = contenders[0]
        matches.append({"bout_id": bout.bout_id, "market_id": str(market["id"]), "market_url":
                        f"https://polymarket.com/event/{event['slug']}", "rules": market.get("description"),
                        "condition_id": market["conditionId"], "label_a": names[a], "label_b": names[b],
                        "token_a": str(tokens[a]), "token_b": str(tokens[b])})

    def fetch(outcome):
        token, condition = outcome
        record = request_record(CLOB, {"token_id": token})
        try:
            return parse_order_book(record, token, condition, now)
        except ValueError as error:
            return {"status": str(error), "fetched": record["fetched_at"]}

    requests = [(row[f"token_{side}"], row["condition_id"]) for row in matches for side in ("a", "b")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        books = dict(zip(requests, pool.map(fetch, requests)))
    for row in matches:
        for side in ("a", "b"):
            book = books[(row[f"token_{side}"], row["condition_id"])]
            row.update({f"{name}_{side}": value for name, value in book.items()})
    return pd.DataFrame(matches), utc_now()
