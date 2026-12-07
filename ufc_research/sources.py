"""Collect public records to a local resumable cache and freeze exact responses."""

import gzip
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import local

import requests

GAMMA = "https://gamma-api.polymarket.com/events/keyset"
HISTORY = "https://data-api.polymarket.com/v2/prices-history"
CLOB = "https://clob.polymarket.com/book"
UFC_ARCHIVE = "https://raw.githubusercontent.com/Greco1899/scrape_ufc_stats/"
UFC_REVISION = "35c0f2295ca3988d81a88d09fb6a0946b1b3e5f1"
UFC_TABLES = ("ufc_event_details", "ufc_fight_results", "ufc_fight_stats", "ufc_fighter_tott")
OPENAPI = "https://data-api.polymarket.com/v2/openapi.json"
ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "research" / "public_snapshot"
CACHE = ROOT / "work" / "requests"
HTTP = local()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def request_record(url, parameters=None):
    """GET a public source with a timeout and two bounded retries for transient errors.

    Returns the exact decoded response, URL, UTC retrieval time, status, and hash.
    The caller decides whether missing, partial or invalid data can be used.
    """
    if not hasattr(HTTP, "session"):
        HTTP.session = requests.Session()
        HTTP.session.headers["User-Agent"] = "UFC-Academic-Research/1.0"
    for attempt in range(3):
        try:
            response = HTTP.session.get(url, params=parameters, timeout=(4, 8))
            if response.status_code not in {429, 500, 502, 503, 504} or attempt == 2:
                return {"url": response.url, "status": response.status_code, "fetched_at": utc_now(),
                        "sha256": digest(response.content),
                        "body": response.content.decode("utf-8", errors="replace")}
        except requests.RequestException as error:
            if attempt == 2:
                return {"url": url, "status": 0, "fetched_at": utc_now(),
                        "sha256": None, "body": type(error).__name__}
        time.sleep(0.5 * (2 ** attempt))


def collect_request(cache, url, parameters=None):
    parameters = parameters or {}
    key = digest(json.dumps([url, parameters], sort_keys=True).encode())
    path = cache / f"{key}.json.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as file:
            return json.load(file)
    record = request_record(url, parameters)
    record.update({"request_id": key, "parameters": parameters})
    if record["status"] == 200:
        cache.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        write_gzip(temporary, json.dumps(record).encode())
        os.replace(temporary, path)
    return record


def write_gzip(path, data):
    path.write_bytes(gzip.compress(data, mtime=0))


def save_records(path, records):
    lines = [json.dumps(record, separators=(",", ":"), ensure_ascii=False) for record in records]
    write_gzip(path, ("\n".join(lines) + "\n").encode())


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def json_response(record):
    if record["status"] != 200:
        raise ValueError(f"SOURCE_UNAVAILABLE ({record['status']}): {record['url'].split('?')[0]}")
    try:
        return json.loads(record["body"])
    except ValueError as error:
        raise ValueError(f"SOURCE_UNAVAILABLE (invalid JSON): {record['url'].split('?')[0]}") from error


def collect_inventory(destination, cache=CACHE):
    """Write UFCStats mirror inputs and all keyset pages reached using the UFC tag.

    No Polymarket tag query is assumed to be a census of all UFC markets.
    """
    destination.mkdir(parents=True, exist_ok=True)
    files = [(name, UFC_ARCHIVE + UFC_REVISION + "/" + name + ".csv") for name in UFC_TABLES]
    with ThreadPoolExecutor(max_workers=4) as pool:
        inputs = list(pool.map(lambda item: collect_request(cache, item[1]), files))
    for (name, _), record in zip(files, inputs):
        if record["status"] != 200 or not record["body"].splitlines()[0].endswith(("URL", "GROUND", "LOCATION")):
            raise ValueError(f"SOURCE_UNAVAILABLE: {name}")
        write_gzip(destination / f"{name}.csv.gz", record["body"].encode())
    metadata = [{k: v for k, v in record.items() if k != "body"} for record in inputs]
    (destination / "ufc_requests.json").write_text(json.dumps(metadata, indent=2) + "\n")
    spec = collect_request(cache, OPENAPI)
    json_response(spec)
    save_records(destination / "api_schema.jsonl.gz", [spec])

    pages = []
    cursor = None
    seen = set()
    while True:
        parameters = {"tag_slug": "ufc", "limit": 50, "order": "id", "ascending": "true"}
        if cursor:
            parameters["after_cursor"] = cursor
        record = collect_request(cache, GAMMA, parameters)
        payload = json_response(record)
        if not isinstance(payload.get("events"), list):
            raise ValueError("SOURCE_UNAVAILABLE: expected Gamma events envelope")
        pages.append(record)
        print(f"Gamma page {len(pages)}: {len(payload['events'])} event objects", flush=True)
        cursor = payload.get("next_cursor")
        if not cursor:
            break
        if cursor in seen or len(pages) >= 100:
            raise ValueError("Gamma collection incomplete: repeated cursor or page bound")
        seen.add(cursor)
    save_records(destination / "gamma.jsonl.gz", pages)


def collect_histories(destination, requests, cache=CACHE):
    """Fetch each requested outcome token and as-of second, with a bounded worker pool.

    Each accepted response retains the original payload. A second query is
    allowed when the most recent bucket overlaps the prediction cutoff.
    """
    def fetch(outcome_request):
        token_id, cutoff = outcome_request
        cursor_second = cutoff - 1
        records = []
        for _ in range(2):
            record = collect_request(cache, HISTORY, {"token_id": token_id, "as_of": cursor_second})
            records.append({**record, "token_id": token_id, "cutoff_epoch": cutoff})
            if record["status"] != 200:
                break
            payload = json_response(record)
            points = payload.get("data", [])
            if len(points) != 1:
                break
            point = points[0]
            if point["timestamp"] + point["resolution_seconds"] <= cutoff:
                break
            cursor_second = int(point["timestamp"]) - 1
        return records

    requests = sorted(set(requests))
    all_records = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, history in enumerate(pool.map(fetch, requests), 1):
            all_records.extend(history)
            if index % 100 == 0 or index == len(requests):
                print(f"Price requests completed: {index}/{len(requests)} outcome/cutoff pairs", flush=True)
    save_records(destination / "history.jsonl.gz", all_records)


def seal_snapshot(destination):
    inputs = {path.name: file_hash(path) for path in sorted(destination.iterdir())
              if path.is_file() and path.name != "manifest.json"}
    manifest = {"snapshot_id": "public-" + digest(json.dumps(inputs, sort_keys=True).encode())[:12],
                "created_at": utc_now(), "ufcstats_mirror_revision": UFC_REVISION, "files": inputs}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_snapshot(destination):
    """Verify the frozen input file hashes without making source requests."""
    manifest = json.loads((destination / "manifest.json").read_text())
    required = {f"{name}.csv.gz" for name in UFC_TABLES} | {
        "ufc_requests.json", "api_schema.jsonl.gz", "gamma.jsonl.gz", "history.jsonl.gz"
    }
    if not required.issubset(manifest["files"]):
        raise ValueError("INCOMPATIBLE_ARTIFACT: incomplete snapshot manifest")
    for name, checksum in manifest["files"].items():
        if Path(name).name != name or file_hash(destination / name) != checksum:
            raise ValueError(f"INCOMPATIBLE_ARTIFACT: input checksum mismatch for {name}")
    expected_id = "public-" + digest(json.dumps(manifest["files"], sort_keys=True).encode())[:12]
    if manifest["snapshot_id"] != expected_id:
        raise ValueError("INCOMPATIBLE_ARTIFACT: snapshot ID does not match its inputs")
    return manifest
