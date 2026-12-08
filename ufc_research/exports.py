"""Make read-only downloads from the selected study or fight."""

import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from ufc_research.features import FEATURES, earlier_bouts
from ufc_research.sources import ROOT, read_records


def primitive(value):
    """Convert dataframe values to JSON primitives, keeping unavailable data null."""
    if isinstance(value, dict):
        return {str(key): primitive(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [primitive(item) for item in value]
    if isinstance(value, np.generic):
        return primitive(value.item())
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def json_bytes(value):
    return (json.dumps(primitive(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")


def zip_bytes(files):
    output = io.BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return output.getvalue()


def fight_evidence(row, archive, config, manifest, snapshot, explanation, ledger_row=None):
    """Bundle exact saved inputs, both fighters' eligible histories and original requests."""
    row = dict(row)
    cutoff = row["cutoff_utc"]
    identifiers = {row.get("quote_raw_id_a"), row.get("quote_raw_id_b")}
    sources = {}
    if row.get("mode") != "CURRENT_FORECAST":
        raw_prices = [record for record in read_records(snapshot / "history.jsonl.gz")
                      if record["request_id"] in identifiers]
        gamma_id = row.get("gamma_raw_id")
        if isinstance(gamma_id, str) and gamma_id:
            gamma_pages = [record for record in read_records(snapshot / "gamma.jsonl.gz") if record["request_id"] == gamma_id]
            for source in gamma_pages:
                payload = json.loads(source["body"])
                for event in payload["events"]:
                    for market in event.get("markets", []):
                        if str(market.get("id")) == row.get("market_id"):
                            sources["market.json"] = json_bytes({"event_id": event["id"], "event_title": event["title"],
                                                                 "gamma_page_sha256": source["sha256"], "market": market})
        sources["quote_requests.json"] = json_bytes(raw_prices)
    for side in ("a", "b"):
        fighter_id = row.get(f"fighter_{side}_id")
        history = earlier_bouts(archive, fighter_id, cutoff) if isinstance(fighter_id, str) and fighter_id else archive.head(0)
        sources[f"fighter_{side}_prior_bouts.csv"] = csv_bytes(history)
    return zip_bytes({
        "fight.json": json_bytes(row), "features.json": json_bytes({"order": FEATURES,
                                                                    "values": [row.get(name) for name in FEATURES]}),
        "model_calculation.json": json_bytes(explanation), "strategy_decision.json": json_bytes(ledger_row),
        "config.json": json_bytes(config), "run_manifest.json": json_bytes(manifest), **sources,
    })


def reproduction_bundle(snapshot, run_path=None, extra_paths=()):
    """Package the selected inputs/run using the same layout as a clean checkout."""
    paths = [ROOT / name for name in ("app.py", "model_engine.py", "research_cli.py", "requirements.txt",
             "research-requirements.txt", "Dockerfile", "README.md", "pytest.ini", "code/README.md",
             "research/README.md", "research/data_used/README.md", "research/SOURCES.md",
             "research/DATA_SOURCES_AND_METHOD.md",
             "research/reference_config.json", "research/LICENSE-UFCStats-mirror.txt")]
    paths.extend(sorted((ROOT / "ufc_research").glob("*.py")))
    paths.extend(sorted((ROOT / "ui").glob("*.py")))
    paths.extend(sorted((ROOT / "ui").glob("*.css")))
    paths.extend(sorted((ROOT / "ui" / "assets").glob("*.jpg")))
    paths.extend(sorted((ROOT / "research" / "prefight").glob("*")))
    paths.extend(sorted((ROOT / "research" / "earlier_backtest").glob("*")))
    paths.extend(sorted((ROOT / "docs").glob("*.md")))
    paths.extend(sorted((ROOT / "docs").glob("*.json")))
    paths.extend(sorted((ROOT / "scripts").glob("*.py")))
    paths.extend(sorted((ROOT / "tests").glob("*.py")))
    paths.extend(sorted((ROOT / ".streamlit").glob("*.toml")))
    paths.extend(extra_paths)
    files = {str(Path(path).resolve().relative_to(ROOT)): Path(path).read_bytes()
             for path in paths if Path(path).is_file()}
    for path in sorted(Path(snapshot).iterdir()):
        if path.is_file():
            files[f"research/public_snapshot/{path.name}"] = path.read_bytes()
    if run_path:
        folder = Path(run_path)
        for path in sorted(folder.iterdir()):
            if path.is_file():
                files[f"research/runs/{folder.name}/{path.name}"] = path.read_bytes()
        files["research/runs/reference.json"] = json_bytes({"run_id": folder.name})
        files["research/reference_config.json"] = (folder / "config.json").read_bytes()
    return zip_bytes(files)
