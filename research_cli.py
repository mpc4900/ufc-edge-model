"""Command-line entry point for the UFC research project."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ufc_research import data, exports, features, live, runs, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=sources.SNAPSHOT)
    parser.add_argument("--config", type=Path, default=runs.CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate")
    collection = commands.add_parser("collect")
    collection.add_argument("new_directory", type=Path)
    collection.add_argument("--resume", action="store_true", help="Reuse cached responses for this new snapshot")
    commands.add_parser("match").add_argument("output", type=Path)
    commands.add_parser("features").add_argument("output", type=Path)
    commands.add_parser("splits").add_argument("output", type=Path)
    build = commands.add_parser("run")
    build.add_argument("--out", type=Path, default=runs.OPERATIONS / "runs")
    build.add_argument("--reference", action="store_true", help="Label a newly generated artifact as reference")
    current = commands.add_parser("current")
    current.add_argument("run", type=Path)
    current.add_argument("event_id")
    current.add_argument("output", type=Path)
    current.add_argument("--quotes", action="store_true")
    export = commands.add_parser("export")
    export.add_argument("run", type=Path)
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "collect":
        target = args.new_directory.resolve()
        if target == sources.SNAPSHOT or (target / "manifest.json").exists():
            parser.error("Choose a new, unsealed snapshot directory")
        if target.exists() and any(target.iterdir()) and not args.resume:
            parser.error("Use a new directory or --resume for an interrupted collection")
        cache = target.parent / f".{target.name}-requests"
        sources.collect_inventory(target, cache)
        bouts, _, _ = data.read_bouts(target)
        markets, _ = data.inventory(target)
        audit = data.match_markets(markets, bouts)
        sources.collect_histories(target, data.quote_requests(audit), cache)
        print(json.dumps(sources.seal_snapshot(target), indent=2))
        return

    snapshot = sources.validate_snapshot(args.snapshot)
    config = runs.configuration(args.config)
    if args.command == "validate":
        print(json.dumps(snapshot, indent=2))
    elif args.command == "run":
        folder = runs.run_research(args.snapshot, config, run_root=args.out,
                                   mode="REFERENCE_RESEARCH" if args.reference else "EXPLORATORY",
                                   report=lambda name, count, seconds: print(f"{seconds:>6.2f}s  {name}  {count or ''}",
                                                                             flush=True))
        if args.reference:
            pointer = args.out / "reference.json"
            try:
                with pointer.open("x", encoding="utf-8") as file:
                    json.dump({"run_id": folder.name}, file)
                    file.write("\n")
            except FileExistsError:
                print(f"Reference pointer already exists at {pointer}.")
        print(folder)
    elif args.command in {"match", "features", "splits"}:
        bouts, fighters, _ = data.read_bouts(args.snapshot)
        if args.command == "match":
            markets, _ = data.inventory(args.snapshot)
            audit = data.match_markets(markets, bouts)
            table, _, _ = data.attach_prices(args.snapshot, audit, config["quote_age_hours"])
        else:
            table = features.build_features(bouts, fighters, min_prior=config["min_prior_bouts_each"])
            if args.command == "splits":
                meta = bouts.drop(columns="cutoff_utc").merge(table, on="bout_id", validate="one_to_one")
                table = runs.create_splits(meta, config)
        table.to_csv(args.output, index=False)
        print(f"{len(table)} rows saved to {args.output}")
    elif args.command == "current":
        loaded = runs.load_run(args.run, ["bouts"])
        models = runs.load_models(args.run, loaded["manifest"])
        if snapshot["snapshot_id"] != loaded["manifest"]["snapshot_id"]:
            raise ValueError("INCOMPATIBLE_ARTIFACT: current model and snapshot differ")
        now = pd.Timestamp.now(tz="UTC")
        card = next((item for item in live.upcoming_cards(now) if item["event_id"] == args.event_id), None)
        if not card:
            raise ValueError("SOURCE_UNAVAILABLE: no matching verified upcoming card")
        frame = live.forecast_upcoming(card, loaded["bouts"], args.snapshot, models["current"],
                                       loaded["model_cards"]["current"], now)
        if args.quotes:
            prices, fetched = live.refresh_prices(card, frame, pd.Timestamp.now(tz="UTC"))
            if not prices.empty:
                frame = frame.merge(prices, on="bout_id", how="left", validate="one_to_one")
            print(f"Book refresh completed {fetched}: {len(prices)} matched contracts")
        frame.to_csv(args.output, index=False)
        print(f"{len(frame)} bouts saved to {args.output}")
    else:
        manifest = runs.verify_artifacts(args.run)
        if snapshot["snapshot_id"] != manifest["snapshot_id"]:
            raise ValueError("INCOMPATIBLE_ARTIFACT: export run and snapshot differ")
        args.output.write_bytes(exports.reproduction_bundle(args.snapshot, args.run))
        print(args.output)


if __name__ == "__main__":
    main()
