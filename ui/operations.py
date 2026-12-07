"""Local operator controls and audited research downloads."""

import fcntl
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from ufc_research import data, exports, features, live, runs, sources
from ui.dashboard import now_utc
from ui.shared import audit_table, display_table, download_csv, page_heading, reference_manifest

SUBMISSION_STEM = "Cohen Matthew Cherwin Oliver Project"


def local_operator():
    """Only an explicit operator process bound to loopback may persist runs."""
    return os.getenv("UFC_RESEARCH_OPERATOR") == "1" and st.get_option("server.address") in ("127.0.0.1", "::1")


def job_reports():
    records = []
    jobs = runs.OPERATIONS / "jobs"
    for path in sorted(jobs.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)[:12]:
        job = json.loads(path.read_text())
        if job["status"] == "running":
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    job["status"] = "interrupted"
        records.append(job)
    return records


def run_page(run, folder, models):
    page_heading("Run Analysis", "Validate the frozen inputs or start an isolated local analysis using saved public records.")
    snapshot = json.loads((sources.SNAPSHOT / "manifest.json").read_text())
    st.caption(f"Snapshot {snapshot['snapshot_id']} · {len(snapshot['files'])} inputs · "
               f"{run['metrics']['counts']['unique_ufc_bouts']:,} archived UFC bouts.")
    if st.button("Validate source snapshot"):
        with st.status("Checking frozen input hashes…", expanded=True) as status:
            try:
                manifest = sources.validate_snapshot(sources.SNAPSHOT)
                st.session_state["snapshot_validation"] = f"Verified {len(manifest['files'])} files for {manifest['snapshot_id']}."
                status.update(label="Source snapshot validated", state="complete")
            except (ValueError, OSError) as error:
                st.session_state["snapshot_validation"] = str(error)
                status.update(label="Source snapshot failed validation", state="error")
    if "snapshot_validation" in st.session_state:
        st.write(st.session_state["snapshot_validation"])
    st.subheader("Bounded local operations")
    enabled = local_operator()
    if not enabled:
        st.info("Shared view. Enable local operator controls by starting a loopback-only server with the command below.")
        st.code("UFC_RESEARCH_OPERATOR=1 python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501",
                language="bash")
    jobs = ["Match markets and bouts", "Build historical features", "Prepare chronological splits",
            "Train and evaluate model set", "Run research pipeline", "Generate current forecasts",
            "Export selected research run"]
    with st.form("operator_job"):
        operation = st.selectbox("Operation", jobs)
        st.caption("The full pipeline reads the frozen inputs and produces a separate, checksummed run. "
                   "An identical completed exploratory configuration reuses existing artifacts.")
        config = run["config"].copy()
        costs = st.number_input("Exploratory entry friction per share", 0.0, 0.50, float(config["cost_per_share"]), 0.01)
        execute = st.form_submit_button("Start operation", disabled=not enabled)
    if execute:
        config.update(cost_per_share=costs, name="Local operator scenario")
        with st.status("Running " + operation.lower() + "…", expanded=True) as status:
            try:
                manifest = sources.validate_snapshot(sources.SNAPSHOT)
                st.write(f"Validated {len(manifest['files'])} input hashes.")
                if operation in (jobs[3], jobs[4]):
                    output = runs.run_research(sources.SNAPSHOT, config, run_root=runs.OPERATIONS / "runs",
                                               report=lambda name, count, elapsed: st.write(
                                                   f"{elapsed:.2f}s · {name}" + (f" · {count:,} records" if count else "")))
                    st.session_state["operation_result"] = (f"Completed run {output.name}. Select it in the sidebar.", None, None)
                elif operation == jobs[5]:
                    cards = live.upcoming_cards(now_utc())
                    if not cards:
                        raise ValueError("SOURCE_UNAVAILABLE: no official upcoming card with a start time")
                    batch = live.forecast_upcoming(cards[0], run["bouts"], sources.SNAPSHOT, models["current"],
                                                   run["model_cards"]["current"], now_utc())
                    st.session_state["operation_result"] = (f"Calculated {int(batch['probability_a'].notna().sum())} "
                        f"forecasts across {len(batch)} bouts on {cards[0]['event']}.",
                        exports.csv_bytes(batch), "current-forecasts.csv")
                elif operation == jobs[6]:
                    payload = exports.reproduction_bundle(sources.SNAPSHOT, folder)
                    st.session_state["operation_result"] = (f"Packaged {folder.name}.",
                                                           payload, f"{folder.name}-reproduction.zip")
                else:
                    bouts, fighters, _ = data.read_bouts(sources.SNAPSHOT)
                    if operation == jobs[0]:
                        market, _ = data.inventory(sources.SNAPSHOT)
                        output = data.match_markets(market, bouts)
                        count = int(output["status"].eq("verified").sum())
                        summary = f"Verified {count:,} market records from {len(output):,} reviewed markets."
                    else:
                        output = features.build_features(bouts, fighters, min_prior=config["min_prior_bouts_each"])
                        summary = f"Reconstructed {len(output):,} frozen feature rows."
                        if operation == jobs[2]:
                            output = runs.create_splits(bouts.drop(columns="cutoff_utc").merge(
                                output, on="bout_id", validate="one_to_one"), config)
                            summary = f"Prepared {len(output):,} nonoverlapping bout split assignments."
                    st.session_state["operation_result"] = (summary, exports.csv_bytes(output), "operator-output.csv")
                status.update(label="Operation completed", state="complete")
            except (OSError, ValueError, KeyError) as error:
                st.session_state["operation_result"] = (str(error), None, None)
                status.update(label="Operation requires attention", state="error")
    if "operation_result" in st.session_state:
        label, payload, filename = st.session_state["operation_result"]
        st.write(label)
        if payload is not None:
            st.download_button("Download operation output", payload, filename, on_click="ignore")
    if enabled:
        st.subheader("Persisted pipeline jobs")
        for job in job_reports():
            with st.expander(f"{job['job_id']} · {job['status']} · {job['elapsed_seconds']:.2f}s"):
                display_table(pd.DataFrame(job["stages"]))
                if job["error"]:
                    st.error(job["error"])
                if job["status"] == "interrupted":
                    st.caption("Submit the same operation and settings to restart from frozen inputs.")


def data_page(run, folder):
    page_heading("Data & Downloads", "Review the frozen data trail and take the reproducible evidence with you.")
    metrics = run["metrics"]
    counts = metrics["counts"]
    funnel = [
        ("Polymarket event objects", counts["gamma_events"]),
        ("Unique Gamma markets", counts["unique_markets"]),
        ("Intended winner candidates", counts["winner_candidates"]),
        ("Dated candidate keys", counts["dated_candidate_keys"]),
        ("Verified distinct UFC bouts with a market", counts["verified_market_bouts"]),
        ("Verified bouts with paired eligible quotes", counts["paired_quote_bouts"]),
        ("Paired eligible quotes and historical features", counts["paired_price_bouts_with_eligible_features"]),
        ("Common final forecast test", metrics["test"]["common_bouts"]),
        ("Selected simulated positions", metrics["economic"]["positions"]),
    ]
    display_table(pd.DataFrame(funnel, columns=["Stage", "Records"]), height=356)
    st.caption(f"{counts['ufc_cards']} UFCStats cards and {counts['unique_ufc_bouts']:,} unique UFCStats bouts support "
               f"the underlying archive. The market inventory is a UFC-tag query. V2 history returned "
               f"{counts['history_requests']:,} outcome requests, with {counts['history_request_errors']:,} HTTP request errors.")
    audit_tab, dictionary_tab, exports_tab = st.tabs(["Matching & quote review", "Data dictionary", "Reproduction downloads"])
    with audit_tab:
        with st.spinner("Reading frozen market review…"):
            audit = audit_table(str(folder), reference_manifest(folder))
        choices = ["Winner candidates", "Verified", "Needs review", "All markets"]
        filter_by = st.selectbox("Audit view", choices)
        text = st.text_input("Search market question, ID or reason")
        if filter_by == choices[0]:
            audit = audit[audit["winner_candidate"]]
        elif filter_by == choices[1]:
            audit = audit[audit["status"].eq("verified")]
        elif filter_by == choices[2]:
            audit = audit[audit["status"].eq("review")]
        if text:
            combined = (audit["question"].fillna("") + " " + audit["market_id"].fillna("") + " " + audit["reason"].fillna(""))
            audit = audit[combined.str.contains(text, regex=False, case=False)]
        st.caption(f"{len(audit):,} rows in this audit view.")
        fields = ["market_id", "question", "status", "reason", "matched_date_hints", "quote_status",
                  "age_hours_a", "age_hours_b", "market_url"]
        display_table(audit[fields], height=380,
                      column_config={"market_url": st.column_config.LinkColumn("Source contract")})
        download_csv("Download filtered audit", audit, f"{folder.name}-filtered-market-audit.csv")
    with dictionary_tab:
        display_table(run["dictionary"], height=430)
        download_csv("Download dictionary", run["dictionary"], f"{folder.name}-data-dictionary.csv")
        rollup = run["data"].groupby("feature_status", dropna=False).size().rename("Bouts").reset_index()
        display_table(rollup)
    with exports_tab:
        st.markdown(f"**Reference and run provenance** · `{folder.name}`")
        st.code("python -m pip install -r requirements.txt\npython research_cli.py validate\n"
                "python research_cli.py run\npython -m streamlit run app.py --server.port=8501", language="bash")
        st.caption(f"Built with Python {run['manifest']['python_version']}. "
                   "Run manifests contain the source version, file hashes, feature schema, and dependency versions.")
        options = {
            "Combined historical market/price review": "combined_market_prices.csv.gz",
            "Verified bout-level analysis data": "bout_analysis.csv.gz",
            "Historical features": "features.csv.gz", "Chronological split manifest": "splits.csv.gz",
            "Predictions": "predictions.csv.gz", "Position ledger": "ledger.csv", "Forecast scores": "forecast_scores.csv",
            "Robustness scenarios": "robustness.csv", "Metrics and counts": "metrics.json",
            "Model cards": "model_cards.json", "Run configuration": "config.json", "Run manifest and checksums": "manifest.json",
        }
        pick = st.selectbox("Download artifact", list(options))
        artifact = folder / options[pick]
        st.download_button(f"Download {pick.lower()}", artifact.read_bytes(), f"{folder.name}-{artifact.name}",
                           on_click="ignore")
        if st.button("Prepare source and reproduction package"):
            with st.spinner("Packing the trusted code, snapshot and selected run…"):
                payload = exports.reproduction_bundle(sources.SNAPSHOT, folder)
            st.download_button("Download source and reproduction package", payload, f"{folder.name}-reproduction.zip",
                               "application/zip", on_click="ignore")
        submission_root = sources.ROOT / "research" / "deliverables"
        deliverables = {
            "Executed notebook": ".ipynb", "Editable PowerPoint": ".pptx",
            "Presentation PDF": ".pdf", "Notebook and data submission ZIP": ".zip",
        }
        for label, suffix in deliverables.items():
            file = submission_root / (SUBMISSION_STEM + suffix)
            if file.is_file() and run["manifest"]["mode"] == "REFERENCE_RESEARCH":
                st.download_button("Download " + label, file.read_bytes(), file.name, on_click="ignore")
        figures = submission_root / "Reference Figures.zip"
        if figures.is_file() and run["manifest"]["mode"] == "REFERENCE_RESEARCH":
            st.download_button("Download reference figures", figures.read_bytes(), figures.name, on_click="ignore")
        if not (submission_root / (SUBMISSION_STEM + ".pptx")).is_file():
            st.caption("Academic exports appear here after website verification.")
    with st.expander("Snapshot identities and checksums"):
        st.json(json.loads((sources.SNAPSHOT / "manifest.json").read_text()))
        st.json(run["manifest"])
