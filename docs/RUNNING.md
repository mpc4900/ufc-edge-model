# Run the UFC site

[Project home](../README.md) · [Code](../code/) · [Research](../research/)

## Local setup

Use the [Python 3.12 setup in the project README](../README.md#run-the-website-locally).
The archived fight cards and backtest load from the bundled data.
**Current / Upcoming** uses UFC and Polymarket when their feeds respond.

To enable local research jobs, start a separate server on loopback.

```bash
UFC_RESEARCH_OPERATOR=1 python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8502
```

Operator jobs and results go to `work/jobs` and `work/runs`.
The shared site runs with operator controls disabled.

## Reproduce the research

```bash
python research_cli.py validate
python research_cli.py run
python research_cli.py match /tmp/ufc-market-audit.csv
python research_cli.py features /tmp/ufc-features.csv
python research_cli.py splits /tmp/ufc-splits.csv
python research_cli.py export research/runs/ufc-aaff0469ef0b55 /tmp/ufc-reproduction.zip
python -m ufc_research.model_upgrade
python -m ufc_research.context_study
```

The [reference pointer](../research/runs/reference.json) selects the
saved run. [Study dates and cost assumptions](../research/reference_config.json)
define the comparison. To collect a separate snapshot and run it, use
`python research_cli.py collect work/new_snapshot` followed by
`python research_cli.py --snapshot work/new_snapshot run`. Use
`--resume` on the collection command if it stops early.

For a current forecast, use the official future event ID in
`python research_cli.py current research/runs/ufc-aaff0469ef0b55 EVENT_ID /tmp/ufc-current.csv --quotes`.

## Streamlit Community Cloud

Open the [Streamlit workspace](https://share.streamlit.io/) and choose
**Create app**. Set the repository to `mpc4900/ufc-edge-model`, the branch to
`codex/ufc-research-website`, and the entry point to `app.py`.
Choose Python 3.12 and leave operator controls unset. Open **Backtest**
and **Factors** in a signed-out browser to verify public access.
[Streamlit's deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Docker

```bash
docker build -t ufc-edge-research .
docker run --rm -p 127.0.0.1:8501:8501 ufc-edge-research
```

The container uses Python 3.12 and serves the archived site on port 8501.
