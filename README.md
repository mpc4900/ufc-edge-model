# UFC Edge Research

Matthew Cohen and Oliver Cherwin · American University · Quantitative Methods
and Data Analysis in Finance · Fall 2026

The Streamlit site compares a statistics-only UFC win forecast with Polymarket,
shows the exact inputs for individual fights, and presents a frozen
chronological research run. The default dashboard opens on completed fights
and works offline. Current / Upcoming uses the official UFC card and public
Polymarket order books when available.

## Start the site

Use Python 3.12 from the project folder.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) on the same machine. The
health endpoint is `http://127.0.0.1:8501/_stcore/health`. See
[the demo guide](docs/DEMO.md) for event, fight, quote and research views.

To enable the local operator workflow, start a loopback-only instance.

```bash
UFC_RESEARCH_OPERATOR=1 python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8502
```

Operator runs and stage reports go to `work/runs` and `work/jobs`. These
persist on the local disk. An identical completed run can be reused. An
interrupted operation can be submitted again from the frozen inputs. The
default shared site disables persistent operator actions.

## Reproduce or collect

```bash
python research_cli.py validate
python research_cli.py run
python research_cli.py match /tmp/ufc-market-audit.csv
python research_cli.py features /tmp/ufc-features.csv
python research_cli.py splits /tmp/ufc-splits.csv
python research_cli.py export research/runs/ufc-aaff0469ef0b55 /tmp/ufc-reproduction.zip
```

The frozen pointer is `research/runs/reference.json`. Use
`python research_cli.py collect work/new_snapshot` to collect a separate
snapshot and `--resume` after interruption. For its analysis use
`python research_cli.py --snapshot work/new_snapshot run`. The reference's
December 2026 coverage, features, costs and date splits are in
`research/reference_config.json`; changes create a different run ID.

For an officially listed future event use, for example,
`python research_cli.py current research/runs/ufc-aaff0469ef0b55 ufc-335 /tmp/ufc-335.csv --quotes`
while UFC 335 is upcoming. Invocation after the start gate or with no
official futures available reports the source/schedule reason.

## Model research

Open [Factors](http://127.0.0.1:8501/?page=factors) to walk through each
input of the original model. The [further factor research](http://127.0.0.1:8501/?page=factors&study=context) covers
pre-UFC records, venue history and the fight-week source audit. Compare the
context regression with Polymarket, the published forecast and a fair coin.
Run both experiments offline from the bundled data.

[Backtest](http://127.0.0.1:8501/?page=results) compares experience-weighted
and flat stakes on the original model across the full test and each year.
Experience weighting uses the smaller
of the two fighters' prior UFC bout counts with recorded stats.

```bash
python -m ufc_research.context_study
python -m ufc_research.model_upgrade
```

Both studies use rolling validation before the 2025–2026 evaluation.
The site shows matched-fight scores, cash committed, paper returns, and the
calculation behind individual forecasts. Download the experiment manifest
and predictions to record the model version, frozen inputs, and code hashes.
The methodology and source revisions are in [Sources](research/SOURCES.md).

## Docker or Streamlit Community Cloud

```bash
docker build -t ufc-edge-research .
docker run --rm -p 127.0.0.1:8501:8501 ufc-edge-research
```

The container uses Python 3.12 and health-checks Streamlit on port 8501. No
credentials or mounted data are needed to serve the bundled read-only run.
On Streamlit Community Cloud, create an app from this repository, choose
branch `codex/ufc-research-website`, entry point `app.py`, Python 3.12, and
the desired audience. This step requires access to a hosting workspace.
No external site is implied by the local address.

For a public deployment, sign in to [Streamlit Community Cloud](https://share.streamlit.io/),
choose **Create app**, and deploy `mpc4900/ufc-edge-model` from GitHub using
the branch and entry point above. Leave `UFC_RESEARCH_OPERATOR` unset.
Open **Backtest** and **Factors** in a signed-out browser to check public access.

## Study and submission

- [Sources and legacy audit](research/SOURCES.md)
- [Walkthrough](docs/CODE_WALKTHROUGH.md), [model explanation](docs/MODEL_EXPLANATION.md),
  [modification guide](docs/HOW_TO_MODIFY_THE_PROJECT.md), and [defense guide](docs/PROJECT_DEFENSE.md)
- [Worked example](docs/WORKED_EXAMPLE.md) and
  [verification report](docs/VERIFICATION.md)
- [Assignment materials and sharing instructions](docs/SUBMISSION.md)

The old root-level workbook runner, Excel export and artifacts belong to the
legacy build. Their numbers do not enter the website's reference result.
