# Main Code

[Project home](../README.md) · [Data Used](../research/data_used/) · [Research & Results](../research/)

[Download Main Code ZIP](https://github.com/mpc4900/ufc-edge-model/releases/download/submission/Main-Code.zip) for
the Python files, saved model, data, and setup instructions in one folder.

Start with [`app.py`](../app.py). It loads the saved run, sets up the
sidebar, and opens the page you choose.

| I want to understand or change… | Open |
| --- | --- |
| The pages, charts, and labels | [`ui/`](../ui/) |
| The Factors page and its explanations | [`ui/factors.py`](../ui/factors.py) |
| Which past fights go into each factor | [`ufc_research/features.py`](../ufc_research/features.py) |
| How we train and calibrate the model | [`ufc_research/models.py`](../ufc_research/models.py) |
| How we pick paper bets and count gains and losses | [`ufc_research/finance.py`](../ufc_research/finance.py) |
| How experience changes the paper stake | [`ufc_research/sizing.py`](../ufc_research/sizing.py) |
| How the historical analysis runs from start to finish | [`research_cli.py`](../research_cli.py) and [`ufc_research/runs.py`](../ufc_research/runs.py) |

## Try it yourself

Open **Factors**, pick a factor, and find its description in `ui/factors.py`.
Then find the calculation in `ufc_research/features.py`. This lets you
follow one number from the website to the Python that creates it.

Use the [worked fight example](../docs/WORKED_EXAMPLE.md) to trace an actual
prediction. The [code walkthrough](../docs/CODE_WALKTHROUGH.md) and
[editing guide](../docs/HOW_TO_MODIFY_THE_PROJECT.md) cover the rest.

```bash
python research_cli.py validate
python -m pip install pytest
python -m pytest -q
```

See [running and deploying](../docs/RUNNING.md) for setup, build and replay commands.
