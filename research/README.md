# Research & Results

[Project home](../README.md) · [Code](../code/) · [Data Used](data_used/)

## Presentation and notebook

- [Download the four-slide PowerPoint](https://raw.githubusercontent.com/mpc4900/ufc-edge-model/codex/ufc-research-website/research/deliverables/Cohen%20Matthew%20Cherwin%20Oliver%20Project.pptx)
- [View the matching PDF](deliverables/Cohen%20Matthew%20Cherwin%20Oliver%20Project.pdf)
- [Executed notebook](deliverables/Cohen%20Matthew%20Cherwin%20Oliver%20Project.ipynb)
- [Complete submission ZIP](deliverables/Cohen%20Matthew%20Cherwin%20Oliver%20Project.zip)

## Results

These are paper results after assumed costs. Experience weighting raises
stakes when both fighters have more prior UFC bouts with recorded stats.

| Backtest period | Settled bets | Experience-weighted P&L | Flat-stake P&L |
| --- | ---: | ---: | ---: |
| 2025 | 240 | −$3,288.14 | −$3,637.82 |
| 2026 through November 21 | 263 | +$1,979.33 | +$1,408.15 |
| Full backtest | 503 | −$1,308.81 | −$2,229.66 |

The forecast test covers 698 distinct fights across 80 cards. The
logistic model picked 442 winners. Polymarket picked 475 on those same
fights. The 2026 gains and the full-period loss come from the same
original model and stake rules.

[Explore the Backtest](https://ufc-edge-research.streamlit.app/?page=results) · [See the Factors](https://ufc-edge-research.streamlit.app/?page=factors)

## Data and method

We build each fighter's stats using earlier bouts and compare model
probabilities with archived Polymarket prices. We fit and choose the
model on earlier fights, then test it on the 2025–2026 sample.

- [Data sources and research method](DATA_SOURCES_AND_METHOD.md)
- [Model explanation](../docs/MODEL_EXPLANATION.md)
- [Data used in the model and backtest](data_used/) and [the saved test run](runs/ufc-aaff0469ef0b55/)
- [Backtest ledger](runs/ufc-aaff0469ef0b55/ledger.csv) and [forecast scores](runs/ufc-aaff0469ef0b55/forecast_scores.csv)
- [Earlier UFC 330 paper records](earlier_backtest/)
- [Verification report](../docs/VERIFICATION.md) and [reproduction commands](../docs/RUNNING.md)
