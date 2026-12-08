# UFC Edge Research

Matthew Cohen and Oliver Cherwin

Quantitative Methods and Data Analysis in Finance · American University

For our class project, we asked whether stats from earlier UFC fights
could help predict winners or find an edge against Polymarket after costs.

- **[Live website](https://ufc-edge-research.streamlit.app/)** opens the fight cards, Factors, and Backtest.
- **[Code](code/)** shows where the app starts, where each factor is calculated, and what to edit.
- **[Research](research/)** has the backtest, sources, four slides, and reproducible notebook.
- **[Website tour](docs/DEMO.md)** walks through a fight, the model inputs, and the results.

## What we found

The original model picked **442 of 698** winners on the test set.
Polymarket picked **475**. With experience-weighted paper stakes, the
2026 portion gained **$1,979.33** through November 21. The full
January 2025–November 2026 backtest lost **$1,308.81**.
[See the sample and results](research/#results)

## Run the website locally

Use Python 3.12 from this folder.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8501
```

Open [the local site](http://127.0.0.1:8501). Start with **Fight cards**,
then open **Factors** to see the inputs or **Backtest** to compare the two
years. [Run and deploy instructions](docs/RUNNING.md)
