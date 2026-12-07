"""Create standalone plots from the checked reference outputs."""

import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from ufc_research.models import MODEL_LABELS
from ufc_research.runs import REFERENCE, load_run

COLORS = ("#181a1b", "#b32e2e", "#446777", "#a66a27")


def main():
    key = json.loads((REFERENCE / "reference.json").read_text())["run_id"]
    run = load_run(REFERENCE / key, ["calibration", "ledger", "robustness"])
    target = Path("work/reference_figures")
    target.mkdir(parents=True, exist_ok=True)
    figures_dir = Path("research/deliverables")
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for ix, (name, bins) in enumerate(run["calibration"].groupby("model_type", sort=False)):
        ax.plot(bins.mean_probability, bins.observed_win_rate, color=COLORS[ix], linewidth=1.5,
                label=MODEL_LABELS.get(name, "Polymarket proxy"))
        ax.scatter(bins.mean_probability, bins.observed_win_rate, color=COLORS[ix], s=10 + bins["n"] * 0.7)
    ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=0.9)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean win probability in bin", ylabel="Observed win rate",
           title="Calibration on the common final test")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False)
    fig.text(0.14, 0.013, f"{key} · Point areas scale with bin counts", color="#666666", fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(target / "calibration.png", dpi=175)
    plt.close(fig)

    ledger = run["ledger"].query("settlement_status == 'settled'")
    cash = ledger.groupby("fight_date").net_profit.sum().cumsum()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(pd.to_datetime(cash.index), cash.values, color=COLORS[1], linewidth=2)
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set(title="Cumulative fixed-budget simulation", xlabel="UFC card date", ylabel="Net cash P&L (USD)")
    fig.text(0.14, 0.014, f"{key} · Indicative entry prices with assumed friction", color="#666666", fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(target / "cumulative_cash.png", dpi=175)
    plt.close(fig)

    grid = run["robustness"].loc[run["robustness"]["scenario"].str.startswith("flat friction")]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([text.split("$")[1].split("/")[0] for text in grid["scenario"]], 100 * grid["estimate"], color=COLORS[1])
    ax.axhline(0, color="#777777", linewidth=0.8)
    ax.set(title="Sensitivity to assumed entry friction", xlabel="Assumed USD per share", ylabel="Net ROI (%)")
    fig.tight_layout()
    fig.savefig(target / "cost_sensitivity.png", dpi=175)
    plt.close(fig)
    with ZipFile(figures_dir / "Reference Figures.zip", "w", ZIP_DEFLATED) as package:
        for path in sorted(target.glob("*.png")):
            package.write(path, path.name)
        package.writestr("run_id.txt", key + "\n")


if __name__ == "__main__":
    main()
