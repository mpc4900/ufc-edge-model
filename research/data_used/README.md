# Data Used

[Project home](../../README.md) · [Research & Results](../)

The presentation and Backtest use the saved run `ufc-aaff0469ef0b55`.
The test compared the model with Polymarket on 698 fights across 80 cards
from January 11, 2025 through November 21, 2026.

## Original source files

| Data | How we used it | Files |
| --- | --- | --- |
| UFCStats | Matched dated fights, recorded winners, and calculated pre-fight stats from earlier bouts | [Event details](../public_snapshot/ufc_event_details.csv.gz), [fight results](../public_snapshot/ufc_fight_results.csv.gz), [round statistics](../public_snapshot/ufc_fight_stats.csv.gz), [fighter measurements](../public_snapshot/ufc_fighter_tott.csv.gz) |
| Polymarket | Matched winner contracts and selected earlier prices for both fighters | [Contract records](../public_snapshot/gamma.jsonl.gz), [price histories](../public_snapshot/history.jsonl.gz) |

The source files keep the paths and checksums used by the notebook and
the saved run. [Browse all raw files](../public_snapshot/) · [Snapshot manifest](../public_snapshot/manifest.json) · [Source notes](../DATA_SOURCES_AND_METHOD.md)

## Tables used in the analysis

| Table | What you can check |
| --- | --- |
| [Fight data](../runs/ufc-aaff0469ef0b55/bout_analysis.csv.gz) | Outcomes, eligibility, and the matchup data passed to the analysis |
| [Model inputs](../runs/ufc-aaff0469ef0b55/features.csv.gz) | The values calculated for each fight |
| [Market price audit](../runs/ufc-aaff0469ef0b55/combined_market_prices.csv.gz) | How each contract matched and which prices passed the cutoff |
| [Train and test splits](../runs/ufc-aaff0469ef0b55/splits.csv.gz) | Which fights went into training, calibration, selection, and testing |
| [Saved predictions](../runs/ufc-aaff0469ef0b55/predictions.csv.gz) | The model and market forecasts by fight |
| [Paper bet ledger](../runs/ufc-aaff0469ef0b55/ledger.csv) | The original entry decisions, settlements, and flat-stake P&L |

[Column definitions](../runs/ufc-aaff0469ef0b55/data_dictionary.csv) · [Saved run manifest](../runs/ufc-aaff0469ef0b55/manifest.json)

The [additional factor study](../prefight/) uses pre-UFC records and
sourced fight-week reports. The slides report the original UFCStats model
and its paper backtest.

[UFC 335 live quote capture](../../ui/assets/market-quote-example.json) · December 7, 2026 illustration on Slide 4.
