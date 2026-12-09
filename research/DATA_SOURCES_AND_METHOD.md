# Data Sources and Research Method

[Data Used](data_used/) · [Research & Results](./)

## Pre-UFC records, venue history and fight-week reports

- **Pre-UFC records.** The pinned [Fight Canon database release](https://github.com/Jadevit/fight-canon-db/releases/tag/db-2026-12-06-1926)
  was verified against its published SHA-256. The repository bundles 29,773
  fighter-bout records for 2,606 athletes under `research/prefight/`.
  Extracted rows carry the matching UFCStats fighter ID, Sherdog fighter and
  bout IDs, promotion, date and result. The extraction requires an exact
  source alias, a confirmed professional bout, and conservative availability
  before the athlete's first archived UFC appearance. Current career totals
  and records without a historical bout link are excluded. The broad archive
  was assembled retrospectively and coverage can vary by fighter and era.
  The included license preserves the Fight Canon attribution.
- **Venue history.** The official UFCStats event locations support previous
  card country and prior UFC appearances in the current card country. They
  measure venue continuity and familiarity. Actual departures, training
  location, travel time and acclimatization require separate evidence.
- **Fight-week evidence.** The local CSV links contemporaneous public reports
  to their fight and records the latest verifiable version timestamp. For
  example, the [Perez interview](https://www.ufc.com/news/alex-perez-grateful-for-the-ride-ufc-qatar)
  establishes past surgery and recovery, and the [Van profile](https://www.ufc.com/index.php/news/lima-amil-van-fighters-on-rise-ufc-317)
  establishes a replacement. The updated [UFC 311 article](https://www.ufc.com/news/islam-makhachev-wants-to-eliminate-all-doubt-ufc-311)
  describes a change reported after the study cutoff. Sparse and selective
  reporting prevents a reliable injury, replacement, or itinerary coefficient.
- **Paper strategies.** The fixed comparison includes flat EV, EV weighting,
  quarter Kelly, the market favorite, and a fair coin. The main Backtest
  also uses experience weighting on the original model. It scales the stake
  from 0.5× to 1.5× using the smaller of the two fighters' prior UFC bout
  counts with recorded stats, with the cap reached at ten bouts. The coin's
  P&L averages cash outcomes on both
  sides at the actual entry prices. Bootstrap intervals resample UFC cards.
  [Holmes et al. on MMA forecasts and EV](https://www.sciencedirect.com/science/article/pii/S0169207022000073)
  and [Baker and McHale on uncertain Kelly inputs](https://pubsonline.informs.org/doi/10.1287/deca.2013.0271)

To rebuild the historical extract, download the pinned release's `canon.db`
and run `python -m ufc_research.prefight_context /path/to/canon.db`.
Run `python -m ufc_research.context_study` to fit and replay the follow-up.

## Published reference run

- **UFCStats.** Event dates, bout results, athlete IDs/tape, and round counts
  come from the [Greco1899 historical UFCStats extraction pinned at 35c0f22](https://github.com/Greco1899/scrape_ufc_stats/tree/35c0f2295ca3988d81a88d09fb6a0946b1b3e5f1).
  The direct UFCStats list served an HTML browser check to the automated client.
  The mirror provides public archive records through November 21, 2026, with
  IDs and links to UFCStats. Exact mirrored CSVs are bundled compressed.
  The mirror's GPL-3.0 license text is included with attribution.
- **Polymarket.** Keyset pages for the UFC tag supply contract metadata and rules.
  Both tokens in each verified dated winner contract were queried through the
  [Polymarket Data API v2](https://data-api.polymarket.com/v2/docs) as of the
  second before cutoff. The exact public API responses and source schema are
  included. Look up a row's raw ID in the appropriate compressed JSONL.
  An HTTP 200 can carry no eligible observation. The tag is collection scope,
  and can include props and other promotions. Legacy CLOB price history is
  excluded from the reference analysis.
- **Current schedules and books.** The live mode reads [UFC official event
  cards](https://www.ufc.com/events) and Polymarket's public CLOB. It uses the
  first official start time from the card's Start Times section as the pre-fight
  gate. Live quotes and forecasts have separate identities and a visible as-of.
- **Historical timing.** The primary cutoff is midnight UTC the day before the
  independently matched UFCStats card date. The earlier 24-hours-before-start
  policy could only apply with contemporaneous, bout-specific schedule
  evidence. The frozen inventory sometimes exposes listing/expiry fields or
  nominal card-level times. This build uses a single date-only rule consistently.
  Past UFCStats records are eligible after a conservative date + 2 days at
  midnight UTC, strictly before the target cutoff. Tape was retrieved later.
- **Matching.** Full named outcomes matched on an advertised date. Short labels
  also needed both full names in the contract text. If Gamma lacked a date,
  a unique exact title or numbered UFC card could supply date context, provided
  the market was listed within the preceding 90 days. Uncertain names, other
  promotions, replacement fights, unsupported Yes/No contracts and absent dates
  remain in the audit. The mirror lists 25 bouts twice under renamed card titles.
  The indexed card record takes precedence. Two unique bouts lack a matching
  card in the mirror's event table and are excluded. Ambiguous fighter display
  names are withheld from features. Sources lack the distribution of older
  book depth, contemporaneous bid/ask snapshots and verified historical fees.
- **Repository legacy.** The previous app wrote/graded its seed ledger on view
  and wrote during refresh. The original all-history gradient booster also
  carried metrics from another chronological estimator. Current fighter totals
  and a 12-row starter notebook were unsuitable for historical predictions.
  The old app, workbook scripts, and model files are on the
  [original branch](https://github.com/mpc4900/ufc-edge-model/tree/archive).
  The live Backtest uses the [saved UFC 330 paper records](earlier_backtest/)
  for its comparison with the earlier project. Local workbooks with the two
  expected sheets exist, but the shipped model's exact workbook and training
  provenance are unspecified.
- **December 2 archive.** The named ZIP was unavailable in the supplied
  attachment, working files, Git history, and exact Gmail search. Its cited
  counts are prior check-in claims. The corresponding count reproduction,
  legacy quote audit and exact request comparison require the original ZIP.
