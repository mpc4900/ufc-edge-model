# Source and legacy audit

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
  Legacy files remain in Git history and the old workbook runners remain
  available. They do not load in the research app. Local workbooks with the two
  expected sheets exist, but the shipped model's exact workbook and training
  provenance are unspecified. They were not used in the new evaluation.
- **December 2 archive.** The named ZIP was unavailable in the supplied
  attachment, working files, Git history, and exact Gmail search. Its cited
  counts are prior check-in claims. The corresponding count reproduction,
  legacy quote audit and exact request comparison require the original ZIP.
