# Model and economic interpretation

A winning wager can lose money in aggregate when too much is paid to back
likely winners. Willing buyers may push up the price of a popular athlete,
leaving better terms on the other side. Informed participants can remove
that gap. Trade volume, popularity, and being favored by the current price
are distinct, and this archive does not measure pre-cutoff popularity or
identify which people were on either side.

## Inputs and chronology

Each row concerns one stable UFCStats bout at a date-only cutoff. Assign
fighters to A/B by their UFCStats IDs, not the bout result. Measure experience,
smoothed results, last-five form, inactivity, recursively updated Elo and pooled
rates using earlier bouts. If a fighter won 3 times in 5 rated bouts, the
smoothed record is (3 + 1) / (5 + 2). Significant strikes landed per minute
uses total landed divided by total supported cage minutes. Takedowns use a
15-minute rate, accuracy uses total landed divided by attempts, and defense
uses one minus the opponent's landed divided by their attempts. Control
time uses minutes per 15 minutes where observed. Weight class and round
context are shared. Age is measured at the cutoff; birthdate, reach and
height may come from later archived tape updates. An event's actual
in-fight statistics enter the histories of later fights only.

Models train on earlier UFC bouts, including those with no market. Timed
partitions preserve complete cards. Each candidate uses two historical
tuning folds. A separate calibration segment estimates the slope connecting
raw forecast log-odds to observed outcomes. The next development segment
selects logistic regression by log loss. Test forecasts use the frozen
estimators. A separate later, current estimator uses a different fit/calibration
pair. Look up exact rows in the split manifest and the paired model card.

## Probabilities and prices

Fit on mirrored rows. For a forecast with Fighter A shown first, take the
average of its A-orientation probability and one minus the reversed
B-orientation probability. Apply the fitted slope to the resulting log-odds,
then a sigmoid. Swapping the fighters complements the final probability.
Logistic explanations report transformed input contributions to the raw
orientation score. A one-feature sensitivity shows how the final prediction
changes if that difference is set to neutral while other inputs are kept.
The sensitivity effects are neither additive nor causal.

Normalize both indicative token prices to a one-fight market probability
proxy. The simulation instead enters at each token's own price and assigns
flat entry friction. It uses a $100 entry budget inclusive of fees and at
most one position per bout. An after-cost expectation of $0.03/share is the
primary minimum. Missing depth, timing differences between the two histories,
no market-by-market historical fee schedule, and selection into observed
markets limit the interpretation. The economics also omit actual fill size,
queue priority, price impact and bankroll overlap.

## Reference interpretation

Across 698 common test bouts on 80 cards, the market's Brier score was
0.2074 and the logistic model scored 0.2218. The market's lower error also
held against both tree comparators. The primary simulation selected 504
positions, with 503 verifiable settlements. Settled net ROI was −4.43%,
with a card-bootstrap SE of 6.77 percentage points and a 95% interval
of −17.44% to +9.19%. One selected payout was unsupported. Under the
assumed flat cost and indicative price evidence, this study did not find
support for consistently positive net returns. The interval leaves room
for both gains and losses. A stronger test needs a forward-collected book
archive and an independently measured pre-fight popularity proxy.
