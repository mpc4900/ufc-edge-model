# Project defense

| Question | Short answer and evidence |
| --- | --- |
| What is the economic question? | Can public pre-fight UFCStats information earn positive net returns relative to published Polymarket prices? The primary rule in `runs.evaluate` tests a transparent purchase simulation. |
| Who might pay? | A fan willing to overpay for a favored athlete could offer better terms on the opposite outcome. Market making and informed trading can erase the gap. Contract prices and settlement do not identify fans. |
| What is an observation? | One stable UFCStats bout ID, date and cutoff. `splits.csv.gz` and the common forecast table count 698 distinct test fights on 80 cards. Tokens and comparators do not add observations. |
| Where does one number come from? | The deterministic Soriano–Medic example recovers the exact vector and model version, calculates the raw and calibrated probabilities, maps both tokens and reconciles the displayed gap in `docs/WORKED_EXAMPLE.md`. |
| Why are the inputs earlier? | `build_features` only applies records whose conservative availability is strictly earlier than the target cutoff. There is also a future-append test. Tape attributes are a retrospective measurement exception. |
| Why chronological development? | A real forecast cannot learn from later fights. Train, calibrate, then choose a model before applying it on the 2025–2026 test block. The actual split flags include guards for outcome availability. |
| Why separate current fit? | Current forecasts can use more recent verified outcomes. The current file has its own training and calibration cutoff, identity, and intended use. Historical forecasts retain their original fitted estimator. |
| Why these models and inputs? | A logit is readable, boosting can capture nonlinear relationships, and random forest is a distinct averaging comparator. Experience, results, cage rates and tape represent regularly recorded public evidence. |
| How are sparse or ambiguous rows handled? | Ambiguous fighter IDs and debutants are withheld. Missing signed measurements use a neutral difference and an indicator. The audit preserves unverified matches and missing-price reasons. |
| Can good accuracy lose money? | Yes. Buying a 60% forecast at 65¢ has negative expected value even before friction. The real Soriano–Medic most-likely pick was priced above our model probability. |
| Which quote was used? | The Data API v2 historical price for each named token, with bucket end by cutoff and 24-hour maximum age. Polymarket probability normalizes the two prices. The simulation lacks contemporaneous spreads and depth. |
| Where are costs? | `cash_math` uses purchase price + $0.02/share to set shares within $100, and subtracts that friction from gross P&L. Current quote metadata does not establish historical fees. |
| Main estimate and uncertainty? | $831.25 gross minus $3,060.92 assumed cost leaves −$2,229.66 on $50,300 of settled cash. ROI −4.43%, SE 6.77 points, 95% interval −17.44% to +9.19%, one-sided p = 0.727. |
| Why does inconclusive matter? | The simulated reference rule offers insufficient evidence of positive net return. The common test also showed lower Brier loss for the market proxy. Broader market efficiency and other rules were not resolved. |
| What does feature explanation mean? | `explain_prediction` shows both orientations, calibration and one-feature neutralization sensitivities. The logistic table traces fitted log-odds. Changing features individually does not identify causal effects. |
| Can a number reconcile? | The worked example has a frozen price pair of 0.37 and 0.63. Medic's 58.5004% minus 63% gives −4.4996 points. The locked rule passes; the worked example shows the first settled position separately. |
| Biggest limitation? | The price histories are indicative charts without a historical executable quote and depth archive. The two observations can come from different times. Sample coverage also depends on available, matchable markets. |
| What would improve it? | Prospectively record both books and sizes with a verified schedule and fee rule, and register a locked protocol. Collect an independent and timestamped measure of popularity before testing the fan-demand mechanism. |

## Five practice checks

1. Filter the decision ledger to one card. Compare the displayed row count
   and downloadable denominator with the locked Historical Results cards.
2. Increase estimated friction from 2¢ to 4¢ in an exploratory scenario.
   For a selected row, divide $100 by price plus $0.04, calculate fee dollars,
   and reconcile the change in positions and ROI.
3. Open the Soriano–Medic case. Use **Earlier bouts** to verify the last
   available timestamp and reconstruct one smoothed record.
4. In the notebook use `models.swap_inputs(frame)` on the worked-example
   feature row; verify that the two calibrated probabilities sum to 1.
5. Export the forecast table or ledger. Average
   `(y - probability_a)**2` for the primary model on `common_test`, or sum
   the settled net cash and divide by settled initial cash.
