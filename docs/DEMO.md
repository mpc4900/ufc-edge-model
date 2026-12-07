# Demo the research site

1. Open [UFC 334](http://127.0.0.1:8501/?page=events&event=402ea3b5ee233852).
   The main event shows Gane's result and both fighters' pre-fight estimates.
   The full card lists each winner and loser, the model pick, the market price
   for that pick, and the fixed paper strategy's result. Select a fight name to
   see the detail. Use **View options** to compare trained models or filter rows.
2. Open **Backtest** to see cumulative paper profit and loss and the original
   UFC 330 comparison. **Accuracy & calibration** compares four forecasts on
   698 fights and shows how often the picks in each probability range won.
   **Logistic regression** shows the fitted weights. **Decision ledger**
   lets you inspect every stored decision or try another cost assumption.
3. Open **How it works** for the three steps from fighter data to the backtest
   and for screenshots of the running application.
4. In **Fight cards**, select **Current / Upcoming** to refresh live asks.
   **Run analysis** and **Data & downloads** provide the checks and files behind
   the published run.

Design references for this revision include the [official UFC 334 card](https://www.ufc.com/event/ufc-334),
the [GOV.UK Design System table guidance](https://design-system.service.gov.uk/components/table/),
and [scikit-learn's calibration guide](https://scikit-learn.org/stable/modules/calibration.html).

The earlier UFC 330 return reconciles from the repository's
[recorded paper ledger](../seed_prediction_log.csv). The earlier forecast
holdout is documented in the [old model card](../model_card.json). The site
reads the existing historical run and its source snapshot.

## Factor study and paper sizing

- **Factor research** starts with the original
  [UFC report by Nichols, Wang, and Chin](https://www.stat.cmu.edu/capstoneresearch/fall2024/315files_f24/team11.html).
  Its reach and striking questions motivated tests on reach, height and
  prior striking rates. Historical UFCStats data supply the measurements and
  outcomes. The study tests Elo alone, report factors alone, historical form,
  a combined regression, and the combined inputs without reach. Earlier
  validation accuracy chooses the feature set, with log loss as the tiebreaker.
  The final results and fitted weights can be downloaded independently.
- **Bet sizing** replays either the published forecast or the selected factor
  regression. It uses the same candidate fights and verified settlements for
  every rule in a comparison. Adjust flat stake, Kelly fraction, risk caps,
  minimum edge, and assumed cost. The comparison reports P&L, settled stake
  and drawdown alongside ROI.
- The sizing method uses expected value per share and
  [Kelly's 1956 log-growth rule](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x).
  With model win chance `p` and all-in cost `c`, the binary Kelly fraction is
  `(p − c) / (1 − c)`. The experiment uses a fixed capital reference per
  card and scales positions down when their combined stakes hit the cap.
