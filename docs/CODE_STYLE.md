# Code style

Prefer a familiar pandas dataframe for a table of bouts, a short dictionary
for a configuration or result, and a typed dataclass only where it gives
a clear structure to mutable fighter history. Follow the existing project’s
descriptive module names and public source adapters. Use explicit input fields
when later information could accidentally enter the modeling workflow.

`finance.cash_math` is the pattern for important calculations. It names
all-in share price, shares, entry cost, fees, outlay, and expected value
separately. Prices and probabilities are stored with full precision; display
formatting lives in `ui/shared.py`. Money is in USD, price and flat friction
are USD/share, and probability points are calculated only for display.

`features.build_features` reads in cutoff order and advances a local history
iterator. Its central comparison is a strict availability check. The model's
input allowlist is explicit in `features.FEATURES`; label and payout columns
live in later stages. `models.fit_estimator` fits imputation and scaling
inside the training pipeline. Comments explain those choices and their
consequences for chronology and reproduction.

Use the ordinary module-level functions in the notebook and CLI. Save new
configuration and results in a separate run. Test edge cases using small
inputs and source-driven reconciliation from trusted archive artifacts.
