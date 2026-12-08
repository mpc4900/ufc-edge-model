# Verification report

Verified December 7, 2026 Eastern time. Reference run `ufc-aaff0469ef0b55`
uses `public-72830f6ae54d` and the engine pinned to `1da7062`. The research
executed on macOS with Python 3.12.5. The package pins pandas 2.3.3,
scikit-learn 1.8.0, and Streamlit 1.68.0.

## Commands and observed outcomes

| Check | Evidence |
| --- | --- |
| `python -m pip install -r requirements.txt` in a new Python 3.12 venv | Installed from the pinned packages. `python -m pip check` succeeded. The real server health endpoint and fresh Event Dashboard loaded. |
| `python research_cli.py validate` | All eight frozen inputs matched the manifest. |
| `python research_cli.py run --out work/cli-verify` | Completed in 27.76 seconds. Repeating the command reused the completed run. Stored research metrics matched the reference. |
| `python -m pytest -q` | 10 tests passed. Timing and archived features, swapped labels/rematches, calibration chronology, schema, selection and settlement, reconciled accounting, evidence downloads, failed/duplicate jobs, stale refresh and session isolation. |
| `python tests/browser_journey.py` | Passed with Google Chrome 158 at 1440px and 390px. The real session visited all six views, filtered the card, opened a fight, verified downloaded quotes and gap, reset two scenarios, filtered the ledger to zero and back, downloaded scores/ledger/manifest, and reloaded a fight link. |
| Browser current and operator checks | Loaded UFC 335 from UFC.com and obtained fresh quotes from Gamma and CLOB. Missing fighter history withheld forecasts. A separate loopback-only browser ran matching and the full pipeline and displayed its persisted job. The public-style server disabled persistent operations. |
| Controlled source-failure test | Streamlit AppTest injected a 503 after a successful refresh. It retained the old ask and original observation, flagged it as cached/stale, suspended the gap, and left another session on historical data. |
| Notebook execution | All seven code cells ran from the pinned frozen inputs. Forecast scores, return, settlement count, and the worked-example forecast reconciled with the saved run at a tolerance of 1e-9. |
| Submission ZIP | Archive integrity and contents checked. The extracted project independently loaded its manifest, current model and saved scores. |
| Slide rendering | LibreOffice Impress 26.2.3.2 exported the editable PowerPoint into PDF. Four rendered pages were checked for overflow, readability, cohort sizes and the estimate/SE/interval. |

The first clean Chrome dashboard opened in 2.49 seconds. Cached navigation
took 0.24 seconds in the same test. Repeated one-row historical inference
averaged 3.41 ms. These observations describe this workstation.

Local URLs were `http://127.0.0.1:8501` for the read-only site and port 8502 for
the loopback operator. Docker/Podman executables were unavailable. The
Dockerfile and Streamlit Community Cloud setup are provided, and container
startup and a public deployment remain unverified. The notebook executed
locally. The Colab instructions use a documented Python 3.12 runtime and
the Linux wheel resolution was checked.

Browser screenshots from this verification are under `work/browser` in the
working copy. This directory also holds the actual downloaded files used by
the browser test.

## Scorecard and backtest interface revision

The browser verified UFC 334 from the frozen snapshot, the Gane–Hokit detail
link, a draw on that card and selection of UFC 2 from the same archive picker.
The regression panel reads the saved logistic model. Calibration now counts
whether each forecast's favored fighter won and preserves the common
698-fight sample. The plotted 60–65% logistic band was 90 wins in 137 fights,
with a 62.3% average prediction and 65.7% actual pick win rate.

The nine original UFC 330 paper positions reconcile to $3,304.59 profit on
$1,796.00 stake in the saved ledger. The flat-stake replay from the frozen
run is also positive for that card, up 110.1% on nine settled positions.
Its full historical result is −4.43% on 503 settled positions. These figures
use the stored results and costs from their own experiments.

Thirteen Streamlit and research tests passed. The actual browser captures in
`ui/assets` show the new fight card, the backtest, the calibration chart and
the regression panel. They are also available on **How it works**. The reference
run and academic deliverables were not regenerated for this revision.

## Same-card totals, factor study and stake replay

The revised UFC 334 card showed the reference strategy's −$92.70 net P&L
on $900.00 of settled stakes, across nine positions. Filtering the card
did not change the total. The Gane calculation showed its final 60.8%
win chance and the largest one-factor changes.

Feature selection used 204 earlier fights. The combined CMU-inspired
and historical-form regression won that comparison and selected 437
of 698 winners in the final test. The existing reference logistic
regression selected 442. The combined variant without reach selected
444. Changing final outcomes in the test changed evaluation scores
without changing selection or the forecasts.

The default reference-forecast sizing replay reproduced the flat stake
ledger exactly. EV-weighted sizing showed −$786.26 and −1.32% ROI versus
−$2,229.66 and −4.43% for flat stakes. Quarter Kelly showed −$3,825.09
and −3.88%, with higher cash committed and a larger cash drawdown.
Chrome confirmed that changing costs reran the comparison, switching
forecast source loaded the factor-study predictions, and the factor
page displayed the held-out comparison. All 18 tests passed.

## December 8 presentation and website handoff

The executed notebook and website replay agreed on experience-weighted
paper P&L. The 2026 subset earned $1,979.33 over 263 settlements. Across
both years, the strategy lost $1,308.81 over 503 settlements. The full-run
ROI standard error was 7.02 percentage points with card resampling.

The presentation contains four editable slides. LibreOffice exported the
matching four-page PDF, which was rendered and inspected. The two website
screenshots show Factors and the Backtest chart set to 2026. The submission
ZIP contains the executed notebook, both slide formats and the source data.
All 26 tests passed.

A temporary Cloudflare Quick Tunnel served a read-only Streamlit instance
built from the public branch. In a browser, Backtest rendered actual
returns, Factors displayed the model explanation, and Run analysis kept
operator actions disabled. Permanent Community Cloud hosting requires the
project owner's Streamlit sign-in.
