# Worked example

**Punahele Soriano vs. Uros Medic** · UFC Fight Night: Dern vs. Ribas 2 · 2025-01-11

The example is the earliest eligible common-test forecast, with UFCStats bout ID as the tie-break.
[Open this exact prediction](http://127.0.0.1:8501/?page=fight&run=ufc-aaff0469ef0b55&mode=historical&event=81ddc98fceb30086&bout=32cc31b76b32ade1&model=logistic).

- Research run `ufc-aaff0469ef0b55`; UFCStats bout `32cc31b76b32ade1`; card `81ddc98fceb30086`.
- Model `ufc-aaff0469ef0b55/historical_oos/logistic`; prediction `ufc-aaff0469ef0b55/32cc31b76b32ade1/logistic`; feature `ufc-prior-bouts-v1/32cc31b76b32ade1/2025-01-10T00:00:00+00:00`.
- Cutoff `2025-01-10T00:00:00+00:00`. The archive uses midnight UTC the day before the card.
- Source links [UFCStats bout](http://ufcstats.com/fight-details/32cc31b76b32ade1), [UFCStats card](http://ufcstats.com/event-details/81ddc98fceb30086), [Polymarket contract](https://polymarket.com/event/ufc-fight-night-dern-vs-ribas-2).

## Earlier-bout arithmetic

**Punahele Soriano.** 8 prior UFCStats appearances were available. Latest available timestamp `2024-06-10T00:00:00+00:00`. Recent sources [2024-06-08](http://ufcstats.com/fight-details/393f9bc7b51791a6) Punahele Soriano; [2023-12-02](http://ufcstats.com/fight-details/02713b2d25f74d43) Dustin Stoltzfus; [2023-01-14](http://ufcstats.com/fight-details/d4420be78065de03) Roman Kopylov; [2022-07-16](http://ufcstats.com/fight-details/ebefe958473b3843) Punahele Soriano; [2022-02-05](http://ufcstats.com/fight-details/ace166f26c2ac2e8) Nick Maximov.

The smoothed record uses (4 win credits + 1) / (8 rated outcomes + 2) = 0.500000. The recent form is 0.400000 across the last five rated outcomes (win = 1, draw = 0.5, loss = 0).

**Uros Medic.** 6 prior UFCStats appearances were available. Latest available timestamp `2024-04-29T00:00:00+00:00`. Recent sources [2024-04-27](http://ufcstats.com/fight-details/6ea77cb62aa2f276) Uros Medic; [2023-11-18](http://ufcstats.com/fight-details/b210b99d9c1c9196) Myktybek Orolbai; [2023-07-29](http://ufcstats.com/fight-details/3de326b65aa6245d) Uros Medic; [2022-05-21](http://ufcstats.com/fight-details/534c07488396e124) Uros Medic; [2021-09-25](http://ufcstats.com/fight-details/7abc4520f63f2c06) Jalin Turner.

The smoothed record uses (4 win credits + 1) / (6 rated outcomes + 2) = 0.625000. The recent form is 0.600000 across the last five rated outcomes (win = 1, draw = 0.5, loss = 0).

## Saved vector and probability

Input order below matches the artifact. Missing signed differences take 0 with a missingness flag. Missing shared context uses the training median and a flag.

| Input | A | B | Model input | Units |
| --- | ---: | ---: | ---: | --- |
| Prior UFC bouts | 8 | 6 | 2 | bouts |
| Smoothed UFC win rate | 0.5 | 0.625 | -0.125 | fraction |
| Last five rated outcomes | 0.4 | 0.6 | -0.2 | fraction |
| Days since last UFC bout | 216 | 258 | -42 | days |
| Significant strikes landed | 5.234546 | 4.984534 | 0.2500124 | per minute |
| Significant strikes absorbed | 4.169224 | 3.314185 | 0.8550393 | per minute |
| Significant striking accuracy | 0.5589888 | 0.5749235 | -0.01593478 | fraction of attempts |
| Significant striking defense | 0.4845528 | 0.5719178 | -0.08736496 | fraction of attempts |
| Takedowns landed | 1.183691 | 0.3977022 | 0.7859892 | per 15 minutes |
| Takedown accuracy | 0.5 | 0.5 | 0 | fraction of attempts |
| Takedown defense | 0.3793103 | 0.5555556 | -0.1762452 | fraction of attempts |
| Submission attempts | 0 | 0 | 0 | per 15 minutes |
| Control time | 2.952652 | 0.5700398 | 2.382613 | minutes per 15 minutes |
| Opponent-adjusted rating | 1498.491 | 1524.211 | -25.71971 | rating points |
| Age at cutoff | 32.13481 | 31.71318 | 0.4216377 | years |
| Reach | 72 | 71 | 1 | inches |
| Height | 71 | 73 | -2 | inches |
| rounds_context |  |  | 3 | rounds |
| weight_limit_context |  |  | 170 | lb |

Estimator training 2000-04-14 to 2023-12-16; calibration 2024-01-13 to 2024-06-29.

A-orientation estimator probability 0.42663820. Reversed B probability 0.57336180. Averaging A with one minus B gives 0.42663820. Raw A log-odds -0.29558058 times the calibration slope 1.16161670 goes into the sigmoid, yielding 0.41499563.

The fitted A-orientation score is -0.29558058 log-odds, including intercept 0.00000000. The exact transformed columns, coefficients and log-odds contributions are in `worked_example.json`. The largest transformed terms for this orientation follow.

| Input | Transformed value | Coefficient | Contribution |
| --- | ---: | ---: | ---: |
| elo_diff | -0.867827 | 0.251467 | -0.218230 |
| sig_defense_diff | -0.627403 | 0.120026 | -0.075305 |
| sig_absorbed_rate_diff | 0.390145 | -0.163959 | -0.063968 |
| td_defense_diff | -0.568021 | 0.079269 | -0.045026 |
| td_rate_diff | 0.304403 | 0.138218 | 0.042074 |

## Compare and settle

Polymarket market `516083`, condition `0x8c549714391dcde6d82f995227633b056f40920b5943bd58b0bf2f300f2b244a`.

- Soriano token `84111702162609823793561982804128548590793661878286981755165489483660633404513`: $0.3700 indicative, observed 2025-01-09 12:00:00+00:00 (bucket 10800s, age 12.00h), fetched 2026-12-07T05:08:34+00:00, raw ID `4be3a6dcfc56acc67e5ad1e2f42093079a1ad112533061dc531a7c2e809f181a`.
- Medic token `40274868648517586102490469610146549085857253329586374142813933141294856647276`: $0.6300 indicative, observed 2025-01-09 12:00:00+00:00 (bucket 10800s, age 12.00h), fetched 2026-12-07T05:08:20+00:00, raw ID `dd3e9629a8c99ea758de8a7b233f4068275ec0cb69d058ac9f63aeb390fd4d2f`.

The displayed pick is **Uros Medic**. The normalized paired market comparator is 0.63000000. The model probability is 0.58500437. Model minus market is **-4.4996 points**.

The locked rule at $0.02/share friction and $0.03/share threshold returned **PASS**. Reason: net expected value below the threshold. The selected side before threshold was Punahele Soriano, with $0.0250/share after assumed cost.

The earliest settled example uses Cesar Almeida vs. Abdul Razak Alhassan (`a2a5809ed8a01b45`).

$100.00 / ($0.3250 + $0.02) buys 289.855072 shares. Observed settlement pays $0.00/share. Gross P&L is $-94.2029; entry friction $5.7971; net P&L $-100.0000; cash outlay $100.00. See decision `ufc-aaff0469ef0b55/a2a5809ed8a01b45/logistic/0.03/0.02/100` in the ledger.

This bout contributes 0.34223012 to the model's mean Brier error and 0.39690000 to the market's mean; its paired Brier improvement is +0.05466988. Use the exact saved prediction ID in `predictions.csv.gz` and the decision ID in `ledger.csv`.
