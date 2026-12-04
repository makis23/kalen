# Model 3 — Concavity and turning points

A trailing Savitzky-Golay fit reads the slope and curvature of the price path. A logistic regression then calls the next stretch of bars as no turn, a local high, a local low, or an inflection. Daily and weekly are scored on a later holdout. Monthly and quarterly are curvature readings: those histories do not have enough of each turn to fit a holdout model.

```text
.venv\Scripts\python run_concavity.py --ticker INTC
.venv\Scripts\python -m unittest tests.test_concavity
```

Outputs land in `outputs/concavity/`:

- `<ticker>_metrics.json` — scores, coefficients, and the latest reading on each timeframe
- `<ticker>_daily_test_predictions.csv` — one row per daily holdout decision
- `<ticker>_daily_turns.png` — actual labels and model calls, both marked on the decision date
- `<ticker>_models.pkl` — the fitted daily and weekly pipelines, including the training scaler

## What the model is for

At the close of a bar it answers whether a turn is forming over the next few bars. A local high means a peak shows up and then fades. A local low means a trough shows up and then recovers. An inflection means the path bends without clearing that peak or trough test. No turn means the path does none of those.

This is the turning-point piece of the four-model signal. It does not forecast a price. The LSTM does that. It does not label continuation versus breakout. The CNN does that. A local-high call next to a bullish LSTM call means the up move may be late. On this Intel run the turn calls are not reliable enough to use that way. The numbers are below.

## How the curvature is computed

The smoother is a quadratic fit on a window that ends at the decision bar. The slope and the second derivative are taken at that right edge. A later price cannot move today's reading. A centered Savitzky-Golay filter would use future bars, so it is not used.

| Timeframe | Trailing window | Label horizon |
|---|---|---|
| Daily | 11 sessions | next 10 sessions |
| Weekly | 7 weeks | next 4 weeks |
| Monthly | 5 months | next 3 months |
| Quarterly | 5 quarters | not scored |

Slope is the change in price per bar, divided by the current price. Curvature is the change in that slope per bar, divided by price. A printout of −19% per bar means the trailing quadratic is falling at that pace at the right edge. It is not a forecast that the next bar will drop 19%.

Weekly, monthly, and quarterly bars are stamped with the last session that actually traded. An unfinished November is 5 November 2026, not 30 November, and the unfinished quarter is not stamped 31 December.

## How a bar gets its label

The label uses only the bars after the decision.

The margin is 0.75 times the recent return volatility times the square root of the horizon. In log-price terms:

- **Local high** — an interior bar in the horizon stands above both the decision close and the close at the end of the horizon, by at least that margin.
- **Local low** — the same test, upside down.
- If both fire, the larger excursion wins.
- **Inflection** — the first half of the horizon and the second half move in opposite directions, each by at least half the margin, and neither extremum test fires.
- **No turn** — everything else.

About three quarters of the training bars are no turn. That is the base rate.

## Features

All seven are known at the decision bar.

| Feature | Meaning |
|---|---|
| `sg_slope` | Trailing slope, as a fraction of price per bar |
| `sg_curvature` | Trailing second derivative, as a fraction of price per bar squared |
| `sg_slope_change` | Change in slope from the previous bar |
| `sg_curv_change` | Change in curvature from the previous bar |
| `ret_window` | Log return across the trailing window |
| `rvol` | Standard deviation of log returns inside that window |
| `channel_pos` | Where the close sits between the window high and the window low |

The scaler sits inside the training pipeline and is fit on the training rows only. There is no validation search. One logistic regression is fit, with balanced class weights, and the test block is scored once.

## Baselines

- **Calculus rule.** Rising and bending down is a local high. Falling and bending up is a local low. A curvature sign change that is neither of those is an inflection. Otherwise no turn.
- **Majority class.** Always predict the class that was most common in training. Here that is no turn. Its balanced accuracy is 25% when all four classes appear in the test, because three of the four recalls are zero.

The headline number is balanced accuracy, the average of the four recalls. Accuracy alone rewards "always say no turn."

## Intel result, 6 November 2026

Command: `.venv\Scripts\python run_concavity.py --ticker INTC`

### Daily

Train 18 January 2018 – 21 January 2025 (1,762 windows). Test 22 January 2025 – 22 October 2026 (441). Training mix: no turn 74.4%, local high 8.9%, local low 9.0%, inflection 7.7%.

| | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| Logistic model | 66.0% | 28.9% | 0.282 |
| Calculus rule | 60.8% | 24.1% | 0.240 |
| Always no turn | 76.9% | 25.0% | |

Balanced accuracy is 3.9 points above the always-no-turn floor and 4.8 points above the calculus rule. Accuracy is 10.9 points worse than always saying no turn. The turn classes are the reason:

| Class | Precision | Recall | Support |
|---|---|---|---|
| No turn | 79.5% | 82.6% | 339 |
| Local high | 23.8% | 11.1% | 45 |
| Local low | 9.1% | 3.3% | 30 |
| Inflection | 8.8% | 18.5% | 27 |

A local-high call is right about one time in four. A local-low call is right about one time in eleven. The chart `outputs/concavity/intc_daily_turns.png` shows the same thing: the model panel is mostly quiet where the actual panel has clusters of highs and lows, and a run of inflection marks appears on the 2026 rally where the actual labels are mixed.

The largest mean absolute coefficients are slope change (0.75), curvature change (0.68), realized volatility (0.60), and slope (0.38). Those are the features the fit leaned on. They did not produce usable turn precision.

Latest daily reading, 5 November 2026: **no turn**, probability 0.99. The calculus rule agrees. Trailing slope is −19.5% of price per session and curvature is still negative, so the path is falling and still bending down. That is a description of the recent slide. It is not a detected bottom.

### Weekly

Train 23 February 2018 – 17 January 2025 (361). Test 24 January 2025 – 9 October 2026 (90).

| | Accuracy | Balanced accuracy |
|---|---|---|
| Logistic model | 44.4% | 29.2% |
| Calculus rule | 55.6% | 21.8% |
| Always no turn | 75.6% | 25.0% |

The model never called a local high on the holdout. Local-low precision is 14.3% (4 actual lows in the test). Inflection precision is 12.2%. The latest weekly call is **local low** with probability 0.93, while the calculus rule says no turn. A 0.93 on a class whose holdout precision is 14% is not a confident bottom.

### Monthly and quarterly

Monthly training has 4 local highs and 5 local lows. Quarterly training has no highs and no lows. Neither is fit. Both are a calculus reading on the bar that ends 5 November 2026.

| Timeframe | Rule | Trailing slope | Curvature |
|---|---|---|---|
| Monthly | inflection | −79.7% of price per month | −30.3 |
| Quarterly | inflection | −124.6% of price per quarter | −72.5 |

Those slopes are the right edge of a short quadratic on a path that has already fallen hard. They are large because the window is short and the drop is steep. They are not a forecast of the next month or the next quarter.

## What this does not claim

- It does not time a top or a bottom on Intel. The daily and weekly turn classes miss most of the turns they are asked to find.
- Beating the calculus rule on balanced accuracy, by a few points, with turn precision in the single digits and the low twenties, is not a trading signal.
- The weekly local-low probability of 0.93 is not a calibrated chance of a low.
- Monthly and quarterly have no holdout score. Their readings are the shape of the recent path.
