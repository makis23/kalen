# Model 1 — Ticker LSTM

Debugged replacement for `LTSM-Code.ipynb`. The notebook is unchanged. This pipeline trains a Keras LSTM on one equity or ETF ticker, scores it on a later holdout, and then rolls a multi-day forecast by feeding each predicted close back in.

Python 3.14 on this machine has no TensorFlow build, so the project uses the local `.venv` (Python 3.12).

```text
.venv\Scripts\python run_lstm.py --ticker INTC
.venv\Scripts\python run_lstm.py --ticker SPY --forecast-days 7
.venv\Scripts\python -m unittest tests.test_lstm_data
```

Outputs land in `outputs/lstm/`:

- `<ticker>_metrics.json` — holdout numbers and the latest call
- `<ticker>_test_predictions.csv` — one-step forecasts on the holdout
- `<ticker>_forecast.csv` — recursive path from the latest close
- `<ticker>_recursive_backtest.csv` — the same loop replayed from past dates
- `<ticker>_forecast.png` — holdout chart and the forward path
- `<ticker>_lstm.keras` and `<ticker>_scalers.pkl` — weights and the training scaler

## What the model is for

It answers two questions at the close of day t:

1. What is the next trading day's close?
2. Is that close up or down?

The network predicts the next log return. The price forecast is today's close times exp(predicted return). The direction is the sign of that return. This is the price-and-direction piece of the four-model signal. It does not look at option chains, and it does not decide a trade by itself.

## Features and target

Each input step is one trading day. The window is 60 trading days, about one quarter. The original notebook used 4.

| Feature | Meaning at the close of day t |
|---|---|
| `log_return` | Log change from the previous close to today's close |
| `rvol_20` | Standard deviation of the last 20 daily log returns |
| `log_volume_change` | Log change in volume versus the previous session |
| `dist_sma_20` | Today's close divided by the 20-day average, minus 1 |

Target: the next session's log return. Rows where a 20-day window is not finished yet are dropped. The scaler is a `StandardScaler` fit on training windows only. Returns are standardized with the training mean and standard deviation, then inverted before any price is reported. Predicted returns are clipped at five training standard deviations so a bad step cannot print an absurd price.

## How the split avoids leakage

Windows stay in date order. The last 20% are the test. Of the remainder, the last 15% are validation and the rest are training. Training ends before validation, and validation ends before the test. Early stopping watches validation loss only.

Shuffling minibatches inside the training block does not move any test day into training. The test block is a separate array and is used once, after the weights are frozen.

A test window is allowed to contain prices from the end of training. Those prices were already known on the decision date. Their labels are not training labels.

## Holdout metrics

Price error is MAE, RMSE, and MAPE of the predicted next close against the actual next close.

The comparison that matters is the naive forecast: tomorrow's close equals today's close. Skill versus naive RMSE is `1 - lstm_rmse / naive_rmse`. Positive skill means the LSTM was closer than "no change". A high R² on the price level is not reported. A model that copies yesterday's close scores a high R² on a trending stock and still has no edge.

Directional accuracy is the share of holdout days where the sign of the predicted return matches the sign of the actual return. Flat days are excluded. That number is shown next to the accuracy of always guessing the side that occurred more often in the holdout.

The recursive path is a second check. From each of up to 30 decision dates in the holdout, the predicted close is appended and the model is asked for the next day, for 7 days. MAE is reported by horizon. Error should be expected to grow with the horizon. The 7-day path from the latest close is a scenario, not a backtest.

Signal strength is the absolute predicted return divided by the last 20-day realized volatility, capped at 3 and scaled to 0–1. It is not a probability and it is not a calibrated confidence.

## Architecture

- LSTM 64, dropout 0.2, LSTM 32, dropout 0.2, dense 1
- Adam, learning rate 0.001, gradient clip 1.0, loss MSE
- Up to 40 epochs, batch size 32, early stopping patience 6, best weights restored
- Learning rate is halved if validation loss stalls for 3 epochs
- Seed 42

The original notebook used three LSTM layers of 50 units, dropout 0.2, and a fixed 25 epochs, with no validation set.

## Bug documentation

### 1. The notebook crashes on current Yahoo Finance data

- Issue: `prediction_function` dies while building the training matrix.
- Root cause: current `yfinance` returns a MultiIndex (`Price`, `Ticker`). `Close` is a one-column frame, not a series, so the column selection the notebook was edited toward cannot rename it.
- File: `LTSM-Code.ipynb`, `prediction_function`.
- Fix: `flatten_columns` in `lstm_model/data.py` keeps the field name and drops the ticker level before any math.
- Why: the download format changed after the notebook was written. The model never starts if this is left as-is.
- Expected impact: any ticker downloads into a normal Open/High/Low/Close/Volume table.

### 2. The test period is inside the training period

- Issue: reported fit is not an out-of-sample result.
- Root cause: training downloads 1 January 2018 through today. The test download is 1 January 2020 through today. Every test day is also a training day.
- File: `LTSM-Code.ipynb`, the two `yf.download` calls inside `prediction_function`.
- Fix: one download, then `chronological_split`. Training dates end before validation, which ends before the test.
- Why: a model scored on dates it trained on will look accurate and then fail on a new day.
- Expected impact: RMSE, MAE, and directional accuracy describe dates the network did not train on.

### 3. The scaler is fit on the wrong rows and the wrong width

- Issue: the inverse transform is not the inverse of the transform used in training, and it mixes the test set into the scale.
- Root cause: `MinMaxScaler` is fit on Close and Volume together (two columns). It is then fit again on the test inputs. `inverse_transform` is called on a one-column prediction, which does not match a two-column scaler.
- File: `LTSM-Code.ipynb`, both `scaler.fit_transform` calls and the `inverse_transform` calls.
- Fix: one scaler for the four features, fit on training windows only, and a separate mean/variance for the return label. Inverse happens on that one-dimensional label.
- Why: refitting on the test window lets the scale depend on the future. A two-column scaler cannot invert a one-column forecast.
- Expected impact: predicted prices are in dollars, and the test sample does not set the scale.

### 4. Volume is computed and then ignored

- Issue: the notebook builds a volume feature and never gives it to the LSTM. The input really is one series, close only, despite the two-column scaler.
- Root cause: `vol` is appended in the loop and then dropped. `x_train` is only the close window.
- File: `LTSM-Code.ipynb`, the lookback loop and the reshape just before `create_and_fit_model`.
- Fix: the network input is log return, 20-day realized volatility, log volume change, and distance from the 20-day average.
- Why: volume was part of the stated design. A close-only window with length 4 has almost nothing to learn except persistence.
- Expected impact: the model can use activity and recent range, not only the last few closes.

### 5. The lookback does not match the comment, and it is too short

- Issue: the comment says the lookback was changed from 60 days to 30. The code sets `lookback = 4`.
- Root cause: the constant was edited without updating the comment or the volume normalization, which still divides by 30.
- File: `LTSM-Code.ipynb`, `lookback = 4` and `com_vol = com_vol / 30`.
- Fix: default lookback is 60 trading days, passed as `--lookback`.
- Why: four closes cannot carry a trend or a volatility regime. Dividing a 4-day volume sum by 30 also puts that unused feature on an arbitrary scale.
- Expected impact: each forecast sees about one quarter of daily history.

### 6. Training has no validation, no early stopping, and no seed

- Issue: 25 epochs always run. There is no check for overfitting and no way to repeat the run.
- Root cause: `model.fit(..., epochs=25, verbose=0)` with no validation data and no callbacks.
- File: `LTSM-Code.ipynb`, `create_and_fit_model`.
- Fix: a chronological validation block, early stopping with the best weights restored, a learning-rate reduction when validation loss stalls, gradient clipping at 1.0, and seed 42.
- Why: the brief asks for the vanishing/exploding gradient and overfitting problems to be handled, and for a result someone else can rerun.
- Expected impact: training stops when validation loss stops improving, instead of running a fixed 25 epochs.

### 7. The printed accuracy can compare series of different lengths, and R² flatters a lag

- Issue: `r2_score(actual_prices, prediction_prices)` is computed before the lengths are aligned. `calculate_accuracy_metrics` truncates only when the prediction is longer. A price-level R² still looks strong for a model that mostly repeats the last price.
- Root cause: the test matrix is built from a concatenated close series, so its length need not equal `actual_prices`. R² on levels rewards persistence.
- File: `LTSM-Code.ipynb`, `acc.append(r2_score(...))` and `calculate_accuracy_metrics`.
- Fix: every metric is computed on equal-length next-day closes. The headline comparison is RMSE against the no-change forecast, plus directional accuracy against the majority side.
- Why: those are the numbers that change a decision. R² on the price level does not.
- Expected impact: a weak model is reported as weak. Beating "no change" is visible when it happens.

### 8. Buy and sell marks are not a turning-point model

- Issue: red and blue markers are local minima and maxima of the 7 forecast points, with a window of 1.
- Root cause: `find_local_extrema(prediction, window=1)` flags interior points of a short line. It does not estimate concavity.
- File: `LTSM-Code.ipynb`, the second chart.
- Fix: this model does not emit buy/sell markers. It emits the return, the direction, and the recursive path. Concavity is a separate model.
- Why: marking the high and low of a 7-point sketch overstates what the LSTM knows.
- Expected impact: the chart shows the holdout and the path, without a trade signal the model did not learn.

### 9. The report is hardcoded to Intel

- Issue: the function accepts any ticker and then prints "Intel (INTC)".
- Root cause: the summary string is a literal.
- File: `LTSM-Code.ipynb`, the print block at the end of `prediction_function`.
- Fix: `--ticker` sets the download, the file names, and the report.
- Expected impact: the same command runs for any Yahoo Finance equity or ETF ticker.

## Intel result, 6 November 2026

Command: `.venv\Scripts\python run_lstm.py --ticker INTC`

| Block | Dates | Windows |
|---|---|---|
| Train | 26 Apr 2018 – 9 Feb 2024 | 1,458 |
| Validation | 12 Feb 2024 – 20 Feb 2025 | 257 |
| Test | 21 Feb 2025 – 4 Nov 2026 | 429 |

Training stopped at epoch 8 and restored epoch 2. Validation loss never improved on the later epochs.

| | LSTM | No-change forecast |
|---|---|---|
| MAE | $2.07 | $2.04 |
| RMSE | $3.57 | $3.54 |
| MAPE | 3.38% | 3.34% |

Skill versus the no-change RMSE is −0.006. The LSTM is slightly worse.

Directional accuracy is 47.3%. Guessing the majority side on this holdout would have scored 51.7%. The holdout was an up day 48.3% of the time. The network called an up day on 90.0% of sessions. Predicted returns sit in a tight band around +0.25% per day (standard deviation 0.20%), while actual daily returns have a standard deviation of 4.83%. Correlation between predicted and actual returns is −0.06.

The 3.4% MAPE is the same result you get from repeating today's close. It is not evidence of an edge.

Replaying the 7-day loop from 29 dates in the holdout, mean absolute error in dollars was 1.84 on day 1 and 6.66 on day 7. Error grows as the predicted closes are fed back in.

From the close on 5 November 2026 ($52.25), the model calls the next session bullish at $52.50 (+0.49%), with signal strength 0.02 out of 1.00. The seven-session path drifts up to $53.59 by 17 November. The dates skip US federal holidays. 11 November 2026 is Veterans Day and is not a session on this path. That drift is the small positive bias compounding. It is not a measured trend.

Chart: `outputs/lstm/intc_forecast.png`. On the holdout panel the green LSTM line sits on top of the grey no-change line. Full numbers: `outputs/lstm/intc_metrics.json`.

## What this does not claim

- It does not trade and it does not size a position.
- It does not use option chains, news, or a broker feed.
- The recursive path holds volume constant and sets the synthetic high and low equal to the predicted close. Intraday range is not a forecast.
- One holdout on one ticker is not a proof that the model works in other regimes. Run the ticker you care about and read the skill versus the naive forecast before using the direction.
