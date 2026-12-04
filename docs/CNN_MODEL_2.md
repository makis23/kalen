# Model 2 — Pattern CNN

A 1D convolutional network that looks at the last 20 sessions and labels the next 5 sessions as continuation, reversal, or breakout. It does not forecast a price. That job stays with the LSTM.

```text
.venv\Scripts\python run_cnn.py --ticker INTC
.venv\Scripts\python run_cnn.py --ticker SPY
.venv\Scripts\python -m unittest tests.test_cnn_data
```

Outputs land in `outputs/cnn/`:

- `<ticker>_metrics.json` — holdout scores and the latest call
- `<ticker>_test_predictions.csv` — one row per holdout decision date
- `<ticker>_confusion.png` — actual class against predicted class
- `<ticker>_cnn.keras` and `<ticker>_scaler.pkl` — weights and the training scaler

## What the model is for

At the close of day t it answers: over the next five trading sessions, does the recent move carry on inside the range, flip, or leave the 20-day high-low channel?

This is the pattern piece of the four-model signal. A bullish LSTM call and a reversal label are allowed to disagree. The CNN does not override the price model, and it does not place a trade.

## How a day gets its label

The label uses the close five sessions after t. Nothing in the inputs uses that close.

A day is a **breakout** when that later close is outside the prior 20-day high or low, and the five-day move is at least half of a typical five-day move. The typical move is the last 20 days' return volatility, times the square root of 5, times 0.5.

Otherwise, if the last 10 days moved at least 1%:

- **Continuation** — the next five days move the same way, by at least that typical amount, and the close stays inside the channel.
- **Reversal** — the next five days move the other way, by at least that typical amount, and the close stays inside the channel.

Days with a flat 10-day trend and no range exit are left unlabeled. The last five sessions of the file have no label yet, because the horizon has not finished. They can still be scored as a live call.

Breakout is checked first. A trend that also leaves the channel is a breakout, not a continuation. That is why continuation is the small class: a move large enough to count often takes out the 20-day high or low.

## Features

Each of the 20 steps has five numbers, all known at that session's close.

| Feature | Meaning |
|---|---|
| `log_return` | Log change from the previous close |
| `hl_range` | High minus low, divided by the close |
| `body` | Close minus open, divided by the open |
| `log_volume_change` | Log change in volume versus the previous session |
| `channel_pos` | Where the close sits between the 20-day low and the 20-day high |

The scaler is fit on training windows only. Convolution padding is causal, so a step inside the window does not see a later step.

## Split and baselines

Windows stay in date order. The last 20% are the test. Of the remainder, the last 15% are validation. Early stopping watches validation loss only. The test set is scored once, after the weights are frozen.

Two baselines, both fit without the test labels:

- **Majority class.** Always predict the class that was most common in training.
- **Channel rule.** If the close is in the top or bottom 20% of the 20-day channel, call breakout. Otherwise follow the sign of the last 10-day return: up is continuation, down is reversal.

The headline metric is balanced accuracy, the average of the three class recalls. Raw accuracy follows whichever class is largest. Macro F1 is reported beside it because a model can inflate recall on a rare class by predicting that class too often. Precision is there so that tradeoff is visible.

## Architecture

- Conv1D 32, kernel 3, causal, ReLU
- Conv1D 32, kernel 3, causal, ReLU
- Global max pool, dropout 0.3, dense 32, softmax over the three classes
- Adam, learning rate 0.001, gradient clip 1.0
- Loss is cross-entropy with inverse-frequency class weights
- Up to 40 epochs, batch size 32, early stopping patience 6, best weights restored
- Seed 42

## Intel result, 6 November 2026

Command: `.venv\Scripts\python run_cnn.py --ticker INTC`

| Block | Dates | Windows |
|---|---|---|
| Train | 28 Feb 2018 – 5 Mar 2024 | 783 |
| Validation | 6 Mar 2024 – 27 Feb 2025 | 138 |
| Test | 28 Feb 2025 – 29 Oct 2026 | 230 |

Training class mix: continuation 85 (10.9%), reversal 342 (43.7%), breakout 356 (45.5%). Training stopped at epoch 7 and restored epoch 1. Validation loss did not improve after the first epoch.

| | Accuracy | Balanced accuracy | Macro F1 |
|---|---|---|---|
| CNN | 43.0% | 50.6% | 0.388 |
| Channel rule | 32.2% | 32.9% | 0.303 |
| Always breakout | 41.7% | 33.3% | 0.196 |

On the pre-committed headline, balanced accuracy, the CNN beat both baselines.

The class detail is less flattering. The network predicted continuation on 51% of holdout days, reversal on 6%, and breakout on 43%.

| Class | Precision | Recall | Support |
|---|---|---|---|
| Continuation | 27.1% | 82.1% | 39 |
| Reversal | 57.1% | 8.4% | 95 |
| Breakout | 60.2% | 61.5% | 96 |

Continuation recall is high because the model says continuation often. Most of those calls are wrong: precision is 27%. Reversal is rarely called; when it is, precision is 57%, but it misses almost every actual reversal. Breakout is the class where precision and recall agree, both near 60%. That is the part of the model that carries information.

The confusion matrix is `outputs/cnn/intc_confusion.png`. Of 95 actual reversals, 54 were called continuation and 33 were called breakout. Only 8 were called reversal.

From the close on 5 November 2026 the live call is **breakout**, with softmax probabilities continuation 0.35, reversal 0.23, breakout 0.42. The channel rule says breakout as well. The softmax gap is small. It is not a calibrated probability.

## What this does not claim

- It does not predict a price, a return, or an option.
- Beating the channel rule on balanced accuracy is not a trading edge. Raw accuracy is 43.0% on the 230 labeled holdout days. Always calling breakout scores 41.7%. The channel rule scores 32.2%. Breakout here means the later close left the 20-day channel, up or down.
- The useful separation on this Intel holdout is breakout versus the other two labels. Reversal is not a working output yet.
- One ticker and one holdout. Run the name you care about and read precision as well as recall before using the label.
