# Note for Kalen

Four prototypes, one ticker, Intel. Each one does a different job. The numbers below are holdout results, not a sales claim. I would not trade on any of them.

The original notebook is still in the folder and still does not run. The working entry points are `run_lstm.py`, `run_cnn.py`, `run_concavity.py`, and `run_options.py`. How to run them is in `README.md`.

## 1. LSTM, the model you already had

I rebuilt the pipeline so a ticker is an argument, the scaler is fit on the training window only, and the test period starts after training ends. The network predicts the next day’s return, then walks that close forward for seven sessions.

On Intel, trained through 9 February 2024 and tested from 21 February 2025 through 4 November 2026, it does not beat “tomorrow’s close equals today’s.”

| | LSTM | No change |
|---|---|---|
| MAE | $2.07 | $2.04 |
| RMSE | $3.57 | $3.54 |
| MAPE | 3.38% | 3.34% |

Directional accuracy is 47.3%. Always guessing the more common side scores 51.7%. The model calls an up day on 90% of the holdout, and those calls sit near +0.25% a day. Actual daily moves are much wider. From the $52.25 close on 5 November the next-session call is $52.50, with a signal strength of 0.02 out of 1. That is a small upward bias, not a view.

The seven-session path drifts up to $53.59 by 17 November. 11 November is Veterans Day and is not on that path.

Detail: `docs/LSTM_MODEL_1.md`.

## 2. CNN, pattern over the next five sessions

Continuation, reversal, or breakout. Breakout means the later close leaves the prior 20-day high-low channel. It is not a direction.

On the labeled holdout days, 28 February 2025 through 29 October 2026:

| | Accuracy | Balanced accuracy |
|---|---|---|
| CNN | 43.0% | 50.6% |
| Always breakout | 41.7% | 33.3% |
| Channel rule | 32.2% | 32.9% |

Balanced accuracy is higher because the model calls continuation often. Those calls are usually wrong: precision 27%, recall 82%. Reversal recall is 8%. Breakout is the only class where precision and recall both sit near 60%.

The live call on 5 November is breakout, with probabilities 0.35 continuation, 0.23 reversal, 0.42 breakout. The gap is small. Price is at the bottom of the recent range, so this breakout is not a bullish confirmation of the LSTM.

Detail: `docs/CNN_MODEL_2.md`.

## 3. Turning points

A trailing quadratic gives slope and curvature. A logistic regression calls the next stretch no turn, local high, local low, or inflection. Daily and weekly are scored. Monthly had only four training highs and five training lows, so it was not fit. Quarterly had no highs or lows. Yearly was not built. There are not enough bars.

Daily holdout, 22 January 2025 through 22 October 2026: accuracy 66.0% versus 76.9% for always saying no turn. Balanced accuracy is 28.9% versus 25% for that same constant call. Local-high precision is 23.8%. Local-low precision is 9.1%. This model does not time turns.

The daily reading on 5 November is no turn, probability 0.99. The weekly model says local low at 0.93. That class was right on 14% of its weekly holdout calls, so 0.93 is not a bottom.

Detail: `docs/CONCAVITY_MODEL_3.md`.

## 4. Option chain

The script pulls calls and puts and ranks a contract only when it has a bid and an ask. The score is implied vol minus the stock’s 20-day realized vol, minus the spread. It is not a network trained on option profits. That history is not in the Yahoo feed.

Pulled during the US cash session on 6 November. The chain had 2,116 contracts, 1,745 with a bid and an ask, and 34 inside the 14–60 day and 0.15–0.55 delta band. The last trade in the daily series was $55.65. The session was still open, so that is not the official close.

Twenty-day realized vol is 136.1%. Implied vol on the top of the list is about 67–76%. The score is that gap minus the spread, so the whole list looks cheap because the October drop is still inside the 20-day window. That is not a measured edge.

The highest call is the 18 December 57.5 call, implied vol 69.6%, delta +0.50, score 0.67. The highest put is the 18 December 57.5 put, implied vol 66.9%, delta −0.50, score 0.66. The full list is `outputs/options/intc_top.csv`.

Detail: `docs/OPTIONS_MODEL_4.md`.

## What is not in this delivery

- The 60-second loop that retrains every minute. The loop that exists is the seven-session daily forecast above.
- A GitHub port. I asked for the repository and did not receive one. The PDF is a survey of published models, not a method with a loss function to implement.
- A transformer, a multi-task network, a website, and a broker connection. Those were in the first posting. The call cut the job to four ideas.

One page with the four Intel readings side by side: `docs/INTC_SIGNAL.md`.
