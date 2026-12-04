# Model 4 — Option chain scorer

A live chain reader. It prices each listed call and put with Black-Scholes, then ranks the contracts that actually have a bid and an ask. The rank is a fixed score against the stock's own recent realized volatility. It is not a network trained on option profits. Yahoo's feed does not carry the historical option outcomes that training would need.

```text
.venv\Scripts\python run_options.py --ticker INTC
.venv\Scripts\python -m unittest tests.test_options
```

Outputs land in `outputs/options/`:

- `<ticker>_chain.csv` — every listed call and put, with the quote, the vol gap, and the score when a score exists
- `<ticker>_top.csv` — the highest scores among calls and among puts
- `<ticker>_summary.json` — spot, realized vol, book status, and the top rows
- `<ticker>_chain.png` — implied vol by strike when the book is open, otherwise the last trade by strike

## What the model is for

It answers which listed contracts are less expensive than the stock's recent movement, among the ones that can be traded, in a delta band that is not a deep-in-the-money stock substitute and not a far lottery ticket.

It does not say whether the stock is going up. The LSTM and the CNN are the direction and pattern pieces. A breakout label next to a chain whose implied vol sits far above realized vol means the listed options are charging more than the stock has recently moved. That is the options input. On a closed book there is no such input, and the script says so instead of inventing one.

## The score

Locked before looking at any chain:

```text
score = -(implied vol - 20-day realized vol) - (ask - bid) / mid
```

Realized vol is the sample standard deviation of the last 20 daily log returns, times the square root of 252. A higher score means implied vol is closer to, or below, that realized vol, and the market is tighter.

A contract is ranked only when all of these hold:

| Rule | Value |
|---|---|
| Two-sided market | bid > 0 and ask at least the bid |
| Tenor | 14 to 60 calendar days |
| Implied vol | 5% to 200% |
| Spread | at most 50% of the mid |
| Mid | at least $0.05 |
| Volume | at least 1 |
| Open interest | at least 20 |
| Absolute delta | 0.15 to 0.55 |

Delta, gamma, and vega are Black-Scholes numbers from the contract's own implied vol. The rate is 4% and the dividend yield is 0. Neither is fitted. The column `price_residual` is the market mid minus that Black-Scholes price. It is a diagnostic for the rate and the missing dividend. It is not part of the score.

If fewer than five contracts on the whole chain have a two-sided quote, the book is treated as closed. Scores are left blank. Implied vol from a blank book is not ranked. Yahoo often prints a zero bid, a zero ask, and a coarse implied vol while the US cash session is shut.

## Checks that do not need a live book

Five tests, all offline:

- An at-the-money one-year call with spot 100, strike 100, vol 20%, and zero rates is priced at 7.9656. Put-call parity holds.
- A deep in-the-money call has a delta above 0.95.
- With the same spread, the lower implied vol receives the higher score.
- A zero bid is not scored, and a blank book produces an empty rank.
- Realized vol is computed from the series it is given. A shock after the cutoff does not change the earlier estimate.

## Intel result, 6 November 2026

Command: `.venv\Scripts\python run_options.py --ticker INTC`

The run was taken during the US cash session on 6 November 2026. The last trade in the daily series was **$55.65**. The session was still open, so that print is not the official close. Across 2,116 contracts and 18 expiries, **1,745** had a bid and an ask, and **34** sat inside the tenor and delta band. `outputs/options/intc_top.csv` is the rank. `outputs/options/intc_chain.png` is implied vol by strike for the busiest expiry in the tenor window, with the realized-vol line drawn across it.

20-day realized vol is **136.1%**. The October drop, from $107.08 on 8 October to $52.25 on 5 November, is still inside that window. Implied vol on the top calls and puts is about **67–76%**. Every score on the list is the size of that gap minus the spread. The highest call is the 18 December 57.5, delta +0.50, score 0.67. The highest put is the 18 December 57.5, delta −0.50, score 0.66. A closed book earlier the same day had zero two-sided quotes and produced no rank. A rank against this realized-vol window is the crash in the denominator. It is not a measured edge.
