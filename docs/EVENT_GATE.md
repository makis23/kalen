# Our view — earnings calendar gate

A fifth piece, beside the four price models. It does not forecast the next close. It says when those forecasts should be stood down.

Intel's reports in this calendar are stamped at 16:00 New York time. The move Kalen is pointing at is usually the next morning's open, not a trend the LSTM can see in the prior closes.

```text
.venv\Scripts\python run_events.py --ticker INTC
```

Output: `outputs/events/intc_earnings.csv` and `outputs/events/intc_summary.json`.

## What it found

36 reports had a following session in the price history.

| | Median absolute overnight gap |
|---|---|
| Earnings night | 6.6% |
| Ordinary night | 0.7% |

Ten of the 36 earnings gaps were larger than 10%. The session after the 29 October 2026 report opened about 30% below the prior close. The session after 23 April 2026 opened about 21% above it. Both dates were on the calendar before the close. The LSTM's call on each was a fraction of a percent.

The reported EPS surprise matched the sign of the gap on 18 of 36 reports. That is a coin flip, and the surprise is published with the report, so it was never available as an input.

## The rule

On a scheduled earnings session, ignore the LSTM, the CNN, and the turning-point call. The calendar says a large overnight gap is ordinary for that date. It does not say whether the gap is up or down.

The next Intel earnings session after 6 November 2026 is 28 January 2027.

Days that are not on the calendar can still jump. The session after 17 September 2025 was a large gap and was not an earnings date. This gate does not cover those.
