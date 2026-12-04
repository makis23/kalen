# Other ideas, same Intel holdout

These checks sit beside the four models and the earnings gate. The rules were fixed in `investigate_ideas.py` before the holdout was scored. Fit uses data through 9 February 2024 only. The score uses 21 February 2025 through 4 November 2026, the same 429 sessions as the LSTM test. The gap between those dates was not used to pick a winner.

```text
.venv\Scripts\python investigate_ideas.py
```

Numbers are in `outputs/ideas/intc_ideas.json`.

On this holdout, 48.3% of days closed up. Always calling the more common sign, which was down, is right 51.7% of the time. That is the majority-class figure already reported for the LSTM. The LSTM itself was right on 47.3% of days. A coin flip on 429 days wanders by about two and a half points, so a hit rate from 47% to 53% is what no-skill looks like here. Being long the whole way finished at 2.10×, with a 63% drawdown.

## Direction

Each rule is long or short the next close-to-close move. Wealth is the compounded result of that position.

| Rule | Hit rate | Wealth | Max drawdown |
|---|---:|---:|---:|
| Always long | 48.5% | 2.10× | −63% |
| 5-day momentum | 52.9% | 0.90× | −67% |
| 20-day momentum | 45.5% | 0.30× | −86% |
| 60-day momentum | 48.7% | 2.28× | −64% |
| Above the 20-day average | 50.1% | 2.02× | −63% |
| Reverse today's move | 50.6% | 0.66× | −64% |
| Yesterday's S&P direction | 46.1% | 0.05× | −97% |

Yesterday's semiconductor-ETF move was right on 49.2% of days and averaged about zero. "VIX up, so short Intel" was right on 49.1% of days and lost 0.23% a day.

Five-day momentum has the best hit rate and still lost money. The days it got right were the small ones. Sixty-day momentum finished a bit above buy-and-hold and took the same drawdown, on a 49% hit rate. Yesterday's S&P move, used as Intel's sign, wiped the position out.

Calls that fire only on some days, scored on the days they fire:

| Call | Days called | Hit rate | Average signed day |
|---|---:|---:|---:|
| RSI below 30 or above 70 | 30% | 50.4% | −0.35% |
| More than 10% from the 20-day average | 34% | 49.7% | −0.35% |
| Near the 252-day high, or 20% below it | 58% | 47.8% | −0.14% |
| Volume spike in the direction of the day, then fade it | 3% (13 days) | 38.5% | −0.17% |
| Intel diverged from SMH by 2%, then fade it | 42% | 48.0% | −0.38% |

A five-session trend, scored every fifth day so the labels do not overlap: 20-day momentum was right on 46.5% of those windows and earned 0.44% per window. Being long earned 0.95% per window.

## Large-move screens

A day is large when the next close-to-close move exceeds twice the trailing 20-day volatility known at the close. That happened on 31 of 429 days, a 7.2% base rate.

| Screen | Flags | Hits | Precision |
|---|---:|---:|---:|
| Earnings date on the calendar | 7 | 4 | 57% |
| Volume more than twice its 20-day average | 18 | 2 | 11% |
| VIX above its 2018–2024 80th percentile | 28 | 3 | 11% |
| RSI below 30 or above 70 | 128 | 13 | 10% |
| Within 2% of the 252-day high | 50 | 4 | 8% |
| Base rate, if every day is a flag | 429 | 31 | 7.2% |
| 20% or more below the 252-day high | 199 | 14 | 7.0% |
| Yesterday was already a large day | 25 | 1 | 4% |

A cutoff taken from trailing volatility in 2018–early 2024 flags 399 of the 429 holdout days, because 2025–26 was a higher-vol period than the fit. Precision falls to 6%. Recall looks high only because the screen is almost always on.

## Volatility, as a width

The absolute close-to-close move has an average size of 3.34% in the holdout. A linear model on today's absolute return, the 5-day average, and the 20-day average (a HAR) has correlation 0.12 with the next absolute move. Average error 2.30 points, against 2.38 for the training average. Adding the VIX level, the S&P return, and the SMH return moves the error from 2.30 to 2.28 and the correlation from 0.12 to 0.13. The forecast average is 2.7%, below the 3.3% that actually happened. The holdout was wilder than 2018–early 2024, and the model keeps that older scale.

The next session's high-to-low range is a different target. Average range 5.08%. The 20-day average range has correlation 0.31 and average error 1.81 points. The HAR on today's range, the 5-day average, and the 20-day average has correlation 0.45 and average error 1.65 points. Recent ranges carry information about the next range. They do not name the outlier close-to-close day. Days in the top of the HAR size forecast, using the training cutoff, had a 6.8% large-move rate. The other days had 9.5%. The quiet forecast is where a day most easily exceeds twice recent volatility.

## Two pieces of the day

The close-to-close move is the overnight gap plus the cash session. On the holdout those two pieces have daily standard deviations of 3.40% and 3.37%. The close-to-close standard deviation is 4.83%. Their correlation is 0.02.

At the next open the gap is already known. Betting that the cash session continues the gap earned about zero. Betting that it reverses the gap was right on 54% of days and also earned about zero. After a gap larger than 3% down (42 days) the cash session averaged −0.69%. That is a small sample. It is not a rule I would trade. The earnings reaction sessions are 7 of these days.

## Size, given the width

Weight = 2% / trailing 20-day volatility, capped at 3. The average weight on the holdout was 0.50.

| Book | Final wealth | Max drawdown | Daily standard deviation |
|---|---:|---:|---:|
| Fully long | 2.10× | −63% | 4.8% |
| Constant half position | 1.64× | −37% | 2.4% |
| Vol target, average weight 0.50 | 1.90× | −32% | 2.5% |

On 29 October 2026 the trailing volatility was 3.4%, so the weight was 0.58. The next session was −28.6%. The vol-targeted book lost 16.7% that day. The rule had cut ordinary exposure. It had not stepped aside for that gap.

## Regime and weekday

Splitting the holdout by whether trailing volatility is above its own past-year median: 283 high-vol days and 146 low-vol days. Average next absolute move 3.43% and 3.16%. Twenty-day momentum was right on 50% of the high-vol days. On the low-vol days it was right on 37% and lost 0.64% a day. The calmer bucket is where a 2-sigma surprise is easier to print, and the trend rule failed there.

Weekday averages in the training years were about zero, except Friday at −0.22%. In the holdout, Wednesday averaged +1.01% and Friday −0.89%. The training pattern does not carry over.

## What I would use

The earnings calendar remains the large-move screen, with 4 hits out of 7 dates. The next session's high-low range is the volatility object that the recent prices actually forecast, and the 2% vol target is the position size that follows from it. On this holdout that size kept most of the buy-and-hold gain and cut the drawdown from 63% to 32%, without seeing 29 October in advance.

I would leave the close-to-close direction models as they are. RSI, moving-average stretch, volume spikes, a high-vol/low-vol switch, weekday, and yesterday's move in the S&P, SMH, or the VIX did not call the next Intel close on this holdout.
