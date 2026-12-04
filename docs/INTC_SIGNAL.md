# Intel signal card

The LSTM, CNN, and turning-point lines use the **5 November 2026** close, **$52.25**. The options line uses the **6 November** session, last trade **$55.65**, while the US cash session was still open. These four lines are not a combined trade.

| Model | Reading | How hard to lean on it |
|---|---|---|
| LSTM | Next session **$52.50**, up **0.49%**. Strength **0.02** of 1. | Do not lean. On the holdout it lost to “no change,” and it calls up on 90% of days. |
| CNN | **Breakout**, probabilities 0.35 / 0.23 / 0.42. | Weak. Breakout here means the later close leaves the 20-day channel, up or down. Price is at the bottom of that range. Reversal does not work on the holdout. |
| Concavity, daily | **No turn**, probability 0.99. Slope still down, curvature still down. | The daily model does not time turns. “No turn” is also what it says most days. |
| Concavity, weekly | **Local low**, probability 0.93. The calculus rule says no turn. | Do not use the 0.93. That class was right on 14% of its weekly holdout calls. |
| Options | **Rank filled.** 1,745 two-sided quotes, 34 in band. Top call: 18 Dec 57.5, IV 69.6%, score 0.67. Top put: 18 Dec 57.5, IV 66.9%, score 0.66. | Implied vol on the list is 67–76% against 136% realized vol. The October drop is still in that window, so the list looks cheap. That is not an edge. |

The seven-session LSTM path, one step per session, skipping Veterans Day on 11 November:

| Session | Close |
|---|---|
| 6 November | $52.50 |
| 9 November | $52.73 |
| 10 November | $52.92 |
| 12 November | $53.10 |
| 13 November | $53.27 |
| 16 November | $53.43 |
| 17 November | $53.59 |

That climb is the small upward bias compounding. It is not a measured trend.
