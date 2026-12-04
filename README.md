# Four stock-prediction prototypes

Four separate models for Kalen Hanshaw. Each one answers a different question. None of them is a trading system.

The original notebook, `LTSM-Code.ipynb`, is unchanged and still fails on current Yahoo Finance data. Use the scripts below.

```text
.venv\Scripts\python -m unittest discover -s tests
.venv\Scripts\python run_lstm.py --ticker INTC
.venv\Scripts\python run_cnn.py --ticker INTC
.venv\Scripts\python run_concavity.py --ticker INTC
.venv\Scripts\python run_options.py --ticker INTC
```

Python 3.12. Dependencies are in `requirements.txt`. The virtual environment in `.venv` already has them.

## What each script does

| Script | Question | Intel result, runs of 6 November 2026 |
|---|---|---|
| `run_lstm.py` | What is the next close, and is it up or down? | Does not beat “tomorrow equals today.” MAE $2.07 vs $2.04. Directional accuracy 47.3% vs 51.7% for the majority side. |
| `run_cnn.py` | Is the next five sessions a continuation, a reversal, or a breakout? | Breakout is the only class with precision and recall both near 60%. Reversal does not work. |
| `run_concavity.py` | Is a local high, local low, or inflection forming? | A few points of balanced accuracy over 25%. Turn precision is poor. Daily and weekly only. |
| `run_options.py` | Which listed calls and puts look cheap versus recent realized vol? | Live book on 6 November: 1,745 two-sided quotes, 34 in the band. The list sits under 136% realized vol because of the October drop. That gap is not an edge. |

Write-ups: `docs/LSTM_MODEL_1.md`, `docs/CNN_MODEL_2.md`, `docs/CONCAVITY_MODEL_3.md`, `docs/OPTIONS_MODEL_4.md`.

The note for the client is `docs/FOR_KALEN.md`. The one-page Intel reading is `docs/INTC_SIGNAL.md`.

## What this package does not include

- A 60-second live loop that retrains every minute.
- A transformer, a multi-task network, a website, or a broker connection.
- Algorithms from a GitHub repository. None was provided. The PDF in this folder is a literature survey.
- A yearly concavity model. There are not enough yearly bars. Monthly and quarterly are curvature readings, not fitted models.
- A trained model of option profits. Yahoo does not provide the historical option outcomes that would require.
