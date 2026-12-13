# Freight rate prediction

Ridge regression predicts log dollars per mile from distance, equipment,
weight, location, market level and calendar terms. A small gradient boosting
model fits the remaining error. Multiply the exponentiated prediction by
distance to get the total rate in dollars.

## Run locally

Use Python 3.11 and put the four CSVs from the assessment in
`freight-rate-prediction/data/`. Rename the supplied files as follows if the
download names use hyphens.

| Download | Expected filename in `data/` |
|---|---|
| `train-test.csv` | `train_test.csv` |
| `validation.csv` | `validation.csv` |
| `validation-predictions-template.csv` | `validation_predictions_template.csv` |
| `december-chart-inputs.csv` | `december_chart_inputs.csv` |

From the repository root, run:

```bash
cd freight-rate-prediction
python -m pip install -r requirements.txt
python eda.py
python backtest.py
python predict.py --output-dir scorer_results
python score.py --predictions scorer_results/validation_predictions.csv --december-predictions scorer_results/december_predictions.csv
```

`eda.py` writes figures to `figures/`. `backtest.py` writes per-fold metrics
and the unseen-city check to `results/`. The provided scorer checks the two
output files and renders `scorer_results/candidate_december.png`.

## Validation

Each fold trains on the preceding months and tests the next two months
(May–June, July–August, September–October). Across all test rows, average MAPE
was **3.95%** versus **6.89%** for the baseline. On rows whose labels passed a
training-fit residual check, the scores were **1.59%** and **4.61%**. The
calendar terms were motivated by exploration across January–October, which
makes this backtest a development estimate.

`quote_signal` tracks the target with opposite signs in different labelled
months and loses that relationship in August. The final model excludes it.
For the 12,000 loads, the model uses each date's median of the market readings
supplied in the prediction batch. The fixed December chart holds the market
level at the training median so that the calendar drives changes in the line.
