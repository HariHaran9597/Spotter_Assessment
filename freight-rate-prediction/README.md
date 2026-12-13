# Freight Rate Prediction

Predicts the posted rate of 12,000 loads for November-December 2025 from labelled
loads for January-October 2025.

**Forward-in-time backtest:** 1.6% MAPE on clean rows, 3.9% on all rows
(baseline: 4.6% and 6.9%).

## Run

Requires Python 3.10+. Put the assessment files in `data/` (they are not committed):
`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`,
`december_chart_inputs.csv`.

```bash
python -m pip install -r requirements.txt
python eda.py        # data-quality findings and figures/
python backtest.py   # model comparison, results/
python predict.py    # validation_predictions.csv + fills December inputs
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Layout

| File | Purpose |
|---|---|
| `freight/data.py` | Loading and cleaning |
| `freight/model.py` | Outlier filter, features, ridge + gradient boosting |
| `backtest.py` | Rolling two-month folds and unseen-city test |
| `predict.py` | Final training and submission files |
| `eda.py` | Evidence for the findings below |
| `score.py` | Provided scorer, unchanged |

## Key findings

1. **`quote_signal` is a leak.** In most training months it equals rate per mile
   (or 4.15 minus it). In August and in Nov-Dec it carries no signal. Excluded.
2. **Rates build up towards each quarter-end and reset on the 1st.** Modelling this
   cuts clean-row MAPE from 3.2% to 1.6%.
3. **1.4% of training rates are corrupted** and are removed from training only.
4. Negative and missing weights, missing `market_index`, and 8 cities that appear
   only in the validation file.

## Model

Target is `log(posted_rate / distance)`. A ridge regression captures distance,
equipment, weight, location, market level and calendar effects, which have to
extrapolate into future dates. A shallow gradient-boosted model, with no date
features, fits the remaining residual.
