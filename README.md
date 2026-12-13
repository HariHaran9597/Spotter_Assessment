# Freight rate prediction

Predicts the total posted rate for 12,000 loads in November and December 2025
from 48,000 labelled loads in January through October.

[Validation predictions CSV](freight-rate-prediction/validation_predictions.csv)

## Results

| Model | All-row MAPE |
|---|---:|
| Median rate per mile by equipment and distance band | 6.89% |
| Ridge and boosting with weekday features only for time | 5.51% |
| Ridge and boosting with weekday and trend features | 6.45% |
| Ridge with weekday, trend, and quarter progress features | 4.03% |
| Final ridge and residual boosting model | **3.95%** |

These are averages over three chronological folds. Each fold trains on all
earlier months and tests the next two months. The test windows were May–June,
July–August, and September–October. Spotter holds the final labels.

## Method

Ridge predicts log dollars per mile using load, market, and calendar features.
A gradient boosting model predicts the error left by ridge. The sum is converted
back to dollars per mile and multiplied by distance.

The final model excludes `quote_signal`. Its correlation with the target flips
sign across labelled months and drops near zero in August. The strongest gain
came from adding quarter progress features. They let the model learn a rise
toward the end of a quarter and a reset at the start of the next.

The ordinary load predictions use the median market reading for each date in
the supplied batch. The fixed December chart uses the training median market
level so the date is the only input that varies. The quarter pattern was
identified during development, and training contains no earlier December.

## Run locally

Use Python 3.11. Put the four assessment CSVs in
`freight-rate-prediction/data/` under these names.

| Attachment | Local filename |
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

The scorer checks both CSVs and writes `scorer_results/candidate_december.png`.
The exploratory figures and fold metrics are written to `figures/` and
`results/`.

## Code

| File | Purpose |
|---|---|
| [freight/data.py](freight-rate-prediction/freight/data.py) | Load CSVs, fix weight signs, and aggregate market readings |
| [freight/model.py](freight-rate-prediction/freight/model.py) | Build features, filter suspect training labels, and fit both models |
| [eda.py](freight-rate-prediction/eda.py) | Reproduce data findings and plots |
| [backtest.py](freight-rate-prediction/backtest.py) | Compare models on chronological folds and hold out cities |
| [predict.py](freight-rate-prediction/predict.py) | Train on all labelled rows and fill the two output templates |
| [score.py](freight-rate-prediction/score.py) | Spotter's file checks and December chart |
