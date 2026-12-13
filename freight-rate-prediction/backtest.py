"""Forward-in-time evaluation: always train on the past, score the next two months
(the same horizon as the real task). Writes results/backtest.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from freight.data import clean, load
from freight.model import RateModel, flag_outliers

FOLDS = [
    ("May-Jun", "2025-05-01", "2025-07-01"),
    ("Jul-Aug", "2025-07-01", "2025-09-01"),
    ("Sep-Oct", "2025-09-01", "2025-11-01"),
]


class Baseline:
    """Median rate per mile by equipment and distance band."""
    BINS = [0, 150, 300, 600, 1000, 1500, 2200, 1e9]

    def fit(self, train):
        groups = train.assign(
            rpm=train.posted_rate / train.distance,
            band=pd.cut(train.distance, self.BINS),
        )
        self.median_rpm_ = groups.groupby(["equipment", "band"], observed=False)["rpm"].median()
        return self

    def predict(self, loads):
        distance_band = pd.cut(loads.distance, self.BINS)
        groups = pd.MultiIndex.from_arrays([loads.equipment, distance_band])
        return self.median_rpm_.reindex(groups).to_numpy() * loads.distance.to_numpy()


CANDIDATES = {
    "baseline (equipment x distance median)": Baseline,
    "ridge only": lambda: RateModel(use_boost=False),
    "boosting only": lambda: RateModel(use_ridge=False),
    "weekday, no trend or quarter progress": lambda: RateModel(use_trend=False, use_ramp=False),
    "weekday + trend, no quarter progress": lambda: RateModel(use_ramp=False),
    "FINAL (trend + quarter ramp)": lambda: RateModel(),
    "final, outliers kept in training": lambda: RateModel(drop_outliers=False),
    "final + quote_signal (leak, rejected)": lambda: RateModel(extra=["quote_signal"]),
}


def metrics(actual, pred):
    err = np.abs(actual - pred)
    return {"MAE": err.mean(), "MdAE": np.median(err), "MAPE%": 100 * np.mean(err / actual),
            "MdAPE%": 100 * np.median(err / actual), "RMSE": np.sqrt(np.mean(err ** 2))}


def score(model, train, test, suspect_labels):
    predicted = model.fit(train).predict(test)
    actual = test["posted_rate"].to_numpy()
    clean_rows = ~suspect_labels
    all_scores = metrics(actual, predicted)
    clean_scores = metrics(actual[clean_rows], predicted[clean_rows])
    return {**all_scores, "clean_MAE": clean_scores["MAE"], "clean_MAPE%": clean_scores["MAPE%"]}


def main():
    data = clean(load("train_test.csv"))
    rows = []
    for fold, start, end in FOLDS:
        train = data[data.date < start]
        test = data[(data.date >= start) & (data.date < end)]
        suspect_labels = flag_outliers(train, test)
        for name, make in CANDIDATES.items():
            rows.append({"model": name, "fold": fold, **score(make(), train, test, suspect_labels)})
    res = pd.DataFrame(rows)

    # Unseen-city stress test: remove 8 cities from the past, score loads touching them.
    rng = np.random.default_rng(0)
    cities = sorted(set(data.pickup))
    cold = []
    for _ in range(3):
        held = set(rng.choice(cities, 8, replace=False))
        touch = data.pickup.isin(held) | data.delivery.isin(held)
        train = data[(data.date < "2025-09-01") & ~touch]
        test = data[(data.date >= "2025-09-01") & touch]
        cold.append(score(RateModel(), train, test, flag_outliers(train, test)))

    out = Path("results")
    out.mkdir(exist_ok=True)
    res.to_csv(out / "backtest.csv", index=False)
    mean = res.drop(columns="fold").groupby("model", sort=False).mean()
    pd.set_option("display.width", 200)
    print(mean.round(2).to_string())
    print("\nFinal model by fold")
    print(res[res.model == "FINAL (trend + quarter ramp)"].drop(columns="model").round(2).to_string(index=False))
    cold = pd.DataFrame(cold).mean()
    cold.round(3).to_csv(out / "unseen_city.csv", header=["value"])
    print("\nUnseen-city test (mean of 3)")
    print(cold.round(2).to_string())


if __name__ == "__main__":
    main()
