"""Predict log dollars per mile with ridge and a boosted residual model."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
ORIGIN = pd.Timestamp("2025-01-01")
OUTLIER_LOG_GAP = 0.25


def log_rpm(frame):
    return np.log(frame["posted_rate"] / frame["distance"]).to_numpy()


def _load_features(loads, weight_fill):
    distance = loads["distance"].to_numpy()
    log_distance = np.log(distance)
    features = pd.DataFrame(index=loads.index)
    features["log_distance"] = log_distance
    features["log_distance_sq"] = log_distance ** 2
    features["inv_distance"] = 100.0 / distance
    for equipment in EQUIPMENT[1:]:
        features[f"is_{equipment}"] = loads["equipment"].eq(equipment).astype(float)
    features["weight"] = loads["weight"].fillna(weight_fill) / 1e4
    return features


def flag_outliers(train, rows=None):
    """Flag suspect labels using a reference fit on the training rows."""
    fill = train["weight"].median()
    train_features = _load_features(train, fill)
    center = train_features.mean()
    scale = train_features.std().replace(0, 1)
    fit = HuberRegressor(alpha=1e-4, max_iter=1000).fit(
        (train_features - center) / scale, log_rpm(train)
    )
    if rows is None:
        rows = train
    features = (_load_features(rows, fill) - center) / scale
    return np.abs(log_rpm(rows) - fit.predict(features)) > OUTLIER_LOG_GAP


def quarter_progress(dates):
    """0 on the first day of a quarter, 1 on the last."""
    q = dates.dt.to_period("Q")
    start = q.dt.start_time
    end = q.dt.end_time.dt.normalize()
    return (dates - start).dt.days / (end - start).dt.days


class RateModel:
    def __init__(
        self, use_trend=True, use_ramp=True, use_boost=True, use_ridge=True,
        extra=(), drop_outliers=True,
    ):
        self.use_trend = use_trend
        self.use_ramp = use_ramp
        self.use_boost = use_boost
        self.use_ridge = use_ridge
        self.extra = list(extra)
        self.drop_outliers = drop_outliers

    def _linear_features(self, loads):
        features = _load_features(loads, self.weight_fill_)
        features["market_day"] = loads["market_day"].fillna(self.market_fill_)
        dates = loads["date"]
        weekday = dates.dt.dayofweek
        for day in range(1, 7):
            features[f"dow_{day}"] = weekday.eq(day).astype(float)
        if self.use_trend:
            features["years"] = (dates - ORIGIN).dt.days / 365.0
        if self.use_ramp:
            progress = quarter_progress(dates)
            features["ramp_sq"] = 3.0 * progress ** 2
            features["ramp_4th"] = 3.0 * progress ** 4
        for column in COORDS:
            features[column] = loads[column] / 10.0

        # New cities have no city indicator, but their coordinates are still used.
        cities = {
            f"{side}={city}": loads[side].eq(city).astype(float) * 0.5
            for side in ("pickup", "delivery")
            for city in self.cities_
        }
        features = pd.concat([features, pd.DataFrame(cities, index=loads.index)], axis=1)
        for column in self.extra:
            features[column] = loads[column]
        return features

    def _tree_features(self, loads):
        # The ridge model carries the calendar effects into future months.
        features = _load_features(loads, self.weight_fill_)
        for column in COORDS + ["market_day"] + self.extra:
            features[column] = loads[column]
        features["delta_lat"] = loads["delivery_lat"] - loads["pickup_lat"]
        features["delta_lon"] = loads["delivery_lon"] - loads["pickup_lon"]
        return features

    def fit(self, train):
        if self.drop_outliers:
            train = train[~flag_outliers(train)]
        self.weight_fill_ = train["weight"].median()
        self.market_fill_ = train["market_day"].median()
        self.cities_ = sorted(set(train["pickup"]) | set(train["delivery"]))
        target = log_rpm(train)
        self.mean_ = target.mean()
        base_prediction = np.full(len(train), self.mean_)
        self.ridge_ = None
        if self.use_ridge:
            linear_features = self._linear_features(train)
            self.ridge_ = Ridge(alpha=0.3).fit(linear_features, target)
            base_prediction = self.ridge_.predict(linear_features)
        self.boost_ = None
        if self.use_boost:
            residual = target - base_prediction
            self.boost_ = HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.03,
                max_iter=400,
                max_leaf_nodes=15,
                min_samples_leaf=100,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=0,
            ).fit(self._tree_features(train), residual)
        return self

    def predict(self, loads):
        if self.ridge_ is None:
            log_rate = np.full(len(loads), self.mean_)
        else:
            log_rate = self.ridge_.predict(self._linear_features(loads))
        if self.boost_ is not None:
            log_rate += self.boost_.predict(self._tree_features(loads))
        return np.exp(log_rate) * loads["distance"].to_numpy()
