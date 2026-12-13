"""Target = log(rate per mile). Ridge for the smooth, extrapolatable structure;
gradient boosting for what is left over."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge

EQUIPMENT = ["Dry Van", "Reefer", "Flatbed"]
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
ORIGIN = pd.Timestamp("2025-01-01")
OUTLIER_LOG_GAP = 0.25  # clean residuals end near 0.15; corrupted ones start near 0.4


def log_rpm(frame):
    return np.log(frame["posted_rate"] / frame["distance"]).to_numpy()


def _basic(f, weight_fill):
    d = f["distance"].to_numpy()
    X = pd.DataFrame(index=f.index)
    X["log_distance"] = np.log(d)
    X["log_distance_sq"] = np.log(d) ** 2
    X["inv_distance"] = 100.0 / d
    for e in EQUIPMENT[1:]:
        X[f"is_{e}"] = (f["equipment"] == e).astype(float)
    X["weight"] = f["weight"].fillna(weight_fill) / 1e4
    return X


def flag_outliers(train, rows=None):
    """Flag suspect labels using a reference fit on the training rows."""
    fill = train["weight"].median()
    train_features = _basic(train, fill)
    center = train_features.mean()
    scale = train_features.std().replace(0, 1)
    fit = HuberRegressor(alpha=1e-4, max_iter=1000).fit(
        (train_features - center) / scale, log_rpm(train)
    )
    if rows is None:
        rows = train
    features = (_basic(rows, fill) - center) / scale
    return np.abs(log_rpm(rows) - fit.predict(features)) > OUTLIER_LOG_GAP


def quarter_progress(dates):
    """0 on the first day of a quarter, 1 on the last."""
    q = dates.dt.to_period("Q")
    start = q.dt.start_time
    end = q.dt.end_time.dt.normalize()
    return (dates - start).dt.days / (end - start).dt.days


class RateModel:
    def __init__(self, use_trend=True, use_ramp=True, use_boost=True, use_ridge=True,
                 extra=(), drop_outliers=True):
        self.use_trend, self.use_boost, self.use_ridge = use_trend, use_boost, use_ridge
        self.use_ramp = use_ramp
        self.extra, self.drop_outliers = list(extra), drop_outliers

    def _linear_features(self, f):
        X = _basic(f, self.weight_fill_)
        X["market_day"] = f["market_day"].fillna(self.market_fill_)
        for k in range(1, 7):
            X[f"dow_{k}"] = (f["date"].dt.dayofweek == k).astype(float)
        if self.use_trend:
            X["years"] = (f["date"] - ORIGIN).dt.days / 365.0
        if self.use_ramp:
            # Rates build up towards quarter-end and reset on the 1st (see figures/).
            progress = quarter_progress(f["date"])
            X["ramp_sq"] = 3.0 * progress ** 2
            X["ramp_4th"] = 3.0 * progress ** 4
        for c in COORDS:
            X[c] = f[c] / 10.0
        # Unseen cities get all zeros and fall back on their coordinates.
        cities = {f"{side}={city}": (f[side] == city).astype(float) * 0.5
                  for side in ("pickup", "delivery") for city in self.cities_}
        X = pd.concat([X, pd.DataFrame(cities, index=f.index)], axis=1)
        for c in self.extra:
            X[c] = f[c]
        return X

    def _tree_features(self, f):
        X = _basic(f, self.weight_fill_)
        for c in COORDS + ["market_day"] + self.extra:
            X[c] = f[c]
        X["delta_lat"] = f["delivery_lat"] - f["pickup_lat"]
        X["delta_lon"] = f["delivery_lon"] - f["pickup_lon"]
        return X  # deliberately no date: trees cannot extrapolate into Nov/Dec

    def fit(self, train):
        if self.drop_outliers:
            train = train[~flag_outliers(train)]
        self.weight_fill_ = train["weight"].median()
        self.market_fill_ = train["market_day"].median()
        self.cities_ = sorted(set(train["pickup"]) | set(train["delivery"]))
        y = log_rpm(train)
        base = np.full(len(y), y.mean())
        self.mean_ = y.mean()
        self.ridge_ = None
        if self.use_ridge:
            self.ridge_ = Ridge(alpha=0.3).fit(self._linear_features(train), y)
            base = self.ridge_.predict(self._linear_features(train))
        self.boost_ = None
        if self.use_boost:
            self.boost_ = HistGradientBoostingRegressor(
                loss="absolute_error", learning_rate=0.03, max_iter=400,
                max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,
                early_stopping=False, random_state=0,
            ).fit(self._tree_features(train), y - base)
        return self

    def predict(self, f):
        z = (self.ridge_.predict(self._linear_features(f)) if self.ridge_ is not None
             else np.full(len(f), self.mean_))
        if self.boost_ is not None:
            z = z + self.boost_.predict(self._tree_features(f))
        return np.exp(z) * f["distance"].to_numpy()
