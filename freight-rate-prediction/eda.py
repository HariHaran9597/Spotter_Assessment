"""Reproduces the data-quality findings and the two report figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight.data import clean, load
from freight.model import RateModel, flag_outliers, log_rpm

TEAL = "#064A56"


def main():
    Path("figures").mkdir(exist_ok=True)
    raw, raw_val = load("train_test.csv"), load("validation.csv")
    data, val = clean(raw), clean(raw_val)
    bad = flag_outliers(data)

    for name, f in (("train", raw), ("validation", raw_val)):
        print(f"{name}: {len(f):,} rows, {f.date.min():%Y-%m-%d} to {f.date.max():%Y-%m-%d}")
        print(f"  missing weight {f.weight.isna().sum()}, missing market_index {f.market_index.isna().sum()}, "
              f"negative weight {(f.weight < 0).sum()}")
    print(f"training rates flagged as suspect: {bad.sum()} ({bad.mean():.2%})")
    new = (set(val.pickup) | set(val.delivery)) - (set(data.pickup) | set(data.delivery))
    print(f"cities only in validation: {sorted(new)}")
    touched = (val.pickup.isin(new) | val.delivery.isin(new)).mean()
    print(f"validation loads touching an unseen city: {touched:.1%}")

    # The relationship with the target changes by month.
    ok = data[~bad].assign(rpm=lambda d: d.posted_rate / d.distance)
    corr = ok.groupby(ok.date.dt.month)[["quote_signal", "rpm"]].apply(
        lambda g: g.quote_signal.corr(g.rpm))
    # Validation has no target, so compare against the rate a clean model expects.
    model = RateModel().fit(data)
    expected = pd.Series(model.predict(val) / val.distance.to_numpy(), index=val.index)
    for month, g in val.groupby(val.date.dt.month):
        corr.loc[month] = g.quote_signal.corr(expected[g.index])
    print("quote_signal correlation (Nov-Dec use model predictions):", corr.round(2).to_dict())
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=170)
    ax.bar(corr.index, corr.values, color=[TEAL if m <= 10 else "#C1502E" for m in corr.index])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(1, 13), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    ax.set_title("quote_signal vs rate per mile (orange: validation, vs model expectation)", fontsize=10)
    ax.set_ylabel("correlation")
    fig.tight_layout()
    fig.savefig("figures/quote_signal_leak.png")
    plt.close(fig)

    # 2. Daily price level left after lane, equipment and weight effects.
    calendar = RateModel(use_boost=False).fit(data)
    X = calendar._linear_features(ok)
    coef = pd.Series(calendar.ridge_.coef_, index=X.columns)
    time_cols = ["market_day", "years", "ramp_sq", "ramp_4th"] + [f"dow_{k}" for k in range(1, 7)]
    level = log_rpm(ok) - calendar.ridge_.predict(X) + X[time_cols].to_numpy() @ coef[time_cols].to_numpy()
    daily = pd.DataFrame({"date": ok.date, "level": level, "market": ok.market_day}).groupby("date").median()
    slope, icept = np.polyfit(daily.market, daily.level, 1)
    rest = daily.level - (slope * daily.market + icept)
    fig, axes = plt.subplots(2, 1, figsize=(9, 5), dpi=170, sharex=True)
    axes[0].plot(daily.index, daily.market, color=TEAL, lw=1.2)
    axes[0].set_title("Daily market_index", fontsize=10)
    axes[1].plot(daily.index, rest * 100, color=TEAL, lw=1.2)
    axes[1].set_title("Price level left after removing market_index (%)", fontsize=10)
    for q in ("2025-04-01", "2025-07-01", "2025-10-01"):
        axes[1].axvline(pd.Timestamp(q), color="#C1502E", ls="--", lw=0.9)
    fig.tight_layout()
    fig.savefig("figures/market_level.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
