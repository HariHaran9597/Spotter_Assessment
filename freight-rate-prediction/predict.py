"""Train on all of Jan-Oct and write both submission files."""
import pandas as pd

from freight.data import DATA_DIR, clean, load
from freight.model import COORDS, RateModel


def december_features(inputs, history, validation):
    """The chart inputs lack coordinates and market_index. Coordinates come from a
    city lookup; the market level is that date's median in validation.csv."""
    f = inputs.drop(columns="predicted_rate").copy()
    every = pd.concat([history, validation])
    for side in ("pickup", "delivery"):
        table = every.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first()
        f = f.join(table, on=side)
    daily = validation.groupby("date")["market_day"].first()
    f["market_day"] = f["date"].map(daily)
    f["market_index"] = f["market_day"]
    assert not f[COORDS + ["market_day"]].isna().any().any()
    return f


def main():
    history, validation = clean(load("train_test.csv")), clean(load("validation.csv"))
    model = RateModel().fit(history)

    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    preds = pd.Series(model.predict(validation), index=validation["load_id"])
    template["predicted_rate"] = template["load_id"].map(preds).round(2)
    assert template["predicted_rate"].notna().all()
    template.to_csv("validation_predictions.csv", index=False)

    inputs = load("december_chart_inputs.csv")
    inputs["predicted_rate"] = model.predict(december_features(inputs, history, validation)).round(2)
    path = DATA_DIR / "december_chart_inputs.csv"
    inputs.to_csv(path, index=False, date_format="%Y-%m-%d")
    print(f"Wrote validation_predictions.csv ({len(template):,} rows) and {path.name}")


if __name__ == "__main__":
    main()
