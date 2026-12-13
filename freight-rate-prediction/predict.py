"""Train on January through October and write the two prediction files."""

import argparse
from pathlib import Path

import pandas as pd

from freight.data import DATA_DIR, clean, load
from freight.model import COORDS, RateModel


def december_features(inputs, history, market_level):
    features = inputs.drop(columns="predicted_rate")
    for side in ("pickup", "delivery"):
        columns = [f"{side}_lat", f"{side}_lon"]
        locations = history.groupby(side)[columns].median()
        features = features.join(locations, on=side)
    if features[COORDS].isna().any().any():
        raise ValueError("A city in the December lane has no coordinates in the training data.")

    # Hold market conditions fixed so the chart isolates the date features.
    features["market_day"] = market_level
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    history = clean(load("train_test.csv"))
    validation = clean(load("validation.csv"))
    model = RateModel().fit(history)

    template = pd.read_csv(DATA_DIR / "validation_predictions_template.csv")
    if (
        not template["load_id"].is_unique
        or not validation["load_id"].is_unique
        or set(template["load_id"]) != set(validation["load_id"])
    ):
        raise ValueError("The validation data and template must have the same unique load IDs.")
    rates = pd.Series(model.predict(validation), index=validation["load_id"])
    template["predicted_rate"] = template["load_id"].map(rates).round(2)

    december = load("december_chart_inputs.csv")
    chart_features = december_features(december, history, model.market_fill_)
    december["predicted_rate"] = model.predict(chart_features).round(2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    validation_path = args.output_dir / "validation_predictions.csv"
    december_path = args.output_dir / "december_predictions.csv"
    template.to_csv(validation_path, index=False)
    december.to_csv(december_path, index=False, date_format="%Y-%m-%d")
    print(f"Wrote {validation_path} ({len(template):,} loads) and {december_path}.")


if __name__ == "__main__":
    main()
