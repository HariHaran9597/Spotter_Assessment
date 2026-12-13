"""Loading and cleaning. Every rule here was found during EDA (see eda.py)."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, parse_dates=["date"])


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Fix feature problems. Never uses posted_rate, so it is safe on any split."""
    out = frame.copy()
    # About 0.6-1.2% of weights are negative; their magnitudes look like normal loads.
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["weight"] = out["weight"].abs()
    # market_index is a noisy per-load reading of one daily market level, so the
    # same-day median is both a denoiser and the fill for missing values.
    out["market_day"] = out.groupby("date")["market_index"].transform("median")
    return out
