"""Ingestion layer: load the five input CSVs into a dict of DataFrames.

Each file is validated for existence, expected columns, parsable dates, and
missing values. Anything unexpected raises loudly — we never silently coerce.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


# Schema: filename (without extension) -> required columns.
# The `date` column is always parsed as datetime64[ns].
EXPECTED_SCHEMA: dict[str, list[str]] = {
    "daily_metrics": [
        "date", "city", "search_volume", "conversion_rate",
        "avg_booking_value", "gbv",
    ],
    "listing_availability": [
        "date", "city", "available_listing_nights",
        "search_impressions", "availability_ratio",
    ],
    "session_metrics": [
        "date", "city", "page_load_p95_secs", "checkout_error_rate",
        "payment_failure_rate", "funnel_dropoff_rate",
    ],
    "hotel_rates": [
        "date", "city", "airbnb_avg_nightly_rate",
        "hotel_benchmark_rate", "price_ratio",
    ],
    "algorithm_changelog": [
        "date", "change_type", "description", "markets_affected",
    ],
}


class IngestError(RuntimeError):
    """Raised when input data is missing, malformed, or unparsable."""


def _load_one(path: Path, required_cols: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise IngestError(f"Missing input file: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise IngestError(f"Failed to parse CSV {path}: {exc}") from exc

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise IngestError(
            f"{path.name} is missing required columns: {missing_cols}. "
            f"Found: {list(df.columns)}"
        )

    try:
        df["date"] = pd.to_datetime(df["date"], errors="raise")
    except Exception as exc:
        raise IngestError(f"{path.name}: unparsable values in `date` column: {exc}") from exc

    null_counts = df[required_cols].isna().sum()
    nulls = null_counts[null_counts > 0]
    if not nulls.empty:
        raise IngestError(
            f"{path.name} contains missing values in columns: {nulls.to_dict()}"
        )

    return df


def load_all(data_dir: str | Path = "data") -> dict[str, pd.DataFrame]:
    """Load every expected CSV from `data_dir` and return a keyed dict.

    Raises IngestError on any missing file, missing column, unparsable date,
    or null in a required column.
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise IngestError(f"Data directory not found: {data_dir.resolve()}")

    frames: dict[str, pd.DataFrame] = {}
    for name, cols in EXPECTED_SCHEMA.items():
        frames[name] = _load_one(data_dir / f"{name}.csv", cols)

    # Sort date-keyed tables chronologically so downstream rolling windows
    # can assume a monotonic time axis.
    for name, df in frames.items():
        if name == "algorithm_changelog":
            frames[name] = df.sort_values("date").reset_index(drop=True)
        else:
            frames[name] = df.sort_values(["date", "city"]).reset_index(drop=True)

    return frames
