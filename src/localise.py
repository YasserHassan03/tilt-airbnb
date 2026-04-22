"""Phase 2 — Localise.

Given the anomalous global driver and the alert date, segment the signal
across cities and compute each city's z-score against its own trailing
7-day baseline. The city with the most negative z-score (largest drop) is
the unit we hand to the diagnosis phase.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .detect import BASELINE_WINDOW


@dataclass
class LocalisationResult:
    city: str
    driver: str
    city_zscore: float
    per_city_zscores: dict[str, float]
    deviation_pct: float   # (observed - baseline) / baseline, on alert date


def localise(
    daily_metrics: pd.DataFrame,
    alert_date: pd.Timestamp,
    driver: str,
) -> LocalisationResult:
    """Return the city whose `driver` z-score is most negative on `alert_date`."""
    if driver not in daily_metrics.columns:
        raise ValueError(f"Driver column `{driver}` not in daily_metrics")

    per_city: dict[str, float] = {}
    per_city_deviation: dict[str, float] = {}

    # Build a per-city time series for the driver, compute trailing z-score,
    # and record each city's reading on the alert day.
    for city, group in daily_metrics.groupby("city"):
        g = group.sort_values("date").reset_index(drop=True)
        baseline_mean = g[driver].rolling(BASELINE_WINDOW).mean().shift(1)
        baseline_std = g[driver].rolling(BASELINE_WINDOW).std().shift(1)
        z = (g[driver] - baseline_mean) / baseline_std

        row_mask = g["date"] == alert_date
        if not row_mask.any():
            # Alert date absent for this city — skip rather than guess.
            continue

        idx = row_mask.idxmax()
        z_val = z.iloc[idx]
        mean_val = baseline_mean.iloc[idx]
        obs_val = g[driver].iloc[idx]

        per_city[city] = float(z_val) if pd.notna(z_val) else float("nan")
        if pd.notna(mean_val) and mean_val != 0:
            per_city_deviation[city] = float((obs_val - mean_val) / mean_val)
        else:
            per_city_deviation[city] = float("nan")

    # Pick the city with the most negative z-score (largest drop).
    # Filter NaNs out defensively; if every city is NaN we fail loudly.
    valid = {c: z for c, z in per_city.items() if pd.notna(z)}
    if not valid:
        raise RuntimeError(
            f"No city produced a valid z-score on {alert_date.date()} — "
            "baseline window may be insufficient."
        )

    flagged_city = min(valid, key=valid.get)
    return LocalisationResult(
        city=flagged_city,
        driver=driver,
        city_zscore=per_city[flagged_city],
        per_city_zscores=per_city,
        deviation_pct=per_city_deviation[flagged_city],
    )
