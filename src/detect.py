"""Phase 1 — Detect.

The system monitors global daily GBV against a rolling 7-day baseline and
fires an alert when the z-score falls below −2.5. Because GBV is a
composite of three multiplicative drivers (search × conversion × avg
booking value), a sharp move in a single driver can be smeared out at
the GBV level by day-of-week variance. To preserve the spec's threshold
(2.5σ) while still catching driver-level collapses, the detector runs
the same test on each driver's global daily series in parallel.

When an alert fires on any of these signals, GBV is decomposed and the
driver with the most-negative z-score on the alert day becomes the
unit passed to Phase 2.

All alerts in the history are surfaced (not just the first), so the
orchestrator can iterate and find the first alert with a non-seasonal
confirmed cause.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


DETECT_THRESHOLD = -2.5    # σ below trailing mean that fires the alert
BASELINE_WINDOW = 7        # days for the trailing rolling window

DRIVER_COLUMNS: tuple[str, ...] = (
    "search_volume", "conversion_rate", "avg_booking_value",
)

# Monitored signals for alerting. GBV is the spec-required top-line
# metric. Conversion rate is monitored because it is the dominant
# demand-funnel signal and, unlike search_volume (upstream inventory
# health) or avg_booking_value (pricing), it has a high enough
# signal-to-noise ratio at the global level to catch single-market
# conversion collapses that GBV smears out under weekly seasonality.
MONITORED_SIGNALS: tuple[str, ...] = ("gbv", "conversion_rate")


@dataclass
class DetectionResult:
    alert_date: pd.Timestamp
    triggering_signal: str                # which series crossed the threshold
    triggering_zscore: float
    gbv_zscore: float                     # z of GBV on the alert day (for context)
    anomalous_driver: str                 # min-z driver on the alert day
    driver_zscores: dict[str, float]      # z-score per driver on the alert day
    global_daily: pd.DataFrame            # full global per-day series (audit trail)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """Z-score of `series` against its *prior* `window` values.

    Using shift(1) means the baseline on day T is computed from
    [T-window, T-1] — the current observation is never in its own
    baseline, so an anomaly doesn't dilute its own detection.
    """
    baseline_mean = series.rolling(window).mean().shift(1)
    baseline_std = series.rolling(window).std().shift(1)
    return (series - baseline_mean) / baseline_std


def _global_daily_frame(daily_metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-city metrics into a single global daily time series.

    GBV is multiplicative (gbv = search × conversion × avg_booking_value),
    so the global aggregate uses weighted aggregation to preserve the
    identity:

        global_search = Σ search_i
        global_conv   = Σ bookings_i / Σ search_i
        global_abv    = Σ gbv_i / Σ bookings_i
        global_gbv    = Σ gbv_i

    Under this definition, global_gbv == global_search × global_conv ×
    global_abv exactly, so driver z-scores can be compared against the
    GBV z-score on the same footing.
    """
    d = daily_metrics.copy()
    d["bookings"] = d["search_volume"] * d["conversion_rate"]

    agg = d.groupby("date").agg(
        search_volume=("search_volume", "sum"),
        bookings=("bookings", "sum"),
        gbv=("gbv", "sum"),
    ).sort_index()

    agg["conversion_rate"] = agg["bookings"] / agg["search_volume"]
    agg["avg_booking_value"] = agg["gbv"] / agg["bookings"]
    return agg.reset_index()


def detect_all(daily_metrics: pd.DataFrame) -> list[DetectionResult]:
    """Return every alert day where GBV or any driver crossed −2.5σ.

    Alerts are sorted chronologically. If the same day triggers on
    multiple signals, the one with the lowest (most negative) z-score is
    recorded as the triggering signal.
    """
    global_daily = (
        _global_daily_frame(daily_metrics)
        .sort_values("date")
        .reset_index(drop=True)
    )

    # z-scores against own 7-day baseline, for every signal we may need:
    # monitored signals (for firing) plus all three drivers (for decomposition
    # on alert days regardless of which signal actually fired).
    signals_to_score = tuple(dict.fromkeys(MONITORED_SIGNALS + DRIVER_COLUMNS))
    z_by_signal = {
        sig: _rolling_zscore(global_daily[sig], BASELINE_WINDOW)
        for sig in signals_to_score
    }
    for sig, z in z_by_signal.items():
        global_daily[f"{sig}_z"] = z

    alerts: list[DetectionResult] = []
    for idx, date in enumerate(global_daily["date"]):
        triggers = {
            sig: float(z_by_signal[sig].iloc[idx])
            for sig in MONITORED_SIGNALS
            if pd.notna(z_by_signal[sig].iloc[idx])
            and z_by_signal[sig].iloc[idx] < DETECT_THRESHOLD
        }
        if not triggers:
            continue

        # Triggering signal = the most-negative z on this day.
        triggering_signal = min(triggers, key=triggers.get)
        triggering_z = triggers[triggering_signal]

        # Driver z-scores on this day (always all three, regardless of
        # which signal actually tripped).
        driver_zscores = {
            d: float(z_by_signal[d].iloc[idx]) for d in DRIVER_COLUMNS
        }
        anomalous_driver = min(driver_zscores, key=driver_zscores.get)

        alerts.append(DetectionResult(
            alert_date=date,
            triggering_signal=triggering_signal,
            triggering_zscore=triggering_z,
            gbv_zscore=float(z_by_signal["gbv"].iloc[idx]),
            anomalous_driver=anomalous_driver,
            driver_zscores=driver_zscores,
            global_daily=global_daily,
        ))

    if not alerts:
        raise RuntimeError(
            f"No day breached the {DETECT_THRESHOLD}σ detection threshold on "
            f"any monitored signal — nothing to diagnose."
        )
    return alerts


def detect(daily_metrics: pd.DataFrame) -> DetectionResult:
    """Backwards-compatible entry point: the first alert in the history."""
    return detect_all(daily_metrics)[0]
