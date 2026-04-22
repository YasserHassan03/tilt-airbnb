"""Phase 3 — Diagnose.

Run four hypotheses in strict order of investigation cost, cheapest first:

    H1  Supply                (listing availability)
    H2  UX / checkout          (page load, errors, payments, funnel)
    H3  Seasonality            (year-over-year conversion variability)
    H4  Price competitiveness  (Airbnb vs hotel benchmark + changelog)

Each hypothesis produces a finding record with a z-score, a pass/fail
decision against a published threshold, and a residual score — the share
of the observed driver deviation attributable to that hypothesis. If
multiple hypotheses clear their threshold we rank them by residual
contribution rather than stopping at the first flagged cause.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd


# Thresholds — single source of truth for the decision rules described
# in the Tilt Airbnb case document.
SUPPLY_SIGMA = 1.0             # H1 ruled out if |z| < SUPPLY_SIGMA
UX_SIGMA = 1.0                 # H2 ruled out if every signal |z| <= UX_SIGMA
SEASONALITY_SIGMA = 1.0        # H3 ruled out if |z| < SEASONALITY_SIGMA
PRICE_FLAG_SIGMA = 1.5         # H4 flagged if price ratio z > PRICE_FLAG_SIGMA

SUPPLY_BASELINE_DAYS = 28
UX_BASELINE_DAYS = 28
PRICE_BASELINE_DAYS = 60
CHANGELOG_WINDOW_DAYS = 7


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Finding:
    hypothesis: str
    data_source: str
    signal: str
    decision_rule: str
    result: str                     # "flagged" | "ruled_out" | "inconclusive"
    z_score: float | dict[str, float]
    residual: float                 # fraction of observed deviation explained
    details: dict[str, Any] = field(default_factory=dict)


class InsufficientBaseline(RuntimeError):
    """Raised when there aren't enough pre-alert days to evaluate a hypothesis."""


@dataclass
class DiagnosisResult:
    city: str
    alert_date: pd.Timestamp
    driver: str
    observed_deviation_pct: float
    findings: list[Finding]
    confirmed_cause: str | None
    confirmation_evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "city": self.city,
            "alert_date": self.alert_date.strftime("%Y-%m-%d"),
            "driver": self.driver,
            "observed_deviation_pct": self.observed_deviation_pct,
            "findings": [asdict(f) for f in self.findings],
            "confirmed_cause": self.confirmed_cause,
            "confirmation_evidence": self.confirmation_evidence,
        }


# ---------------------------------------------------------------------------
# Rolling-baseline helper
# ---------------------------------------------------------------------------

def _baseline_zscore(
    df: pd.DataFrame,
    city: str,
    column: str,
    alert_date: pd.Timestamp,
    window_days: int,
) -> tuple[float, float, float]:
    """Return (z, observed, baseline_mean) for `column` on `alert_date`.

    Baseline = trailing `window_days` values strictly *before* alert_date
    for the given city. Current day is excluded from its own baseline.
    """
    city_df = df[df["city"] == city].sort_values("date").reset_index(drop=True)
    if city_df.empty:
        raise ValueError(f"No rows for city={city} in provided frame")

    hist = city_df[city_df["date"] < alert_date].tail(window_days)
    if len(hist) < window_days:
        raise InsufficientBaseline(
            f"Only {len(hist)} days of baseline for {city}/{column} before "
            f"{alert_date.date()} — need {window_days}."
        )

    obs_row = city_df[city_df["date"] == alert_date]
    if obs_row.empty:
        raise ValueError(f"No observation for {city} on {alert_date.date()}")
    observed = float(obs_row[column].iloc[0])

    mean = float(hist[column].mean())
    std = float(hist[column].std())
    z = (observed - mean) / std if std > 0 else 0.0
    return z, observed, mean


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------

def _hypothesis_supply(listings: pd.DataFrame, city: str, alert_date: pd.Timestamp) -> Finding:
    z, observed, mean = _baseline_zscore(
        listings, city, "availability_ratio", alert_date, SUPPLY_BASELINE_DAYS,
    )
    flagged = abs(z) >= SUPPLY_SIGMA
    return Finding(
        hypothesis="H1_supply",
        data_source="listing_availability.csv",
        signal="availability_ratio",
        decision_rule=f"ruled out if |z| < {SUPPLY_SIGMA}σ vs {SUPPLY_BASELINE_DAYS}d baseline",
        result="flagged" if flagged else "ruled_out",
        z_score=float(z),
        residual=0.0,     # filled in after all hypotheses have run
        details={"observed": observed, "baseline_mean": mean},
    )


def _hypothesis_ux(sessions: pd.DataFrame, city: str, alert_date: pd.Timestamp) -> Finding:
    ux_signals = [
        "page_load_p95_secs",
        "checkout_error_rate",
        "payment_failure_rate",
        "funnel_dropoff_rate",
    ]
    z_per_signal: dict[str, float] = {}
    details: dict[str, Any] = {}
    for col in ux_signals:
        z, observed, mean = _baseline_zscore(
            sessions, city, col, alert_date, UX_BASELINE_DAYS,
        )
        z_per_signal[col] = float(z)
        details[col] = {"observed": observed, "baseline_mean": mean, "z": float(z)}

    max_abs_z = max(abs(z) for z in z_per_signal.values())
    # Spec: ruled out if *none* has moved > 1σ.
    flagged = max_abs_z > UX_SIGMA
    return Finding(
        hypothesis="H2_ux",
        data_source="session_metrics.csv",
        signal=", ".join(ux_signals),
        decision_rule=f"ruled out if every |z| <= {UX_SIGMA}σ vs {UX_BASELINE_DAYS}d baseline",
        result="flagged" if flagged else "ruled_out",
        z_score=z_per_signal,
        residual=0.0,
        details=details,
    )


def _hypothesis_seasonality(
    daily_metrics: pd.DataFrame,
    city: str,
    alert_date: pd.Timestamp,
) -> Finding:
    """Check whether the observed conversion dip is just a seasonal move.

    For every date d where we also have conversion for d − 365, compute the
    YoY gap (conv[d] - conv[d-365]). The historical variability of these
    gaps gives us a null distribution. Compare the alert-date YoY gap
    against that distribution.
    """
    city_df = (
        daily_metrics[daily_metrics["city"] == city]
        .sort_values("date")
        .set_index("date")
    )

    conv = city_df["conversion_rate"]
    yoy_gap = conv - conv.shift(freq="365D")
    # Drop alert-date and later values from the historical distribution so
    # current anomaly doesn't contaminate its own null.
    history = yoy_gap[yoy_gap.index < alert_date].dropna()

    if history.empty:
        # Not enough history — can't judge seasonality. Surface as "flagged"
        # rather than silently passing.
        return Finding(
            hypothesis="H3_seasonality",
            data_source="daily_metrics.csv",
            signal="YoY conversion gap",
            decision_rule=(
                f"ruled out if |z| < {SEASONALITY_SIGMA}σ vs historical YoY variability"
            ),
            result="flagged",
            z_score=float("nan"),
            residual=0.0,
            details={"note": "insufficient YoY history to evaluate"},
        )

    hist_mean = float(history.mean())
    hist_std = float(history.std())
    current_gap = yoy_gap.loc[alert_date] if alert_date in yoy_gap.index else np.nan
    if pd.isna(current_gap):
        current_gap = float("nan")
        z = float("nan")
    else:
        current_gap = float(current_gap)
        z = (current_gap - hist_mean) / hist_std if hist_std > 0 else 0.0

    flagged = (not np.isnan(z)) and abs(z) >= SEASONALITY_SIGMA
    return Finding(
        hypothesis="H3_seasonality",
        data_source="daily_metrics.csv",
        signal="YoY conversion gap",
        decision_rule=(
            f"ruled out if |z| < {SEASONALITY_SIGMA}σ vs historical YoY variability"
        ),
        result="flagged" if flagged else "ruled_out",
        z_score=float(z),
        residual=0.0,
        details={
            "current_yoy_gap": current_gap,
            "historical_mean": hist_mean,
            "historical_std": hist_std,
            "history_days": int(len(history)),
        },
    )


def _hypothesis_price(
    hotel_rates: pd.DataFrame,
    changelog: pd.DataFrame,
    city: str,
    alert_date: pd.Timestamp,
) -> Finding:
    z_ratio, observed_ratio, baseline_ratio = _baseline_zscore(
        hotel_rates, city, "price_ratio", alert_date, PRICE_BASELINE_DAYS,
    )
    flagged = z_ratio > PRICE_FLAG_SIGMA

    # Direction of causality: compare *independent* z-scores of the two
    # underlying rate series. Whichever moved defines the direction.
    z_airbnb, airbnb_obs, airbnb_mean = _baseline_zscore(
        hotel_rates, city, "airbnb_avg_nightly_rate", alert_date, PRICE_BASELINE_DAYS,
    )
    z_hotel, hotel_obs, hotel_mean = _baseline_zscore(
        hotel_rates, city, "hotel_benchmark_rate", alert_date, PRICE_BASELINE_DAYS,
    )
    if abs(z_airbnb) > abs(z_hotel):
        direction = "airbnb_rates_rose" if z_airbnb > 0 else "airbnb_rates_fell"
    else:
        direction = "hotel_rates_fell" if z_hotel < 0 else "hotel_rates_rose"

    # Changelog cross-reference — case-insensitive *exact* match on the
    # flagged city. Global entries are explicitly excluded.
    window_start = alert_date - timedelta(days=CHANGELOG_WINDOW_DAYS)
    window_end = alert_date + timedelta(days=CHANGELOG_WINDOW_DAYS)
    cl = changelog[
        (changelog["date"] >= window_start)
        & (changelog["date"] <= window_end)
        & (changelog["markets_affected"].str.strip().str.casefold() == city.casefold())
    ]
    matched_entries = cl.to_dict(orient="records")

    details: dict[str, Any] = {
        "price_ratio": {
            "observed": observed_ratio,
            "baseline_mean": baseline_ratio,
            "z": float(z_ratio),
        },
        "airbnb_rate": {
            "observed": airbnb_obs,
            "baseline_mean": airbnb_mean,
            "z": float(z_airbnb),
        },
        "hotel_rate": {
            "observed": hotel_obs,
            "baseline_mean": hotel_mean,
            "z": float(z_hotel),
        },
        "direction_of_causality": direction,
        "changelog_matches": matched_entries,
        "changelog_window_days": CHANGELOG_WINDOW_DAYS,
    }

    return Finding(
        hypothesis="H4_price",
        data_source="hotel_rates.csv + algorithm_changelog.csv",
        signal="price_ratio (airbnb / hotel benchmark)",
        decision_rule=(
            f"flagged if z > {PRICE_FLAG_SIGMA}σ above {PRICE_BASELINE_DAYS}d mean; "
            f"confirmed if a city-specific changelog entry exists within ±{CHANGELOG_WINDOW_DAYS}d"
        ),
        result="flagged" if flagged else "ruled_out",
        z_score=float(z_ratio),
        residual=0.0,
        details=details,
    )


# ---------------------------------------------------------------------------
# Residual scoring
# ---------------------------------------------------------------------------

def _residual_scores(findings: list[Finding]) -> dict[str, float]:
    """Distribute the observed deviation across flagged hypotheses.

    Heuristic (simplicity wins when we have one observation per hypothesis):
    for each flagged finding, take the excess z above its flagging threshold
    as a measure of the signal's strength, then normalise across all flagged
    findings so contributions sum to 1.0. Ruled-out hypotheses score 0.

    This is a pragmatic ranking score, not a calibrated elasticity model.
    In production we would fit a regression of conversion against each
    hypothesis's signal and use the partial R² — see README.
    """
    thresholds = {
        "H1_supply": SUPPLY_SIGMA,
        "H2_ux": UX_SIGMA,
        "H3_seasonality": SEASONALITY_SIGMA,
        "H4_price": PRICE_FLAG_SIGMA,
    }

    excess: dict[str, float] = {}
    for f in findings:
        # Only "flagged" hypotheses contribute; "ruled_out" and
        # "inconclusive" both score 0.
        if f.result != "flagged":
            excess[f.hypothesis] = 0.0
            continue
        # For H2 the z_score is a dict — use the largest |z|.
        if isinstance(f.z_score, dict):
            z_mag = max(abs(v) for v in f.z_score.values())
        else:
            z_mag = abs(f.z_score)
        t = thresholds[f.hypothesis]
        excess[f.hypothesis] = max(0.0, z_mag - t)

    total = sum(excess.values())
    if total <= 0:
        return {k: 0.0 for k in excess}
    return {k: v / total for k, v in excess.items()}


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def _safe(hypothesis: str, data_source: str, signal: str, decision_rule: str,
          func, *args, **kwargs) -> Finding:
    """Run a hypothesis test; degrade to 'inconclusive' if baseline is too short."""
    try:
        return func(*args, **kwargs)
    except InsufficientBaseline as exc:
        return Finding(
            hypothesis=hypothesis,
            data_source=data_source,
            signal=signal,
            decision_rule=decision_rule,
            result="inconclusive",
            z_score=float("nan"),
            residual=0.0,
            details={"reason": str(exc)},
        )


def diagnose(
    frames: dict[str, pd.DataFrame],
    city: str,
    alert_date: pd.Timestamp,
    driver: str,
    observed_deviation_pct: float,
) -> DiagnosisResult:
    """Run all four hypotheses, in order, against the flagged city.

    Hypotheses whose baselines aren't long enough at this point in the
    data history degrade to "inconclusive" rather than raising — early
    alerts can still produce a partial diagnosis.
    """
    # Cheapest-first ordering is intentional: if H1 or H2 are obviously
    # flagged we still run the rest so the findings dict is complete and
    # the residual scoring can compare contributions.
    findings: list[Finding] = [
        _safe(
            "H1_supply", "listing_availability.csv", "availability_ratio",
            f"ruled out if |z| < {SUPPLY_SIGMA}σ vs {SUPPLY_BASELINE_DAYS}d baseline",
            _hypothesis_supply, frames["listing_availability"], city, alert_date,
        ),
        _safe(
            "H2_ux", "session_metrics.csv",
            "page_load_p95_secs, checkout_error_rate, payment_failure_rate, funnel_dropoff_rate",
            f"ruled out if every |z| <= {UX_SIGMA}σ vs {UX_BASELINE_DAYS}d baseline",
            _hypothesis_ux, frames["session_metrics"], city, alert_date,
        ),
        _safe(
            "H3_seasonality", "daily_metrics.csv", "YoY conversion gap",
            f"ruled out if |z| < {SEASONALITY_SIGMA}σ vs historical YoY variability",
            _hypothesis_seasonality, frames["daily_metrics"], city, alert_date,
        ),
        _safe(
            "H4_price", "hotel_rates.csv + algorithm_changelog.csv",
            "price_ratio (airbnb / hotel benchmark)",
            (
                f"flagged if z > {PRICE_FLAG_SIGMA}σ above {PRICE_BASELINE_DAYS}d mean; "
                f"confirmed if a city-specific changelog entry exists within ±{CHANGELOG_WINDOW_DAYS}d"
            ),
            _hypothesis_price, frames["hotel_rates"], frames["algorithm_changelog"],
            city, alert_date,
        ),
    ]

    residuals = _residual_scores(findings)
    for f in findings:
        f.residual = residuals.get(f.hypothesis, 0.0)

    # Determine confirmed cause.
    #
    # External-evidence rule: if H4 (price) is flagged AND the changelog
    # contains a city-specific entry within the alert window, H4 wins
    # outright — a matching deploy is the strongest causal evidence
    # available and overrides statistical residual ranking, which can be
    # inflated by downstream effects (e.g. a price-driven conversion drop
    # also widens the YoY gap, inflating H3's z-score).
    #
    # Otherwise fall back to the flagged hypothesis with the highest
    # residual. Pure statistical flagging without corroborating evidence
    # is reported but not "confirmed" unless it's the only signal.
    confirmed_cause: str | None = None
    confirmation_evidence: dict[str, Any] = {}
    flagged = [f for f in findings if f.result == "flagged"]

    h4 = next((f for f in flagged if f.hypothesis == "H4_price"), None)
    if h4 is not None and h4.details.get("changelog_matches"):
        confirmed_cause = "H4_price"
        confirmation_evidence = {
            "direction": h4.details["direction_of_causality"],
            "changelog_entry": h4.details["changelog_matches"][0],
            "price_ratio_z": h4.details["price_ratio"]["z"],
        }
    elif flagged:
        flagged.sort(key=lambda f: f.residual, reverse=True)
        top = flagged[0]
        confirmed_cause = top.hypothesis
        confirmation_evidence = {"finding": asdict(top)}

    return DiagnosisResult(
        city=city,
        alert_date=alert_date,
        driver=driver,
        observed_deviation_pct=observed_deviation_pct,
        findings=findings,
        confirmed_cause=confirmed_cause,
        confirmation_evidence=confirmation_evidence,
    )
