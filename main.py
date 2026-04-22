"""End-to-end anomaly detection pipeline orchestrator.

Runs ingestion, detection, localisation, diagnosis and summarisation in
sequence. Detection can surface multiple alert days; the orchestrator
walks them in chronological order and stops at the first alert whose
diagnosis produces a confirmed non-seasonal root cause. This matches the
"catch real incidents, dismiss seasonal noise" loop an on-call system
runs continuously.

Usage:
    python main.py
"""

from __future__ import annotations

import textwrap
from typing import Any

from src.ingest import load_all
from src.detect import detect_all, DetectionResult, DETECT_THRESHOLD, BASELINE_WINDOW
from src.localise import localise, LocalisationResult
from src.diagnose import diagnose, DiagnosisResult, Finding
from src.summarise import summarise


SEASONALITY_HYPOTHESIS = "H3_seasonality"
RULE_WIDTH = 78

# Human-readable labels — internal codes never reach the console.
HYPOTHESIS_LABEL = {
    "H1_supply":       "H1  Supply",
    "H2_ux":           "H2  UX / checkout",
    "H3_seasonality":  "H3  Seasonality",
    "H4_price":        "H4  Price competitiveness",
}
SIGNAL_LABEL = {
    "gbv":                "global GBV",
    "search_volume":      "global search volume",
    "conversion_rate":    "global conversion rate",
    "avg_booking_value":  "global avg booking value",
}
DRIVER_LABEL = {
    "search_volume":      "search volume",
    "conversion_rate":    "conversion rate",
    "avg_booking_value":  "avg booking value",
}
RESULT_TAG = {
    "ruled_out":     "[  RULED OUT  ]",
    "flagged":       "[   FLAGGED   ]",
    "inconclusive":  "[ INCONCLUSIVE ]",
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _rule(char: str = "=") -> str:
    return char * RULE_WIDTH


def _print_section(title: str) -> None:
    print()
    print(_rule())
    print(title)
    print(_rule())


def _format_z(z: float | dict[str, Any]) -> str:
    if isinstance(z, dict):
        return f"max |z| = {max(abs(v) for v in z.values()):.2f}"
    return f"z = {z:+.2f}"


def _format_finding_line(f: Finding) -> str:
    label = HYPOTHESIS_LABEL.get(f.hypothesis, f.hypothesis)
    tag = RESULT_TAG.get(f.result, f.result)
    z_str = _format_z(f.z_score)
    residual = f"residual {f.residual:.2f}" if f.result == "flagged" else ""
    return f"    {tag}  {label:30s}  {z_str:<14s}  {residual}"


def _price_evidence_lines(f: Finding) -> list[str]:
    """For a flagged H4, print the direction and changelog match inline."""
    if f.hypothesis != "H4_price" or f.result != "flagged":
        return []
    details = f.details or {}
    direction_map = {
        "airbnb_rates_rose":  "Airbnb rates rose",
        "airbnb_rates_fell":  "Airbnb rates fell",
        "hotel_rates_rose":   "hotel rates rose",
        "hotel_rates_fell":   "hotel rates fell",
    }
    lines: list[str] = []
    airbnb_z = details.get("airbnb_rate", {}).get("z")
    hotel_z = details.get("hotel_rate", {}).get("z")
    direction = direction_map.get(details.get("direction_of_causality", ""), "n/a")
    if airbnb_z is not None and hotel_z is not None:
        lines.append(
            f"        └ direction: {direction} "
            f"(airbnb z={airbnb_z:+.2f}, hotel z={hotel_z:+.2f})"
        )
    matches = details.get("changelog_matches") or []
    if matches:
        m = matches[0]
        date = m.get("date")
        date_str = date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date)
        lines.append(
            f"        └ changelog: {date_str} "
            f"[{m.get('markets_affected', '')}] "
            f"{m.get('description', '')}"
        )
    else:
        lines.append("        └ changelog: no city-specific entry within ±7d")
    return lines


# ---------------------------------------------------------------------------
# Per-alert and final display
# ---------------------------------------------------------------------------

def _print_alert_block(
    i: int, total: int,
    alert: DetectionResult,
    loc: LocalisationResult,
    diag: DiagnosisResult,
    skipped: bool,
) -> None:
    print()
    print(f"  Alert {i} of {total}  —  {alert.alert_date.date()}")
    print(f"    Triggering signal:  {SIGNAL_LABEL.get(alert.triggering_signal, alert.triggering_signal)}"
          f"   z = {alert.triggering_zscore:+.2f}")
    print(f"    Anomalous driver:   {DRIVER_LABEL.get(alert.anomalous_driver, alert.anomalous_driver)}")
    print(f"    Localised to:       {loc.city}"
          f"   z = {loc.city_zscore:+.2f}   "
          f"({loc.deviation_pct * 100:+.1f}% vs own 7-day baseline)")
    print(f"    Hypothesis tests:")
    for f in diag.findings:
        print(_format_finding_line(f))
        for line in _price_evidence_lines(f):
            print(line)

    if diag.confirmed_cause:
        label = HYPOTHESIS_LABEL.get(diag.confirmed_cause, diag.confirmed_cause)
        if skipped:
            print(f"    Confirmed cause:    {label}  →  dismissed (seasonal pattern, skipping)")
        else:
            note = (
                "external-evidence override (changelog match)"
                if diag.confirmed_cause == "H4_price"
                else "highest residual among flagged"
            )
            print(f"    Confirmed cause:    {label}   ({note})")
    else:
        print(f"    Confirmed cause:    none  →  no hypothesis flagged above threshold")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run() -> str:
    _print_section("TILT ANOMALY PIPELINE")

    print()
    print("[0/4] Ingesting data ...")
    frames = load_all("data")
    dm = frames["daily_metrics"]
    print(
        f"      loaded 5 tables  |  "
        f"date range {dm['date'].min().date()} → {dm['date'].max().date()}  |  "
        f"{dm['city'].nunique()} cities"
    )

    print()
    print("[1/4] Phase 1 — Detect")
    print(f"      Signals monitored:  global GBV, global conversion rate")
    print(
        f"      Baseline:           {BASELINE_WINDOW}-day trailing window "
        f"(excludes current day so an anomaly never dilutes its own baseline)"
    )
    print(f"      Threshold:          z < {DETECT_THRESHOLD:.1f}σ on any monitored signal")
    alerts = detect_all(frames["daily_metrics"])

    # Report the actual z-score scan results per signal — what Phase 1 computed.
    daily = alerts[0].global_daily
    print(f"      Z-score scan:")
    for sig, label in [("gbv", "global GBV"), ("conversion_rate", "global conversion rate")]:
        z_series = daily[f"{sig}_z"]
        min_z = z_series.min()
        min_date = daily.loc[z_series.idxmin(), "date"].date()
        n_below = int((z_series < DETECT_THRESHOLD).sum())
        print(
            f"        {label:28s} min z = {min_z:+.2f} on {min_date}  "
            f"|  {n_below} day(s) below threshold"
        )
    print(f"      → {len(alerts)} distinct alert day(s) to investigate:")
    for a in alerts:
        sig_label = SIGNAL_LABEL.get(a.triggering_signal, a.triggering_signal)
        print(f"          {a.alert_date.date()}  {sig_label}  z = {a.triggering_zscore:+.2f}")

    print()
    print("[2/4] Phase 2 — Localise   +   [3/4] Phase 3 — Diagnose")
    print(
        "      Each alert from Phase 1 is investigated independently: (a) segment"
    )
    print(
        "      the anomalous driver across cities to pick the market with the"
    )
    print(
        "      largest drop, then (b) run four hypotheses in cost order to find"
    )
    print("      the root cause.")
    print()
    print(
        "      Note on the dates below: the synthetic data embeds a strong annual"
    )
    print(
        "      dip that repeats on the same calendar day every year. Any alert"
    )
    print(
        "      whose year-over-year gap is within historical noise is dismissed"
    )
    print(
        "      as seasonality (a recurring pattern — no action). The loop stops at"
    )
    print(
        "      the first alert that breaks the annual pattern, i.e. the first"
    )
    print("      non-seasonal confirmed cause.")

    chosen_alert = chosen_loc = chosen_diag = None
    for i, alert in enumerate(alerts, start=1):
        loc = localise(
            frames["daily_metrics"],
            alert_date=alert.alert_date,
            driver=alert.anomalous_driver,
        )
        diag = diagnose(
            frames,
            city=loc.city,
            alert_date=alert.alert_date,
            driver=alert.anomalous_driver,
            observed_deviation_pct=loc.deviation_pct,
        )

        is_seasonal = diag.confirmed_cause == SEASONALITY_HYPOTHESIS
        non_seasonal_confirmed = (
            diag.confirmed_cause is not None and not is_seasonal
        )
        _print_alert_block(i, len(alerts), alert, loc, diag, skipped=is_seasonal)

        chosen_alert, chosen_loc, chosen_diag = alert, loc, diag
        if non_seasonal_confirmed:
            print()
            print(f"      → non-seasonal root cause confirmed on alert {i}, stopping iteration.")
            break

    assert chosen_diag is not None and chosen_alert is not None

    print()
    print("[4/4] Phase 4 — Summarise (mock LLM)")
    summary = summarise(chosen_diag)

    _print_section("PLAIN-ENGLISH SUMMARY")
    # Wrap for readability at ~78 cols.
    for paragraph in summary.split("\n"):
        if paragraph.strip():
            print(textwrap.fill(paragraph, width=RULE_WIDTH))
        else:
            print()
    print(_rule())
    return summary


if __name__ == "__main__":
    run()
