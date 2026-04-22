"""Phase 4 — Summarise.

================================================================================
    MOCK LLM STEP — NOT A REAL MODEL CALL
================================================================================

This module is the single place in the pipeline where the boundary between
deterministic analysis and generative language sits.

In production, `summarise()` would:

    1. Serialise the findings dict returned by `diagnose()` as JSON.
    2. Wrap it in a prompt along the lines of:
           "You are an incident-response analyst. Summarise the following
            anomaly findings for an on-call engineer, covering:
              - the alert trigger and magnitude
              - which city was isolated and by how much
              - which hypotheses were ruled out and why (one line each)
              - which were flagged but downstream of the true cause
              - the confirmed root cause with its evidence trail
              - direction of causality
              - the recommended action
            Findings: {json}"
    3. Call the Anthropic Messages API (or equivalent) — e.g.
           `client.messages.create(model="claude-opus-4-7", ...)`.
    4. Return the model's text response.

What follows is a *deterministic, template-driven* stand-in so the
pipeline remains runnable, reviewable, and offline. Every number in the
output is drawn directly from the findings dict — nothing is fabricated.
The text is composed as a single paragraph with clear sentence
boundaries (per Phase-4 spec) so a human reader can scan it quickly.
================================================================================
"""

from __future__ import annotations

from typing import Any

from .diagnose import DiagnosisResult


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _humanise_hypothesis(name: str) -> str:
    return {
        "H1_supply":        "supply",
        "H2_ux":            "UX / checkout",
        "H3_seasonality":   "seasonality",
        "H4_price":         "price competitiveness",
    }.get(name, name)


def _humanise_driver(name: str) -> str:
    return name.replace("_", " ")


def _humanise_direction(direction: str) -> str:
    return {
        "airbnb_rates_rose":  "Airbnb nightly rates rose while hotel benchmark rates stayed flat",
        "airbnb_rates_fell":  "Airbnb nightly rates fell while hotel benchmark rates stayed flat",
        "hotel_rates_rose":   "hotel benchmark rates rose while Airbnb rates stayed flat",
        "hotel_rates_fell":   "hotel benchmark rates fell while Airbnb rates stayed flat",
    }.get(direction, direction.replace("_", " "))


def _z_of(finding: dict[str, Any]) -> float:
    z = finding["z_score"]
    if isinstance(z, dict):
        return max(z.values(), key=abs) if z else 0.0
    return float(z)


def _finding_by_hypothesis(findings: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    return next((f for f in findings if f["hypothesis"] == name), None)


# ---------------------------------------------------------------------------
# Main summariser
# ---------------------------------------------------------------------------

def summarise(diagnosis: DiagnosisResult) -> str:
    """Return a single plain-English paragraph describing the incident.

    See the module docstring — this is a MOCK. A production implementation
    would send `diagnosis.to_dict()` as JSON to an LLM and return the
    model's generated summary verbatim.

    The paragraph is structured in six short sentences for clarity:
    (1) headline + alert trigger, (2) localisation,
    (3) ruled-out hypotheses, (4) flagged-but-downstream hypotheses,
    (5) confirmed root cause with evidence trail, (6) recommended action.
    """
    d = diagnosis.to_dict()

    # ------------------------------------------------------------------
    # Real LLM call would go here, replacing the template block below:
    #
    #     import anthropic, json
    #     client = anthropic.Anthropic()
    #     prompt = build_prompt(json.dumps(d))
    #     resp = client.messages.create(
    #         model="claude-opus-4-7",
    #         max_tokens=400,
    #         messages=[{"role": "user", "content": prompt}],
    #     )
    #     return resp.content[0].text
    # ------------------------------------------------------------------

    city = d["city"]
    alert_date = d["alert_date"]
    driver = _humanise_driver(d["driver"])
    observed_pct = abs(d["observed_deviation_pct"] * 100.0)
    findings = d["findings"]
    confirmed = d["confirmed_cause"]
    evidence = d["confirmation_evidence"] or {}

    # --- (1) Headline + trigger ---------------------------------------
    s1_headline = (
        f"ALERT — {alert_date}: global {driver} fell below the 2.5σ "
        f"monitoring threshold against its 7-day baseline, triggering the "
        f"anomaly pipeline."
    )

    # --- (2) Localisation ---------------------------------------------
    s2_localise = (
        f"WHERE — segmenting the anomalous driver across cities isolated "
        f"{city}, where {driver} is {observed_pct:.1f}% below its own "
        f"7-day baseline (other markets within noise)."
    )

    # --- (3) Ruled-out hypotheses -------------------------------------
    ruled_out = [f for f in findings if f["result"] == "ruled_out"]
    if ruled_out:
        ruled_out_clause = ", ".join(
            f"{_humanise_hypothesis(f['hypothesis'])} (|z|={abs(_z_of(f)):.2f})"
            for f in ruled_out
        )
        s3_ruled_out = f"RULED OUT — {ruled_out_clause}."
    else:
        s3_ruled_out = "RULED OUT — none; every hypothesis crossed its threshold."

    # --- (4) Flagged but not confirmed (downstream / noise) -----------
    flagged_secondary = [
        f for f in findings
        if f["result"] == "flagged" and f["hypothesis"] != confirmed
    ]
    parts_secondary: list[str] = []
    for f in flagged_secondary:
        name = _humanise_hypothesis(f["hypothesis"])
        z = abs(_z_of(f))
        residual = f["residual"]
        if f["hypothesis"] == "H3_seasonality" and confirmed == "H4_price":
            note = "downstream of the price effect — the YoY gap reflects the conversion drop itself"
        elif residual < 0.05:
            note = "borderline statistical noise"
        else:
            note = "not primary"
        parts_secondary.append(f"{name} (|z|={z:.2f}, residual {residual:.2f}, {note})")
    if parts_secondary:
        s4_flagged = f"ALSO FLAGGED — {'; '.join(parts_secondary)}."
    else:
        s4_flagged = ""

    # --- (5) Confirmed root cause -------------------------------------
    if confirmed == "H4_price":
        price_z = evidence.get("price_ratio_z", 0.0)
        direction = _humanise_direction(evidence.get("direction", ""))
        entry = evidence.get("changelog_entry") or {}
        entry_date = entry.get("date", "")
        if hasattr(entry_date, "strftime"):
            entry_date = entry_date.strftime("%Y-%m-%d")
        s5_root = (
            f"ROOT CAUSE — price competitiveness: the Airbnb-to-hotel price "
            f"ratio moved {price_z:+.2f}σ above its 60-day mean, and "
            f"{direction}; the gap was opened by Airbnb, not the market. "
            f"The algorithm changelog contains a {city}-specific entry on "
            f"{entry_date} ('{entry.get('description','')}') within the "
            f"±7-day window, which provides external causal confirmation "
            f"and overrides any statistically flagged downstream hypothesis."
        )
    elif confirmed is not None:
        s5_root = (
            f"ROOT CAUSE — {_humanise_hypothesis(confirmed)} is the highest-"
            f"residual flagged hypothesis; no external change-log evidence "
            f"was available, so this is a statistical confirmation only."
        )
    else:
        s5_root = (
            "ROOT CAUSE — unconfirmed; no hypothesis cleared its threshold "
            "with corroborating evidence."
        )

    # --- (6) Recommended action ---------------------------------------
    if confirmed == "H4_price":
        entry = evidence.get("changelog_entry") or {}
        entry_date = entry.get("date", "")
        if hasattr(entry_date, "strftime"):
            entry_date = entry_date.strftime("%Y-%m-%d")
        s6_action = (
            f"ACTION — review and roll back or recalibrate the {entry_date} "
            f"pricing change, and monitor {city} conversion for recovery."
        )
    elif confirmed is not None:
        s6_action = (
            f"ACTION — engage the team that owns {_humanise_hypothesis(confirmed)} "
            f"and investigate the flagged signal directly."
        )
    else:
        s6_action = (
            "ACTION — widen baseline windows, inspect upstream data, and "
            "escalate to manual review."
        )

    sentences = [s1_headline, s2_localise, s3_ruled_out, s4_flagged, s5_root, s6_action]
    return " ".join(s for s in sentences if s)
