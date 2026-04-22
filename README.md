# Tilt Airbnb — Anomaly Detection Pipeline

A minimal, modular Python pipeline that detects a GBV anomaly in synthetic
Airbnb data, localises it to a city, diagnoses the root cause by eliminating
hypotheses in cost order, and prints a plain-English summary of the
findings. The architecture mirrors the three-phase design in
`Tilt_Airbnb_Case.docx`.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+ required. Dependencies are `pandas` and `numpy` only.

## Run

From the repo root:

```bash
python main.py
```

No arguments. The pipeline reads from `data/`, prints one progress line per
phase, and prints the generated summary at the end.

## What the pipeline does

Given five CSVs of daily Airbnb metrics across six cities, the pipeline
executes the three-phase design from the Tilt case document:

| Phase | Module | What it does |
| --- | --- | --- |
| 1 — Detect | `src/detect.py` | Computes daily global GBV (sum across cities) plus its three multiplicative drivers (search × conversion × avg booking value), then computes each series' z-score against its own 7-day trailing baseline. An alert fires on any day where GBV **or** global conversion rate crosses −2.5σ. On each alert, the three driver z-scores identify the most anomalous driver, which is handed to Phase 2. |
| 2 — Localise | `src/localise.py` | Segments the anomalous driver across cities, computes each city's z-score against its own 7-day baseline, and returns the city with the most negative z. |
| 3 — Diagnose | `src/diagnose.py` | Runs four hypotheses in strict cost order — supply → UX → seasonality → price competitiveness — each with its own baseline window and decision rule. For price it also checks direction of causality and cross-references the algorithm changelog for a city-specific entry within ±7 days. Each flagged hypothesis gets a residual score representing the share of the observed deviation it explains. Changelog-confirmed H4 overrides residual ranking — external causal evidence beats statistical magnitude. |
| 4 — Summarise | `src/summarise.py` | **Mock LLM step.** Deterministically formats the findings dict into a plain-English paragraph. In production this would send the findings as JSON to an LLM and return the model's response. |

Orchestration lives in `main.py`; ingestion in `src/ingest.py` fails loudly
on missing files, missing columns, unparsable dates or null values.

### Alert iteration

`main.py` walks alerts chronologically. Each alert is localised and
diagnosed independently. Seasonality-confirmed alerts (e.g. post-NYE
dips) are noted but skipped; the pipeline stops and reports on the
first alert with a confirmed non-seasonal root cause. This mirrors how
an on-call monitor would handle a stream of alerts in production:
dismiss recurring seasonal incidents automatically, escalate the rest.

### Extensions beyond the spec

Two small pragmatic extensions to the spec-as-written, both documented
in code comments:

- **Detection monitors global conversion rate alongside GBV.** GBV at
  daily granularity carries strong day-of-week variance that can mask a
  single-market conversion collapse (~30% of global GBV is diluted by
  the other 70%). Conversion rate, as a ratio, has a much cleaner
  signal-to-noise profile. Both are monitored at the same 2.5σ threshold.
- **Hypotheses that lack enough historical data degrade to "inconclusive"
  rather than raising.** Early alerts (when data has only been flowing
  for a few weeks) still produce a partial diagnosis instead of crashing
  the pipeline.

## Expected output (with the planted anomaly)

Data covers 2021-05-03 → 2024-05-01. "Today" = start of May 2024; the
planted anomaly onset is 2024-04-02 (early April — "last month" from
today's perspective).

- Global GBV monitor fires on three post-New-Year dates (2022-05-03,
  2022-05-04, 2023-05-04); each diagnoses as seasonality and is skipped.
- Conversion rate monitor fires on **2024-04-04** — two days after the
  planted 2024-04-02 shift, matching the case doc's "degradation must
  persist across a full day's worth of data before an alert fires"
  design.
- Anomalous driver: **conversion rate**.
- Flagged city: **London** — conversion ~41% below its 7-day baseline.
- Supply ruled out within 1σ. UX barely flagged (|z|≈1.04, residual ~0.01
  — essentially noise).
- Seasonality is statistically flagged because the YoY conversion gap on
  this day is itself inflated by the price-driven conversion collapse —
  but it's not the confirmed cause.
- Price competitiveness flagged: Airbnb-to-hotel price ratio moved
  +4.44σ above its 60-day mean; Airbnb nightly rates rose while hotel
  benchmark stayed flat.
- Changelog cross-reference finds a London-specific pricing algorithm
  entry on 2024-04-02 → **root cause confirmed as H4 price**.

## Trade-offs

**Why z-score over Prophet / CUSUM / STL.**
A 7-day trailing z-score is cheap, transparent, and sufficient for the
signal we need to catch — a sharp, sustained drop. Prophet buys you
holiday/trend decomposition and a principled confidence interval, but at
the cost of a model fit per metric per city and real numerical stability
concerns on small windows. CUSUM is better at catching slow drifts but
worse at reading single-day shifts in a weekly-seasonal series. Z-score on
a trailing window is more than adequate when granularity is daily, the
signal is a ~40% one-day collapse, and we only need ordinal signal
strength for downstream ranking.

**Why a mock LLM rather than a real call.**
A real LLM call introduces API credentials, non-determinism, network
dependencies, token-budget tuning, and test flakiness — none of which
demonstrate anything about the pipeline being asked for. The mock is
clearly labelled with the production call it would be replaced by, and it
composes its sentences exclusively from the findings dict, so no numbers
are fabricated. Substituting `anthropic.Anthropic().messages.create(...)`
for the template block is a one-function change.

**Why daily rather than hourly.**
Input data is daily; moving to hourly would multiply data volume 24× and
introduce diurnal seasonality that a 7-day baseline cannot model. If the
goal were time-to-detect, hourly granularity with a 24-hour rolling
baseline plus day-of-week normalisation would shave the alert window by
roughly a day. That's a different system — it needs stream ingestion,
non-trivial decomposition, and calibrated per-city/day-of-week thresholds.

**What needs to change to productionise this.**
- **Ingestion**: replace CSV loading with a warehouse connector
  (Snowflake/BigQuery) and schedule the run. Add a freshness check.
- **External feeds**: hotel benchmark rates and the algorithm changelog
  need live upstreams (likely a rates API and a Git-backed deploys feed).
- **Alert routing**: page on-call via PagerDuty on detection fire, post the
  summary to the incident Slack channel, and attach the findings JSON.
- **Threshold calibration**: the 2.5σ / 1σ / 1.5σ thresholds here come
  straight from the case document. In production they should be calibrated
  against historical incident data — pick thresholds that maximise precision
  at a target recall on labelled past incidents, per driver.
- **LLM step**: swap the mock for a real call, cache prompts/responses for
  audit, and add a guardrail that refuses to publish summaries whose
  numeric claims don't match the findings dict.
- **Residual scoring**: replace the normalised-excess-z heuristic with a
  regression of the anomalous driver against each hypothesis signal, using
  partial R² as the contribution score.

## Layout

```
data/
  daily_metrics.csv
  listing_availability.csv
  session_metrics.csv
  hotel_rates.csv
  algorithm_changelog.csv
src/
  ingest.py        load + validate CSVs
  detect.py        phase 1 — global detection
  localise.py      phase 2 — city isolation
  diagnose.py      phase 3 — hypothesis elimination
  summarise.py     phase 4 — MOCK LLM summary
main.py            orchestrator
requirements.txt
Tilt_Airbnb_Case.docx
```
