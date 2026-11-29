# Vibration Trend Classification

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/jekojek/vibration-trend-20261129/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/jekojek/vibration-trend-20261129/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify a vibration amplitude series as `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`, and locate the
change onset when there is one. Pure Python 3 stdlib, single file,
deterministic, no arguments needed.

## How it works

`main.py` reads one JSON line per `.in` file in `$MAKEFUN_INPUT_DIR`
(default `/input`) and writes one JSON line per matching `.out` file in
`$MAKEFUN_OUTPUT_DIR` (default `/output`).

The classifier works in log10 amplitude space:

1. **Floor split** — the largest gap in sorted log values separates the
   low inactive floor readings from the active ones.
2. **Glitch removal** — isolated readings deviating far from both
   neighbours are ignored for shape analysis (but still count for the
   data-sufficiency rules).
3. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, means `insufficient_data`.
4. **Spike check** — a multi-reading, multi-day elevation that peaks and
   then recovers.
5. **D-scan** — the split maximising the mean shift of the rolling
   75th-percentile envelope, with the confirmed-change gates (≥6 readings
   spanning ≥10 days before, ≥7 spanning ≥14 days after). The onset is
   found by walking back from the split while the trailing slope stays
   positive (three consecutive failures stop it).
6. **Step vs rise** — a flat post-change level is a step; a level that
   keeps climbing is a sustained rise.
7. **Rule C** — a clear upward departure only at the very end, with 2–5
   elevated readings and under 7 days from its midpoint, is
   `insufficient_data`; a decaying tail or a return to an earlier regime
   does not trigger it.

Local verification: 8/8 public dev cases (house checker), 38/38
synthetic stress cases, n=30,000 case in 0.23 s (cap 1.2 s), two bare
runs byte-identical.

## Bounty

Entry for [Vibration Trend Classification](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
on [make.fun](https://make.fun) — referral code `xesesfrd`.
