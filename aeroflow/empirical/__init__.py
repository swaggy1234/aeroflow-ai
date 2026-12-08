"""Empirical (real historical) turnaround analysis for Boston Logan from BTS on-time data.

Provenance: HISTORICAL_OBSERVED flight records from the U.S. DOT Bureau of Transportation
Statistics (BTS) "Reporting Carrier On-Time Performance (1987-present)" table. Rotations
(inbound arrival -> same tail's next BOS departure) are INFERRED from those records.

Modules:
  rotations  load / filter BTS legs and pair inbound arrivals with outbound departures
  model      leakage-safe features, chronological split, baseline vs ML models, prediction
  run        CLI: download (cached) -> rotations -> models -> reports/ and docs/ JSON
"""
