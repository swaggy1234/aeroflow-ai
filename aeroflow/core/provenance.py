"""Data provenance: every important value carries where it came from.

The dashboard colours fields by this tag. Values with different tags are never
presented as equivalent measurements.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Generic, Optional, TypeVar

T = TypeVar("T")


class Provenance(str, Enum):
    LIVE_OBSERVED = "live_observed"            # e.g. OpenSky state vector
    CACHED_REAL = "cached_real"                # stored snapshot of real data, replayed
    HISTORICAL_OBSERVED = "historical_observed"  # e.g. BTS actual gate-out time
    PUBLISHED_SCHEDULE = "published_schedule"  # CRS scheduled times
    PUBLISHED_REFERENCE = "published_reference"  # FAA registry, aircraft type
    PROVIDER_ESTIMATE = "provider_estimate"    # e.g. an API's estimated arrival
    MODEL_PREDICTION = "model_prediction"      # our Model A / Model B / optimizer
    INFERRED = "inferred"                      # derived by our rules (e.g. rotation pairing)
    SIMULATED = "simulated"                    # produced by the digital twin
    USER_ASSUMPTION = "user_assumption"        # configurable parameter
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class Tagged(Generic[T]):
    value: Optional[T]
    provenance: Provenance
    source: str                                 # "bts", "opensky", "sim:seed=7", ...
    observed_at_utc: Optional[datetime] = None  # when the source produced it
    note: str = ""

    def age_seconds(self, now_utc: Optional[datetime] = None) -> Optional[float]:
        if self.observed_at_utc is None:
            return None
        now_utc = now_utc or datetime.now(timezone.utc)
        return (now_utc - self.observed_at_utc).total_seconds()

    def is_stale(self, max_age_s: float, now_utc: Optional[datetime] = None) -> bool:
        age = self.age_seconds(now_utc)
        return age is None or age > max_age_s

    @staticmethod
    def unavailable(source: str, note: str = "") -> "Tagged[Any]":
        return Tagged(None, Provenance.UNAVAILABLE, source, None, note)

    def to_dict(self) -> dict:
        return {
            "value": self.value,
            "provenance": self.provenance.value,
            "source": self.source,
            "observed_at_utc": self.observed_at_utc.isoformat() if self.observed_at_utc else None,
            "note": self.note,
        }
