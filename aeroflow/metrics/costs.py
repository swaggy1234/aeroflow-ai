"""Operational cost model. Every number is a USER_ASSUMPTION with a stated source.

Anchor: Airlines for America, "U.S. Passenger Carrier Delay Costs" (published
Oct 3, 2025): 2024 average direct aircraft operating cost per BLOCK minute
(taxi + airborne) = $100.76, of which crew $35.23, fuel $33.06, maintenance
$18.30, aircraft ownership $10.19, other $3.98. https://airlines.org/dataset/u-s-passenger-carrier-delay-costs

A block minute is NOT a gate-hold minute. Default split used here:
  * aircraft waiting for a gate with engines running  -> full block-minute cost
  * aircraft held at the gate past scheduled departure -> crew + ownership + other
    (no fuel; maintenance excluded by default because it accrues mainly with
    flight hours/cycles - a debatable assumption exposed as a toggle)
Flight crew cost in A4A is pilots/flight attendants, so ground labour is a
separate category and is not double counted. Ground labour is paid by shift,
so it is identical across policies unless overtime is modelled (not in MVP);
it is reported but excluded from policy savings.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class CostParams:
    crew: float = 35.23
    fuel: float = 33.06
    maintenance: float = 18.30
    ownership: float = 10.19
    other: float = 3.98
    include_maintenance_at_gate: bool = False
    wide_body_multiplier: float = 2.0          # assumption: larger aircraft cost more per minute
    gse_cost_per_travel_min: float = 1.0        # assumption: ground vehicle operating cost
    passenger_value_per_hour: float = 47.0      # A4A's assumed value of passenger time; societal, reported separately

    @property
    def block_minute(self) -> float:
        return self.crew + self.fuel + self.maintenance + self.ownership + self.other

    def gate_delay_per_min(self, category: str) -> float:
        base = self.crew + self.ownership + self.other
        if self.include_maintenance_at_gate:
            base += self.maintenance
        return base * (self.wide_body_multiplier if category == "wide" else 1.0)

    def taxi_wait_per_min(self, category: str) -> float:
        return self.block_minute * (self.wide_body_multiplier if category == "wide" else 1.0)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["block_minute"] = self.block_minute
        return d
