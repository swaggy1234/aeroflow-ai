"""Turnaround activity model: a directed acyclic graph of ground tasks.

EDUCATIONAL SIMPLIFICATION. The precedence rules below are a defensible
teaching model, not operational servicing rules. In particular:
  * refuelling is modelled as finishing before boarding starts (many carriers
    fuel with passengers on board under specific procedures; we do not model them);
  * catering and cleaning run in parallel after deplaning;
  * inspection (walk-around) runs in parallel from in-block;
  * PUSH needs a tug, a ready aircraft, the scheduled time, and no restriction.
Durations are PLACEHOLDER priors (user_assumption) to be replaced with values
read from each aircraft's Boeing/Airbus Airport Planning document (Boeing §5.2
"Terminal Operations - Turnaround Station") and calibrated against BTS ground
times. They are not sourced figures.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

RESOURCE_TYPES = ("boarding", "baggage", "cleaning", "catering", "fuel", "inspection", "tug")


@dataclass(frozen=True)
class TaskDef:
    name: str
    resource: str            # resource type required
    units: int               # resource units required (1 in MVP)
    preds: Tuple[str, ...]   # predecessor tasks
    base_min: float          # placeholder mean duration, narrow-body (minutes)
    driver: str              # what scales the duration: "pax", "bags", "fixed"


TASKS: Dict[str, TaskDef] = {
    t.name: t
    for t in [
        TaskDef("DEPLANE", "boarding", 1, (), 10.0, "pax"),
        TaskDef("BAG_UNLOAD", "baggage", 1, (), 12.0, "bags"),
        TaskDef("INSPECT", "inspection", 1, (), 10.0, "fixed"),
        TaskDef("FUEL", "fuel", 1, (), 14.0, "fixed"),
        TaskDef("CLEAN", "cleaning", 1, ("DEPLANE",), 12.0, "pax"),
        TaskDef("CATER", "catering", 1, ("DEPLANE",), 10.0, "pax"),
        TaskDef("BAG_LOAD", "baggage", 1, ("BAG_UNLOAD",), 15.0, "bags"),
        TaskDef("BOARD", "boarding", 1, ("CLEAN", "CATER", "FUEL", "INSPECT"), 22.0, "pax"),
        # PUSH is handled specially by the engine (scheduled time + restriction)
        TaskDef("PUSH", "tug", 1, ("BOARD", "BAG_LOAD"), 4.0, "fixed"),
    ]
}

READY_PREDS = ("BOARD", "BAG_LOAD")   # aircraft "ready" when these are done
PUSH = "PUSH"

# Wide-body multiplier on durations (placeholder assumption).
CATEGORY_FACTOR = {"narrow": 1.0, "wide": 1.8}


def successors() -> Dict[str, List[str]]:
    succ: Dict[str, List[str]] = {n: [] for n in TASKS}
    for t in TASKS.values():
        for p in t.preds:
            succ[p].append(t.name)
    return succ


def topo_order() -> List[str]:
    order, seen = [], set()

    def visit(n: str) -> None:
        if n in seen:
            return
        for p in TASKS[n].preds:
            visit(p)
        seen.add(n)
        order.append(n)

    for n in TASKS:
        visit(n)
    return order


def validate_dag() -> None:
    """Raise if the graph has a cycle or an unknown predecessor."""
    state: Dict[str, int] = {}

    def dfs(n: str) -> None:
        if state.get(n) == 1:
            raise ValueError(f"cycle through {n}")
        if state.get(n) == 2:
            return
        state[n] = 1
        for p in TASKS[n].preds:
            if p not in TASKS:
                raise ValueError(f"unknown predecessor {p} of {n}")
            dfs(p)
        state[n] = 2

    for n in TASKS:
        dfs(n)
