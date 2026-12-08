"""Event-driven airport turnaround simulator (a SimPy-equivalent written in stdlib).

The engine owns physics and rules; policies only propose (aircraft, task, unit)
assignments, which the engine validates. Policies never see realised durations
or future arrivals. Every state change is appended to `event_log`, which is the
single source the dashboard animates and the metrics are recomputed from.

Simplifications (documented): gate assignment is first-come-first-served for
every policy (so comparisons isolate ground-resource scheduling); a unit that
goes down mid-task finishes that task first; pushback tugs are dispatched by a
fixed earliest-scheduled-departure rule for every policy; an aircraft never
pushes before its scheduled departure time.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .scenario import Scenario
from .taskgraph import PUSH, READY_PREDS, TASKS, successors

SUCC = successors()

# event priorities at equal timestamps: physical events first, decisions last
P_UP, P_DONE, P_START, P_ARRIVE, P_MISC, P_DISPATCH = 0, 1, 2, 3, 4, 9


@dataclass
class TaskState:
    name: str
    status: str = "blocked"          # blocked | eligible | enroute | working | done
    eligible_t: Optional[float] = None
    unit: Optional[str] = None
    assign_t: Optional[float] = None
    start: Optional[float] = None
    end: Optional[float] = None

    @property
    def wait(self) -> Optional[float]:
        if self.eligible_t is None or self.start is None:
            return None
        return self.start - self.eligible_t


@dataclass
class AircraftState:
    spec: object
    gate: Optional[int] = None
    in_block: Optional[float] = None
    ready_t: Optional[float] = None
    off_block: Optional[float] = None
    tasks: Dict[str, TaskState] = field(default_factory=dict)


@dataclass
class Unit:
    uid: str
    rtype: str
    pos: Optional[int] = None        # gate index, None = depot
    busy: bool = False
    available: bool = True
    pending_down: bool = False
    idle_since: float = 0.0
    busy_time: float = 0.0           # travel + work minutes
    reserved_for: Optional[Tuple[int, str]] = None


class Simulation:
    def __init__(self, scenario: Scenario, policy, max_time: Optional[float] = None):
        self.sc = scenario
        self.policy = policy
        self.t = 0.0
        self.max_time = max_time or scenario.horizon
        self._q: List[tuple] = []
        self._seq = 0
        self._dispatch_pending_at: Optional[float] = None
        self.restricted = False
        self.event_log: List[dict] = []
        self.decisions: List[dict] = []
        self.ac: Dict[int, AircraftState] = {}
        for s in scenario.aircraft:
            st = AircraftState(spec=s)
            st.tasks = {n: TaskState(n) for n in TASKS}
            self.ac[s.idx] = st
        self.units: Dict[str, Unit] = {}
        for rtype, n in scenario.resources.items():
            for k in range(n):
                uid = f"{rtype}-{k + 1}"
                self.units[uid] = Unit(uid, rtype)
        self.gates: List[Optional[int]] = [None] * scenario.n_gates
        self.gate_queue: List[int] = []
        self.unit_down_time: Dict[str, float] = {u: 0.0 for u in self.units}
        self._down_since: Dict[str, float] = {}

    # ------------------------------------------------------------------ queue
    def _push(self, t: float, prio: int, kind: str, **data) -> None:
        self._seq += 1
        heapq.heappush(self._q, (t, prio, self._seq, kind, data))

    def _log(self, kind: str, **data) -> None:
        self.event_log.append({"t": round(self.t, 4), "type": kind, **data})

    def _request_dispatch(self) -> None:
        if self._dispatch_pending_at != self.t:
            self._dispatch_pending_at = self.t
            self._push(self.t, P_DISPATCH, "DISPATCH")

    # ------------------------------------------------------------------ views for policies
    def free_units(self, rtype: str) -> List[Unit]:
        return [u for u in self.units.values()
                if u.rtype == rtype and not u.busy and u.available and not u.pending_down]

    def busy_units(self, rtype: str) -> List[Unit]:
        return [u for u in self.units.values() if u.rtype == rtype and u.busy]

    def eligible(self, rtype: str) -> List[Tuple[int, str]]:
        out = []
        for i, a in self.ac.items():
            for n, ts in a.tasks.items():
                if n != PUSH and ts.status == "eligible" and TASKS[n].resource == rtype:
                    out.append((i, n))
        return out

    def at_gate(self) -> List[AircraftState]:
        return [a for a in self.ac.values() if a.in_block is not None and a.off_block is None]

    # ------------------------------------------------------------------ run
    def run(self) -> "Simulation":
        for s in self.sc.aircraft:
            self._push(max(0.0, s.arrival), P_ARRIVE, "ARRIVE", ac=s.idx)
            self._push(s.sched_out, P_MISC, "WAKE", ac=s.idx)
        for k, d in enumerate(self.sc.disruptions):
            if d["kind"] == "unit_down":
                self._push(d["start"], P_MISC, "UNIT_DOWN", d=k)
                self._push(d["end"], P_UP, "UNIT_UP", d=k)
            elif d["kind"] == "restriction":
                self._push(d["start"], P_MISC, "RESTRICT_START", d=k)
                self._push(d["end"], P_UP, "RESTRICT_END", d=k)
        while self._q:
            t, _, _, kind, data = heapq.heappop(self._q)
            if t > self.max_time:
                break
            self.t = t
            getattr(self, "_on_" + kind)(**data)
            if all(a.off_block is not None for a in self.ac.values()):
                break
        for uid, since in self._down_since.items():
            self.unit_down_time[uid] += self.t - since
        return self

    # ------------------------------------------------------------------ handlers
    def _on_ARRIVE(self, ac: int) -> None:
        self._log("ARRIVE", ac=ac)
        self.gate_queue.append(ac)
        self._assign_gates()

    def _compatible(self, ac: int, g: int) -> bool:
        return self.ac[ac].spec.category != "wide" or g in self.sc.wide_gates

    def _assign_gates(self) -> None:
        still = []
        for ac in self.gate_queue:                       # FCFS by request order
            free = [g for g, occ in enumerate(self.gates) if occ is None and self._compatible(ac, g)]
            if not free:
                still.append(ac)
                continue
            narrow_first = sorted(free, key=lambda g: (g in self.sc.wide_gates, g))
            g = narrow_first[0]
            self.gates[g] = ac
            a = self.ac[ac]
            a.gate, a.in_block = g, self.t
            self._log("IN_BLOCK", ac=ac, gate=g)
            for n, ts in a.tasks.items():
                if n != PUSH and not TASKS[n].preds:
                    ts.status, ts.eligible_t = "eligible", self.t
                    self._log("TASK_ELIGIBLE", ac=ac, task=n)
        self.gate_queue = still
        self._request_dispatch()

    def _on_TASK_START(self, ac: int, task: str, uid: str) -> None:
        a, ts, u = self.ac[ac], self.ac[ac].tasks[task], self.units[uid]
        ts.status, ts.start = "working", self.t
        u.pos = a.gate
        dur = a.spec.actual_durations[task]
        self._log("TASK_START", ac=ac, task=task, unit=uid, gate=a.gate)
        self._push(self.t + dur, P_DONE, "TASK_DONE", ac=ac, task=task, uid=uid)

    def _on_TASK_DONE(self, ac: int, task: str, uid: str) -> None:
        a, ts, u = self.ac[ac], self.ac[ac].tasks[task], self.units[uid]
        ts.status, ts.end = "done", self.t
        u.busy, u.idle_since = False, self.t
        u.busy_time += self.t - ts.assign_t
        self._log("TASK_DONE", ac=ac, task=task, unit=uid, gate=a.gate)
        if u.pending_down:
            u.pending_down, u.available = False, False
            self._down_since[uid] = self.t
            self._log("UNIT_UNAVAILABLE", unit=uid)
        if task == PUSH:
            a.off_block = self.t
            self._log("OFF_BLOCK", ac=ac, gate=a.gate)
            self.gates[a.gate] = None
            self._log("GATE_RELEASE", gate=a.gate, ac=ac)
            self._assign_gates()
        else:
            for s in SUCC[task]:
                if s == PUSH:
                    continue            # PUSH is released by _dispatch_tugs, not by precedence alone
                st = a.tasks[s]
                if st.status == "blocked" and all(a.tasks[p].status == "done" for p in TASKS[s].preds):
                    st.status, st.eligible_t = "eligible", self.t
                    self._log("TASK_ELIGIBLE", ac=ac, task=s)
            if a.ready_t is None and all(a.tasks[p].status == "done" for p in READY_PREDS):
                a.ready_t = self.t
                self._log("READY", ac=ac)
        self._request_dispatch()

    def _on_WAKE(self, ac: int) -> None:
        self._request_dispatch()

    def _pick_units(self, d: dict) -> List[str]:
        cands = sorted([u for u in self.units.values() if u.rtype == d["rtype"]],
                       key=lambda u: u.uid, reverse=True)
        return [u.uid for u in cands[: d["count"]]]

    def _on_UNIT_DOWN(self, d: int) -> None:
        for uid in self._pick_units(self.sc.disruptions[d]):
            u = self.units[uid]
            if u.busy:
                u.pending_down = True
                self._log("UNIT_DOWN_PENDING", unit=uid)
            else:
                u.available = False
                self._down_since[uid] = self.t
                self._log("UNIT_UNAVAILABLE", unit=uid)
        self._log("DISRUPTION_START", d=d)
        self._request_dispatch()

    def _on_UNIT_UP(self, d: int) -> None:
        for uid in self._pick_units(self.sc.disruptions[d]):
            u = self.units[uid]
            u.pending_down = False
            if not u.available:
                u.available, u.idle_since = True, self.t
                self.unit_down_time[uid] += self.t - self._down_since.pop(uid, self.t)
                self._log("UNIT_RESTORED", unit=uid)
        self._log("DISRUPTION_END", d=d)
        self._request_dispatch()

    def _on_RESTRICT_START(self, d: int) -> None:
        self.restricted = True
        self._log("RESTRICTION_START", d=d)

    def _on_RESTRICT_END(self, d: int) -> None:
        self.restricted = False
        self._log("RESTRICTION_END", d=d)
        self._request_dispatch()

    def _on_DISPATCH(self) -> None:
        self._dispatch_pending_at = None
        for u in self.units.values():
            u.reserved_for = None
        assignments = self.policy.decide(self) or []
        for ac, task, uid in assignments:
            self._assign(ac, task, uid)
        self._dispatch_tugs()

    # ------------------------------------------------------------------ assignment
    def _assign(self, ac: int, task: str, uid: str) -> None:
        a, ts, u = self.ac[ac], self.ac[ac].tasks[task], self.units[uid]
        if ts.status != "eligible":
            raise RuntimeError(f"policy assigned non-eligible task {ac}/{task} ({ts.status})")
        if u.busy or not u.available or u.pending_down or u.rtype != TASKS[task].resource:
            raise RuntimeError(f"policy assigned unusable unit {uid} to {ac}/{task}")
        travel = self.sc.travel_time(u.pos, a.gate)
        ts.status, ts.unit, ts.assign_t = "enroute", uid, self.t
        u.busy = True
        self.decisions.append({"t": self.t, "ac": ac, "task": task, "unit": uid,
                               "policy": self.policy.name})
        self._log("ASSIGN", ac=ac, task=task, unit=uid, gate=a.gate, travel=travel)
        self._push(self.t + travel, P_START, "TASK_START", ac=ac, task=task, uid=uid)

    def push_allowed(self, a: AircraftState) -> bool:
        return (not self.restricted and a.ready_t is not None and self.t >= a.spec.sched_out
                and a.tasks[PUSH].status == "blocked")

    def _dispatch_tugs(self) -> None:
        ready = sorted([a for a in self.ac.values() if self.push_allowed(a)],
                       key=lambda a: (a.spec.sched_out, a.spec.idx))
        for a in ready:
            free = self.free_units("tug")
            if not free:
                break
            u = min(free, key=lambda u: (self.sc.travel_time(u.pos, a.gate), u.uid))
            a.tasks[PUSH].status, a.tasks[PUSH].eligible_t = "eligible", self.t
            self._assign(a.spec.idx, PUSH, u.uid)


def simulate(scenario: Scenario, policy) -> Simulation:
    return Simulation(scenario, policy).run()
