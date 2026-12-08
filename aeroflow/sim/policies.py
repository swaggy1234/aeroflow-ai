"""Ground-resource scheduling policies compared in the experiment.

1. FCFSPolicy          - conventional: first-eligible task gets the longest-idle unit.
2. LeastSlackPolicy    - dynamic rule: smallest estimated slack to departure first,
                         nearest free unit (standard duration estimates).
3. RollingOptPolicy(std) - rolling-horizon assignment optimization with look-ahead,
                         solved each decision epoch with the Hungarian algorithm
                         (scipy.optimize.linear_sum_assignment) using standard estimates.
4. RollingOptPolicy(ml)  - identical optimizer, task durations from Model B.

Policies 3 and 4 differ ONLY in the duration estimator, which isolates the value
of prediction. Policy 3 vs 1-2 isolates the value of optimization. The full
CP-SAT formulation (aeroflow/opt/cpsat_model.py) can replace the per-epoch
Hungarian step when OR-Tools is installed.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm

from .taskgraph import CATEGORY_FACTOR, PUSH, READY_PREDS, TASKS, topo_order

ORDER = [n for n in topo_order() if n != PUSH]


class StandardEstimator:
    """Published-standard duration per task type and aircraft category (no covariates).

    `cv` = coefficient of variation of remaining-path duration; set from residuals
    on calibration runs (aeroflow.ml.model_b.fit_cv), not assumed.
    """
    name = "standard"
    cv = 0.25

    def __init__(self, scale: Optional[Dict[str, float]] = None):
        # scale lets calibration adjust the standard to the observed mean
        self.scale = scale or {}

    def est(self, spec, task: str, now: float = 0.0) -> float:
        return TASKS[task].base_min * CATEGORY_FACTOR[spec.category] * self.scale.get(task, 1.0)


def cpm(sim, a, est, now: float, travel: float = 4.0):
    """Earliest finishes and latest starts (vs. scheduled departure) for one aircraft."""
    fin: Dict[str, float] = {}
    elig: Dict[str, float] = {}
    for n in ORDER:
        ts = a.tasks[n]
        d = est.est(a.spec, n, now)
        if ts.status == "done":
            fin[n] = ts.end
        elif ts.status == "working":
            fin[n] = max(now, ts.start + d)
        elif ts.status == "enroute":
            fin[n] = ts.assign_t + travel + d
        else:
            ready = max([fin[p] for p in TASKS[n].preds], default=a.in_block)
            elig[n] = max(ready, now)
            fin[n] = elig[n] + travel + d
    ls: Dict[str, float] = {}
    lf: Dict[str, float] = {n: float("inf") for n in ORDER}
    for n in READY_PREDS:
        lf[n] = a.spec.sched_out
    for n in reversed(ORDER):
        ls[n] = lf[n] - est.est(a.spec, n, now)
        for p in TASKS[n].preds:
            lf[p] = min(lf[p], ls[n])
    return fin, ls, elig


def delay_weight(spec, cost) -> float:
    return cost.gate_delay_per_min(spec.category)


def expected_tardiness(mu, sigma):
    """E[max(0, X)] for X ~ Normal(mu, sigma): lateness cost under duration uncertainty."""
    if np.ndim(mu) == 0 and np.ndim(sigma) == 0:
        # scalar fast path (the optimizer calls this ~10^5 times per run): same formula with math.erf,
        # about 50x faster than scipy.stats per call
        sigma = max(float(sigma), 1e-6)
        z = float(mu) / sigma
        return mu * 0.5 * (1.0 + math.erf(z / _SQRT2)) + sigma * math.exp(-0.5 * z * z) / _SQRT2PI
    sigma = np.maximum(sigma, 1e-6)
    z = mu / sigma
    return mu * norm.cdf(z) + sigma * norm.pdf(z)


_SQRT2, _SQRT2PI = math.sqrt(2.0), math.sqrt(2.0 * math.pi)


class FCFSPolicy:
    name = "1_fcfs_standard"

    def decide(self, sim) -> List[Tuple[int, str, str]]:
        out = []
        for rtype in {t.resource for t in TASKS.values() if t.name != PUSH}:
            tasks = sorted(sim.eligible(rtype), key=lambda k: (sim.ac[k[0]].tasks[k[1]].eligible_t, k))
            units = sorted(sim.free_units(rtype), key=lambda u: (u.idle_since, u.uid))
            for (ac, task), u in zip(tasks, units):
                out.append((ac, task, u.uid))
        return out


class LeastSlackPolicy:
    name = "2_least_slack_rule"

    def __init__(self, estimator=None):
        self.est = estimator or StandardEstimator()

    def decide(self, sim):
        out = []
        cache = {}
        for rtype in {t.resource for t in TASKS.values() if t.name != PUSH}:
            tasks = sim.eligible(rtype)
            if not tasks:
                continue
            def ls_of(k):
                if k[0] not in cache:
                    cache[k[0]] = cpm(sim, sim.ac[k[0]], self.est, sim.t)[1]
                return cache[k[0]][k[1]]
            free = list(sim.free_units(rtype))
            for ac, task in sorted(tasks, key=lambda k: (ls_of(k), k)):
                if not free:
                    break
                g = sim.ac[ac].gate
                u = min(free, key=lambda u: (sim.sc.travel_time(u.pos, g), u.uid))
                free.remove(u)
                out.append((ac, task, u.uid))
        return out


class RollingOptPolicy:
    """Per-epoch min-cost assignment of tasks to unit *slots*, with look-ahead.

    For resource type R at time now:
      rows = eligible R-tasks + R-tasks predicted eligible within `horizon` minutes
      cols = one slot per R-unit: free units are available now at their current
             position; busy units are available at their estimated finish time at
             their current gate; plus one 'defer' column per row.
      cost(i, j) = w_i * E[max(0, s_ij - LS_i + noise)] + alpha * (s_ij - now) + beta * travel_ij
          (expected tardiness; noise ~ Normal(0, cv * remaining path), cv from the
           estimator's own calibration residuals)
          s_ij = max(avail_j + travel_ij, eligible_i)
          LS_i = latest start of task i that does not delay scheduled departure (CPM
                 with the policy's duration estimates)
          w_i  = gate-delay cost per minute for that aircraft (cost model)
      defer(i) = the same cost evaluated at now + defer_after minutes.
    Solved with the Hungarian algorithm. Executed: (eligible task, free unit).
    Held: a free unit matched to a not-yet-eligible task stays idle until the next
    epoch (any event) re-solves. Nothing else is committed.
    """

    def __init__(self, estimator, cost, horizon: float = 10.0, alpha: float = 0.05,
                 beta: float = 0.5, defer_after: float = 45.0, name: Optional[str] = None):
        self.est, self.cost = estimator, cost
        self.horizon, self.alpha, self.beta, self.defer_after = horizon, alpha, beta, defer_after
        self.name = name or f"opt_{estimator.name}"
        self.last_matrices: Dict[str, dict] = {}
        self.snapshots: List[dict] = []      # matrices at epochs with real choices (for the dashboard)
        self.notes: List[dict] = []          # why each executed assignment was chosen

    def _unit_slot(self, sim, u, now):
        if not u.busy:
            return now, u.pos
        for ac, a in sim.ac.items():
            for n, ts in a.tasks.items():
                if ts.unit == u.uid and ts.status in ("working", "enroute"):
                    d = self.est.est(a.spec, n, now)
                    fin = max(now, ts.start + d) if ts.start is not None else ts.assign_t + 4.0 + d
                    return fin, a.gate
        return now + 30.0, u.pos

    def decide(self, sim):
        out = []
        now = sim.t
        info = {a.spec.idx: cpm(sim, a, self.est, now) for a in sim.at_gate()}
        for rtype in sorted({t.resource for t in TASKS.values() if t.name != PUSH}):
            free = sim.free_units(rtype)
            if not free:
                continue
            rows: List[Tuple[int, str, float, bool]] = [(ac, task, now, True) for ac, task in sim.eligible(rtype)]
            for a in sim.at_gate():
                fin, ls, elig = info[a.spec.idx]
                for n in ORDER:
                    ts = a.tasks[n]
                    if TASKS[n].resource != rtype or ts.status != "blocked":
                        continue
                    if all(a.tasks[p].status in ("working", "enroute", "done") for p in TASKS[n].preds):
                        e = max(fin[p] for p in TASKS[n].preds)
                        if e <= now + self.horizon:
                            rows.append((a.spec.idx, n, max(e, now), False))
            if not rows:
                continue
            busy = [u for u in sim.units.values()
                    if u.rtype == rtype and u.busy and u.available and not u.pending_down]
            slots = [(u, now, u.pos, True) for u in free] + \
                    [(u, *self._unit_slot(sim, u, now), False) for u in busy]
            n_r, n_s = len(rows), len(slots)
            C = np.full((n_r, n_s + n_r), 1e9)
            cv = getattr(self.est, "cv", 0.25)
            for i, (ac, task, e, _) in enumerate(rows):
                a = sim.ac[ac]
                LS = info[ac][1][task]
                w = delay_weight(a.spec, self.cost)
                sig = max(1.0, cv * (a.spec.sched_out - LS))   # uncertainty grows with remaining path
                for j, (u, avail, pos, _) in enumerate(slots):
                    tt = sim.sc.travel_time(pos, a.gate)
                    s_ij = max(avail + tt, e)
                    C[i, j] = w * expected_tardiness(s_ij - LS, sig) + self.alpha * (s_ij - now) + self.beta * tt
                s_d = now + self.defer_after
                C[i, n_s + i] = w * expected_tardiness(s_d - LS, sig) + self.alpha * (s_d - now)
            r_idx, c_idx = linear_sum_assignment(C)
            self.last_matrices[rtype] = {
                "t": now, "rows": [(ac, task, round(e, 2), el) for ac, task, e, el in rows],
                "slots": [(u.uid, round(av, 2), fr) for u, av, _, fr in slots],
                "cost": C[:, :n_s].round(2).tolist(),
                "chosen": [(int(r), int(c)) for r, c in zip(r_idx, c_idx) if c < n_s]}
            if n_r >= 2 and len(free) >= 1:
                self.snapshots.append({"rtype": rtype, **self.last_matrices[rtype]})
            for r, c in zip(r_idx, c_idx):
                if c >= n_s:
                    continue
                ac, task, e, now_elig = rows[r]
                u, avail, pos, is_free = slots[c]
                if is_free and now_elig:
                    a = sim.ac[ac]
                    tt = sim.sc.travel_time(pos, a.gate)
                    s_ij = max(avail + tt, e)
                    LS = info[ac][1][task]
                    others = [C[r, j] for j in range(n_s) if j != c]
                    self.notes.append({"t": now, "ac": ac, "task": task, "unit": u.uid,
                                       "est_start": s_ij, "latest_start": LS, "slack_est": LS - s_ij,
                                       "cost": float(C[r, c]),
                                       "next_best_cost": float(min(others)) if others else None,
                                       "candidates": n_r, "free_units": len(free),
                                       "delay_cost_per_min": delay_weight(a.spec, self.cost)})
                    out.append((ac, task, u.uid))
                elif is_free:
                    u.reserved_for = (ac, task)
        return out
